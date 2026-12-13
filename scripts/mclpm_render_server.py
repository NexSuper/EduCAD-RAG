"""基于 conda mclcad (pythonocc-core) 的 mclpm 几何求值与 STL/STEP 导出服务（Step 9）。

设计思路：
- 本脚本零依赖 educad_agent，直接在装有 pythonocc-core + mclpm 的 conda mclcad 环境中独立运行；
- 保留 mclpm 原生 POST /api/v1/pm/evaluate（特征树 JSON -> BREP 实体）；
- 外挂两个轻量导出路由：
  1. POST /api/v1/pm/brep-to-stl  ：将 BREP 转为二进制 STL（供主 uv 环境 trimesh 转 .glb 做 3D 展示）；
  2. POST /api/v1/pm/brep-to-step ：将 BREP 转为标准 STEP (.stp) 文本（供下载）。

  -启动一个长期运行的 Python 进程 → 在这个进程里 import 这些库 → 
  -让这个进程对外监听 HTTP 端口 → 每来一个 HTTP 请求，进程就调用一次库函数，把结果打包成 HTTP 响应返回。
  
启动方式（在独立终端中）：
    conda activate mclcad
    python scripts/mclpm_render_server.py --port 18021

HTTP 是规则，FastAPI 是按规则写服务端代码的框架，uvicorn 是真正收发 HTTP 字节流的服务器。 
FastAPI 既不含 HTTP 也不替代 HTTP，它是 HTTP 协议的一个高层"使用者/实现者"。
你脚本里"通过 HTTP 调用 conda 库"，准确说是：uvicorn 用 
HTTP 协议对外服务 → 请求交给 FastAPI 分发 → FastAPI 调用你的函数 → 函数里 import 并调用 OCC/mclpm。
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger("mclpm_render_server")


def _breps_to_compound(breps: list[str]) -> tuple[Any, int]:
    """将一个或多个 OCC BREP 字符串解析并合并为单个 TopoDS_Shape。"""
    import OCC.Core.BRepTools as BRepTools
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Shape

    valid = [b for b in breps if isinstance(b, str) and b.strip()]
    if not valid:
        raise ValueError("请求体中未包含非空 BREP 字符串")

    shapes: list[Any] = []
    with tempfile.TemporaryDirectory(prefix="mclpm_brep_") as tmp:
        for idx, text in enumerate(valid):
            p = Path(tmp) / f"body_{idx}.brep"
            p.write_text(text, encoding="utf-8")
            shp = TopoDS_Shape()
            builder = BRep_Builder()
            if hasattr(BRepTools, "breptools") and hasattr(BRepTools.breptools, "Read"):
                ok = BRepTools.breptools.Read(shp, str(p), builder)
            else:
                ok = BRepTools.breptools_Read(shp, str(p), builder)
            if not ok or shp.IsNull():
                raise ValueError(f"第 {idx} 个 BREP 无法解析或为空实体")
            shapes.append(shp)

    if len(shapes) == 1:
        return shapes[0], 1

    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for shp in shapes:
        builder.Add(compound, shp)
    return compound, len(shapes)


def _export_stl_bytes(breps: list[str]) -> bytes:
    """使用 pythonocc-core 将 BREP 网格化并导出为二进制 STL 字节流。"""
    from OCC.Extend.DataExchange import write_stl_file

    shape, _ = _breps_to_compound(breps)
    with tempfile.TemporaryDirectory(prefix="mclpm_stl_") as tmp:
        stl_path = Path(tmp) / "model.stl"
        # binary 模式体积更小、网格化更快，适合前端 3D 预览
        write_stl_file(shape, str(stl_path), mode="binary", linear_deflection=0.001, angular_deflection=0.5)
        if not stl_path.is_file() or stl_path.stat().st_size == 0:
            raise RuntimeError("OCC 导出的 STL 文件为空")
        return stl_path.read_bytes()


def _export_step_text(breps: list[str]) -> tuple[str, int]:
    """使用 pythonocc-core 将 BREP 导出为标准 STEP (.stp) 文本。"""
    from OCC.Extend.DataExchange import write_step_file

    shape, count = _breps_to_compound(breps)
    with tempfile.TemporaryDirectory(prefix="mclpm_stp_") as tmp:
        stp_path = Path(tmp) / "model.stp"
        write_step_file(shape, str(stp_path))
        if not stp_path.is_file() or stp_path.stat().st_size == 0:
            raise RuntimeError("OCC 导出的 STEP 文件为空")
        return stp_path.read_text(encoding="utf-8", errors="replace"), count


def _mount_export_routes(app: Any) -> None:
    """向 mclpm 原生 FastAPI app 外挂 /brep-to-stl 与 /brep-to-step 路由。"""
    from fastapi import Body
    from fastapi.responses import JSONResponse, Response

    @app.post("/api/v1/pm/brep-to-stl")
    def brep_to_stl(payload: dict[str, Any] = Body(...)) -> Response:
        breps = payload.get("breps") if isinstance(payload, dict) else None
        if not isinstance(breps, list) or not breps:
            return JSONResponse(status_code=400, content={"ok": False, "error": "缺少非空 breps 列表"})
        try:
            stl_bytes = _export_stl_bytes(breps)
            return Response(content=stl_bytes, media_type="application/octet-stream")
        except Exception as exc:
            logger.exception("BREP 转 STL 失败")
            return JSONResponse(status_code=500, content={"ok": False, "error": str(exc)})

    @app.post("/api/v1/pm/brep-to-step")
    def brep_to_step(payload: dict[str, Any] = Body(...)) -> JSONResponse:
        breps = payload.get("breps") if isinstance(payload, dict) else None
        if not isinstance(breps, list) or not breps:
            return JSONResponse(status_code=400, content={"ok": False, "error": "缺少非空 breps 列表"})
        try:
            step_text, body_count = _export_step_text(breps)
            return JSONResponse(content={"ok": True, "body_count": body_count, "step": step_text})
        except Exception as exc:
            logger.exception("BREP 转 STEP 失败")
            return JSONResponse(status_code=500, content={"ok": False, "error": str(exc)})


def _patch_pythonocc_74_compat() -> None:
    """为 pythonocc-core 7.7+ 补挂旧版 7.4 顶层别名，兼容 mclpm 内置的旧算子（如 prism_operator.pyd）。"""
    import OCC.Core.BRepBndLib as BRepBndLib
    import OCC.Core.BRepGProp as BRepGProp
    import OCC.Core.BRepTools as BRepTools
    import OCC.Core.TopExp as TopExp
    import OCC.Core.TopoDS as TopoDS

    compat_specs = [
        (TopoDS, "topods", "topods_", ("Vertex", "Edge", "Wire", "Face", "Shell", "Solid", "Compound", "CompSolid")),
        (BRepBndLib, "brepbndlib", "brepbndlib_", ("Add", "AddOptimal", "AddOBB")),
        (TopExp, "topexp", "topexp_", ("FirstVertex", "LastVertex", "Vertices", "CommonVertex", "MapShapes", "MapShapesAndAncestors")),
        (BRepGProp, "brepgprop", "brepgprop_", ("LinearProperties", "SurfaceProperties", "VolumeProperties")),
        (BRepTools, "breptools", "breptools_", ("Read", "Write", "OuterWire", "UVBounds", "Clean")),
    ]
    for mod, holder_name, prefix, attrs in compat_specs:
        holder = getattr(mod, holder_name, None)
        if holder is None:
            continue
        for attr in attrs:
            alias = f"{prefix}{attr}"
            if not hasattr(mod, alias) and hasattr(holder, attr):
                setattr(mod, alias, getattr(holder, attr))


def main() -> None:
    parser = argparse.ArgumentParser(description="启动 mclpm 几何求值 + STL/STEP 导出服务（conda mclcad）")
    parser.add_argument("--host", default=os.getenv("MCL_PM_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MCL_PM_PORT", "18021")))
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    # 必须在加载 mclpm 插件前补挂 pythonocc 7.4 兼容别名
    _patch_pythonocc_74_compat()

    # 切到 mclpm 包目录并加入 sys.path，确保内部插件按顶层模块正常加载
    from mclpm import pm_server

    mclpm_dir = os.path.dirname(pm_server.__file__)
    if mclpm_dir not in sys.path:
        sys.path.insert(0, mclpm_dir)
    os.chdir(mclpm_dir)

    from remex_app.tools.plugins_tools import install_plugins

    install_plugins(plugins_dir="./plugins", plugins_def_file="plugins.json", no_ui_mode=True)

    import uvicorn
    from pm_server_app import app

    _mount_export_routes(app)
    logger.info("已挂载 /api/v1/pm/brep-to-stl 与 /api/v1/pm/brep-to-step，服务启动在 %s:%s", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
