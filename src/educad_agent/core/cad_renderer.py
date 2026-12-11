"""跨环境 CAD 模型渲染与格式转换模块（Step 9，运行在主 uv 环境）。

职责：
1. convert_lite_to_pm_fc ：将紧凑的 *_lite.json 包装为完整 ParamModel FeatureCollection JSON；
2. render_model_to_glb   ：通过 HTTP 调用 conda mclcad 的 18021 服务（evaluate -> brep-to-stl），
                           再用 trimesh 转为前端 <model-viewer> 原生支持的 .glb，并做本地缓存；
3. 优雅降级              ：若 18021 服务未启动（如开源用户未配 OCC），安全返回 rendered=False，绝不报错。
"""

from __future__ import annotations

import copy
import json
import time
from typing import Any

import httpx
import trimesh

from educad_agent.core.settings import settings

DEFAULT_COLOR = [117, 152, 176, 0]


def convert_lite_to_pm_fc(lite: dict[str, Any]) -> dict[str, Any]:
    """将紧凑 Lite JSON 包装为 mclpm 可执行的完整 FeatureCollection JSON。"""
    if lite.get("type") == "FeatureCollection":
        return copy.deepcopy(lite)

    def _convert_node(node: dict[str, Any]) -> dict[str, Any]:
        node_type = str(node.get("type", "")).strip()
        group = str(node.get("group", "")).strip()
        if group not in {"creator", "operator", "loader", "writer"}:
            group = "operator" if node.get("is_operator") is True else "creator"

        is_op = node["is_operator"] if isinstance(node.get("is_operator"), bool) else (group == "operator")
        geometry = {
            "type": "MultiPoint",
            "creator_type": node_type,
            "is_operator": is_op,
            "creator_group": group,
            "coordinates": copy.deepcopy(node.get("coordinates", [])),
            "parameters": copy.deepcopy(node.get("parameters", {})),
            "assist_shapes_id_list": copy.deepcopy(node.get("assist_ids", [])),
            "color": list(node["color"]) if isinstance(node.get("color"), list) and len(node["color"]) == 4 else list(DEFAULT_COLOR),
            "context": {"invoker_id": None},
        }
        props = {"TYPE": node_type, "name": str(node.get("name") or node_type)}
        children = [
            _convert_node(child)
            for child in (node.get("features") or [])
            if isinstance(child, dict) and child.get("type")
        ]
        return {"type": "Feature", "geometry": geometry, "properties": props, "features": children}

    model_name = str(lite.get("name") or "Model").strip() or "Model"
    return {
        "type": "FeatureCollection",
        "features": [_convert_node(lite)],
        "name": model_name,
        "data_type": "param_model_data",
        "time_stamp": int(time.time()),
        "properties_map": copy.deepcopy(lite.get("properties_map")) if isinstance(lite.get("properties_map"), dict) else {},
        "color": list(DEFAULT_COLOR),
        "global_color": False,
        "properties": {"model_name": model_name},
        "model_global_param": copy.deepcopy(lite.get("model_global_param")) if isinstance(lite.get("model_global_param"), dict) else {},
        "model_input_features": [],
        "task_context_key": None,
    }


def _stl_bytes_to_glb(stl_bytes: bytes, stl_path, glb_path) -> None:
    """保存 STL 并使用 trimesh 转为带清爽浅蓝灰材质的 .glb（供浏览器 3D 交互预览）。"""
    stl_path.write_bytes(stl_bytes)
    mesh = trimesh.load(str(stl_path), file_type="stl")
    if isinstance(mesh, trimesh.Trimesh):
        # 赋一个清爽的工程制图浅钢蓝色，3D 光影层次更清晰
        mesh.visual.face_colors = [125, 165, 200, 255]
    glb_bytes = mesh.export(file_type="glb")
    glb_path.write_bytes(glb_bytes)


def render_model_to_glb(
    model_id: str, json_rel_path: str, *, force: bool = False
) -> dict[str, Any]:
    """将指定 model_id 的 *_lite.json 渲染为 .glb（带本地缓存与无服务优雅降级）。"""
    assets_dir = settings.cases_assets_dir
    assets_dir.mkdir(parents=True, exist_ok=True)
    stl_path = assets_dir / f"{model_id}.stl"
    glb_path = assets_dir / f"{model_id}.glb"
    glb_url = f"/assets/{model_id}.glb"

    # 1. 命中本地缓存直接秒级返回
    if not force and glb_path.is_file() and glb_path.stat().st_size > 0:
        return {
            "rendered": True,
            "cached": True,
            "model_id": model_id,
            "glb_path": str(glb_path),
            "glb_url": glb_url,
            "reason": "命中本地 3D 模型缓存",
        }

    # 2. 读取 *_lite.json 并包装为完整 FeatureCollection
    json_path = settings.cases_scripts_dir / json_rel_path
    if not json_path.is_file():
        return {"rendered": False, "cached": False, "model_id": model_id, "glb_url": None, "reason": f"未找到建模脚本：{json_rel_path}"}

    lite_json = json.loads(json_path.read_text(encoding="utf-8"))
    fc_payload = convert_lite_to_pm_fc(lite_json)
    base_url = settings.mclpm_url.rstrip("/")

    # 3. 跨环境 HTTP 调用 conda mclcad 服务：evaluate -> brep-to-stl
    try:
        with httpx.Client(timeout=settings.mclpm_timeout_s) as client:
            eval_resp = client.post(f"{base_url}/api/v1/pm/evaluate", json=fc_payload)
            if not eval_resp.is_success:
                return {"rendered": False, "cached": False, "model_id": model_id, "glb_url": None, "reason": f"mclpm 求值失败 (HTTP {eval_resp.status_code})"}

            eval_data = eval_resp.json()
            breps = [
                p["brep"]
                for p in (eval_data.get("primitives") or [])
                if isinstance(p, dict) and isinstance(p.get("brep"), str) and p["brep"].strip()
            ]
            if not breps:
                return {"rendered": False, "cached": False, "model_id": model_id, "glb_url": None, "reason": "mclpm 求值未返回有效 BREP 实体"}

            stl_resp = client.post(f"{base_url}/api/v1/pm/brep-to-stl", json={"breps": breps})
            if not stl_resp.is_success:
                return {"rendered": False, "cached": False, "model_id": model_id, "glb_url": None, "reason": f"BREP 转 STL 失败 (HTTP {stl_resp.status_code})"}
    except httpx.ConnectError:
        return {
            "rendered": False,
            "cached": False,
            "model_id": model_id,
            "glb_url": None,
            "reason": f"未连接到 3D 渲染服务 ({base_url})，已自动降级为建模步骤与 JSON 展示",
        }
    except Exception as exc:
        return {"rendered": False, "cached": False, "model_id": model_id, "glb_url": None, "reason": f"3D 渲染异常：{exc}"}

    # 4. 用 trimesh 将 STL 转为前端可旋转的 .glb
    _stl_bytes_to_glb(stl_resp.content, stl_path, glb_path)
    return {
        "rendered": True,
        "cached": False,
        "model_id": model_id,
        "glb_path": str(glb_path),
        "glb_url": glb_url,
        "reason": f"已通过 mclpm(OCC) 成功渲染 {len(breps)} 个实体并生成 GLB",
    }


if __name__ == "__main__":
    # 用 Step 8 召回的 00000512 做冒烟测试（若 18021 已启动则产出真实 .glb，未启动则验证优雅降级）
    res = render_model_to_glb("00000512", "0000-0010/00000512_lite.json")
    print(json.dumps(res, ensure_ascii=False, indent=2))
