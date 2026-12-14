"""FastAPI 应用启动入口（Step 10）。

职责：
- 初始化 FastAPI 实例并配置 CORS（方便前端跨域加载 .glb 三维模型）；
- 挂载 /assets 静态目录（映射 data/cases/assets/），并注册 .glb 的标准 MIME 类型；
- 注册核心路由与 /health 健康检查接口。

启动方式：
    uv run uvicorn educad_agent.api.main:app --host 127.0.0.1 --port 8000 --reload
"""

import mimetypes

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from educad_agent.api.routes import router
from educad_agent.core.settings import settings

# Windows 默认可能缺少 .glb 映射，显式注册确保浏览器 <model-viewer> 正常识别
mimetypes.add_type("model/gltf-binary", ".glb")

app = FastAPI(
    title="EduCAD-Agent API",
    description="工程图学知识图谱 + HyDE 三维模型召回流式问答后端",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态资源目录，浏览器可直接访问 /assets/{model_id}.glb
settings.cases_assets_dir.mkdir(parents=True, exist_ok=True)
app.mount("/assets", StaticFiles(directory=str(settings.cases_assets_dir)), name="assets")

app.include_router(router, prefix="/api")


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "llm_model": settings.llm_model,
        "fast_llm_model": settings.resolved_fast_llm_model,
        "neo4j_project": settings.neo4j_project,
        "mclpm_url": settings.mclpm_url,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("educad_agent.api.main:app", host="127.0.0.1", port=8000, reload=False)
