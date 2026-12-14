"""FastAPI 核心业务路由（Step 10）。

职责：
- POST /api/chat/stream  ：直接消费 LangGraph 原生 stream_mode=["custom", "messages", "values"]，
                           以标准 SSE 推送 step(思考进度) / token(逐字打字机) / result(图谱+模型) / done；
- POST /api/models/render：按需渲染任意候选模型的 .glb 文件（供前端在 Top-3 之间一键切换）；
- GET  /api/models/json  ：读取指定模型的 *_lite.json（供前端折叠查看特征树结构）。
"""

import json
from typing import Any, Iterator

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from educad_agent.agent.graph import educad_graph
from educad_agent.core.cad_renderer import render_model_to_glb
from educad_agent.core.settings import settings

router = APIRouter()

# 仅放行最终面向用户的两个回复节点 Token，过滤 rewrite/router/hyde 等中间节点输出
_ANSWER_NODES = {"generate_answer", "direct_reply"}


class ChatRequest(BaseModel):
    input: str = Field(..., min_length=1, description="用户自然语言提问")
    thread_id: str = Field(default="default_user", description="多用户/多会话隔离 ID")
    top_k: int = Field(default=3, ge=1, le=5, description="Milvus 召回的候选 CAD 模型数量")


class RenderRequest(BaseModel):
    model_id: str = Field(..., description="模型 ID，如 00000512")
    json_rel_path: str = Field(..., description="相对 scripts/ 的 JSON 路径")
    force: bool = Field(default=False, description="是否忽略缓存强制重渲")


def _format_sse(event: str, data: Any) -> str:
    """按标准 Server-Sent Events 协议格式化单条消息。"""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _chat_sse_generator(user_input: str, thread_id: str, top_k: int = 3) -> Iterator[str]:
    """同步生成器：FastAPI 会自动在线程池中运行，边消费 LangGraph 边实时向前端推流。"""
    config = {"configurable": {"thread_id": thread_id}}
    final_state: dict[str, Any] = {}

    try:
        for mode, chunk in educad_graph.stream(
            {"user_input": user_input, "model_top_k": top_k},
            config=config,
            stream_mode=["custom", "messages", "values"],
        ):
            if mode == "custom":
                yield _format_sse("step", chunk)
            elif mode == "messages":
                msg_chunk, meta = chunk
                node_name = (meta or {}).get("langgraph_node", "")
                token_text = getattr(msg_chunk, "content", "")
                if node_name in _ANSWER_NODES and isinstance(token_text, str) and token_text:
                    yield _format_sse("token", {"text": token_text})
            elif mode == "values":
                final_state = chunk

        # 收尾前：若召回了三维模型，按需触发 .glb 渲染（命中缓存秒返，无 18021 服务自动降级）
        selected_model = final_state.get("selected_model")
        if isinstance(selected_model, dict) and selected_model.get("model_id"):
            yield _format_sse(
                "step",
                {"type": "step", "step": "cad_render", "msg": f"正在准备三维模型 {selected_model['model_id']} 可视化文件..."},
            )
            render_info = render_model_to_glb(
                selected_model["model_id"], selected_model["json_rel_path"]
            )
            selected_model = {**selected_model, **render_info}
            yield _format_sse("step", {"type": "step", "step": "cad_render", "msg": render_info["reason"]})

        # 一次性推送右栏展示所需的结构化载荷（局部知识图谱 + 选中模型 + Top-3 候选）
        yield _format_sse(
            "result",
            {
                "intent": final_state.get("intent"),
                "rewritten_query": final_state.get("rewritten_query"),
                "final_answer": final_state.get("final_answer", ""),
                "kg_subgraph": final_state.get("kg_subgraph") or {"nodes": [], "edges": []},
                "selected_model": selected_model,
                "matched_models": final_state.get("matched_models") or [],
            },
        )
    except Exception as exc:
        yield _format_sse("error", {"message": f"后端处理异常：{exc}"})
    finally:
        yield _format_sse("done", {"ok": True})


@router.post("/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    """流式问答主接口（SSE）。"""
    return StreamingResponse(
        _chat_sse_generator(req.input, req.thread_id, top_k=req.top_k),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/models/render")
def render_model_api(req: RenderRequest) -> dict[str, Any]:
    """前端在 Top-3 候选模型中点击切换时，按需渲染对应 .glb。"""
    return render_model_to_glb(req.model_id, req.json_rel_path, force=req.force)


@router.get("/models/json")
def get_model_json(json_rel_path: str = Query(..., description="相对 scripts/ 的 JSON 路径")) -> dict[str, Any]:
    """安全读取模型 *_lite.json 内容，供前端折叠预览（防路径穿越）。"""
    scripts_root = settings.cases_scripts_dir.resolve()
    target = (scripts_root / json_rel_path).resolve()
    if not str(target).startswith(str(scripts_root)) or not target.is_file():
        raise HTTPException(status_code=404, detail=f"未找到模型 JSON：{json_rel_path}")
    return json.loads(target.read_text(encoding="utf-8"))
