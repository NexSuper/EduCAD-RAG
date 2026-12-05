"""FastAPI 核心 API 路由定义。

职责：
- POST /api/chat/stream：直接消费 LangGraph astream(stream_mode=["custom", "messages"]) 推送 SSE 思考过程与流式回答；
- GET /api/models & POST /api/models/{model_id}/select：提供教学模型列表查询与当前激活模型切换接口。
"""
