"""上下文语义转写与指代消解节点（Step 7）。

职责：
- 首轮无历史时直接透传原问题（省去多余 LLM 调用）；
- 多轮追问时结合最近对话历史补全代词（如“它”“这两个”）为清晰独立的问句；
- 通过 LangGraph 原生 get_stream_writer() 向前端推送思考进度。
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.config import get_stream_writer

from educad_agent.agent.state import EduCADState
from educad_agent.core.llm import get_llm
from educad_agent.core.settings import settings

_SYSTEM_PROMPT = """你是工程图学助教的语义理解模块。
请结合【历史对话】把【当前用户输入】改写为一句清晰、完整、无指代歧义的中文问句。
要求：
1. 如果当前输入包含“它”“这个”“两者”“那另一种呢”等指代或省略，请依据历史补全具体术语；
2. 如果当前输入已经表达完整（或只是打招呼），直接原样输出即可；
3. 只输出改写后的那一句话，不要解释，不要回答问题。"""


def _emit(step: str, msg: str) -> None:
    """安全发送 LangGraph 流式进度事件（脱离图单独单测时静默跳过）。"""
    try:
        get_stream_writer()({"type": "step", "step": step, "msg": msg})
    except RuntimeError:
        pass


def rewrite_node(state: EduCADState) -> dict:
    """结合历史对话转写用户输入，并重置本轮中间状态。"""
    user_input = state["user_input"].strip()
    history = state.get("history_messages") or []

    # 首轮没有历史记录，无需多花一次 LLM 调用
    if not history:
        _emit("rewrite", f"首轮提问，直接使用原问题：{user_input}")
        return {
            "rewritten_query": user_input,
            "cypher_retry_count": 0,
            "cypher_error": "",
        }

    # 只截取最近 N 轮（每轮 2 条消息：user + assistant）
    recent = history[-(settings.history_turns * 2) :]
    history_text = "\n".join(f"{m['role']}: {m['content']}" for m in recent)

    llm = get_llm(temperature=0.0)
    resp = llm.invoke([
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=f"【历史对话】\n{history_text}\n\n【当前用户输入】\n{user_input}"),
    ])
    rewritten = resp.content.strip() or user_input

    _emit("rewrite", f"上下文转写完成：{rewritten}")
    return {
        "rewritten_query": rewritten,
        "cypher_retry_count": 0,
        "cypher_error": "",
    }
