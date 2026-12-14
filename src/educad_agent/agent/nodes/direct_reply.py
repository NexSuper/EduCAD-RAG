"""通用对话与非领域问题兜底回复节点（Step 7）。

职责：
- 当 router_node 判定为 general_chat 时，直接由大模型给出友好简洁回复；
- 将本轮 (user, assistant) 对话追加到 history_messages 供后续多轮记忆使用。
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.config import get_stream_writer

from educad_agent.agent.state import EduCADState
from educad_agent.core.llm import get_llm
from educad_agent.core.settings import settings

_SYSTEM_PROMPT = """你是 EduCAD-Agent，一名友好、专业的工程图学与 CAD 教学助手。
当前用户的输入属于日常交流或非工程图学问题，请给出简洁、自然的中文回复；
如果是打招呼或询问你的能力，可以简短介绍你能解答工程图学概念并展示对应的三维 CAD 教学模型。"""


def _emit(step: str, msg: str) -> None:
    try:
        get_stream_writer()({"type": "step", "step": step, "msg": msg})
    except RuntimeError:
        pass


def direct_reply_node(state: EduCADState) -> dict:
    """直接回复非专业问题并更新多轮对话历史。"""
    user_input = state["user_input"]
    query = state.get("rewritten_query") or user_input
    history = list(state.get("history_messages") or [])

    _emit("direct_reply", "走通用对话通路，正在生成回复...")
    llm = get_llm(temperature=0.5, streaming=True, tier="fast")
    resp = llm.invoke([
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=query),
    ])
    answer = resp.content.strip()

    # 追加本轮完整问答并截断保留最近 N 轮
    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": answer})
    history = history[-(settings.history_turns * 2) :]

    return {
        "final_answer": answer,
        "selected_model": None,
        "history_messages": history,
    }
