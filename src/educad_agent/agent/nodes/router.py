"""两路意图路由节点（Step 7）。

职责：
- 使用 get_structured_llm(RouteDecision) 判断用户问题该走：
  1. domain_qa   ：工程图学知识点问答 / 寻找或讲解三维 CAD 模型（交给 Step 8）；
  2. general_chat：打招呼、闲聊或非本领域话题（交给 direct_reply）。
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.config import get_stream_writer

from educad_agent.agent.schemas import RouteDecision
from educad_agent.agent.state import EduCADState
from educad_agent.core.llm import get_structured_llm

_SYSTEM_PROMPT = """你是工程图学与 CAD 教学系统的意图路由器。请判断用户问题应进入哪条处理通路：
- domain_qa：涉及工程图学/画法几何概念（如投影法、正投影、积聚性、三视图、截交线、相贯线、组合体、尺寸标注等），或希望查找、查看、理解某个三维 CAD 零件/建模结构。
- general_chat：纯粹的打招呼、感谢、闲聊、自我介绍询问，或完全与工程制图/CAD 无关的问题。"""


def _emit(step: str, msg: str) -> None:
    try:
        get_stream_writer()({"type": "step", "step": step, "msg": msg})
    except RuntimeError:
        pass


def router_node(state: EduCADState) -> dict:
    """对转写后的问题做二分类路由。"""
    query = state.get("rewritten_query") or state["user_input"]
    structured_llm = get_structured_llm(RouteDecision, temperature=0.0)

    decision: RouteDecision = structured_llm.invoke([
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=query),
    ])

    _emit("router", f"意图识别：{decision.intent}（{decision.reason}）")
    return {
        "intent": decision.intent,
        "intent_reason": decision.reason,
    }
