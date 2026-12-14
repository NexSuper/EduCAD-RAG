"""前置理解与路由二合一节点（合并原 rewrite + router）。

优化点：
- 首轮无历史对话：完全跳过上下文改写，仅做极简意图路由（RouteDecision），省去改写 Prompt 与输出 Token；
- 多轮追问有历史：用单次结构化 LLM 调用（PreprocessDecision）同步完成“指代消解 + 意图分类”，
  将原本 2 次串行 LLM 往返压缩为 1 次。
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.config import get_stream_writer

from educad_agent.agent.schemas import PreprocessDecision, RouteDecision
from educad_agent.agent.state import EduCADState
from educad_agent.core.llm import get_structured_llm
from educad_agent.core.settings import settings

_FIRST_TURN_PROMPT = """你是工程图学与 CAD 教学系统的意图路由器。请判断用户问题应进入哪条处理通路：
- domain_qa：涉及工程图学/画法几何概念（如投影法、正投影、积聚性、三视图、截交线、相贯线、组合体、尺寸标注等），或希望查找、查看、理解某个三维 CAD 零件/建模结构。
- general_chat：纯粹的打招呼、感谢、闲聊、自我介绍询问，或完全与工程制图/CAD 无关的问题。"""

_MULTI_TURN_PROMPT = """你是工程图学与 CAD 教学系统的前置语义理解与路由模块。
请根据【历史对话】与【当前用户输入】，一次性完成两项任务：
1. 语义改写（rewritten_query）：若当前输入包含“它”“这个”“两者”“那另一种呢”等指代或省略，依据历史补全为完整、独立的中文问句；若已完整或是闲聊，保持原意。
2. 意图判断（intent）：
   - domain_qa：涉及工程图学/画法几何概念、投影规律、视图表达，或查找/理解三维 CAD 零件结构；
   - general_chat：打招呼、感谢、闲聊、自我介绍询问或与工程图学/CAD 完全无关。"""


def _emit(step: str, msg: str) -> None:
    """安全发送 LangGraph 流式进度事件（脱离图单独单测时静默跳过）。"""
    try:
        get_stream_writer()({"type": "step", "step": step, "msg": msg})
    except RuntimeError:
        pass


def preprocess_node(state: EduCADState) -> dict:
    """合并后的前置预处理节点：首轮跳过改写，多轮单次完成改写+路由。"""
    user_input = state["user_input"].strip()
    history = state.get("history_messages") or []

    # 情况 1：首轮提问（无历史上下文），直接跳过改写，仅做极简路由（快模型）
    if not history:
        decision: RouteDecision = get_structured_llm(RouteDecision, temperature=0.0, tier="fast").invoke([
            SystemMessage(content=_FIRST_TURN_PROMPT),
            HumanMessage(content=user_input),
        ])
        _emit(
            "preprocess",
            f"首轮跳过改写 | 意图：{decision.intent}（{decision.reason}）",
        )
        return {
            "rewritten_query": user_input,
            "intent": decision.intent,
            "intent_reason": decision.reason,
            "cypher_retry_count": 0,
            "cypher_error": "",
        }

    # 情况 2：多轮追问，截取最近 N 轮历史，单次快模型同步完成指代消解 + 意图分类
    recent = history[-(settings.history_turns * 2) :]
    history_text = "\n".join(f"{m['role']}: {m['content']}" for m in recent)

    result: PreprocessDecision = get_structured_llm(PreprocessDecision, temperature=0.0, tier="fast").invoke([
        SystemMessage(content=_MULTI_TURN_PROMPT),
        HumanMessage(content=f"【历史对话】\n{history_text}\n\n【当前用户输入】\n{user_input}"),
    ])
    rewritten = result.rewritten_query.strip() or user_input

    _emit(
        "preprocess",
        f"上下文改写：{rewritten} | 意图：{result.intent}（{result.reason}）",
    )
    return {
        "rewritten_query": rewritten,
        "intent": result.intent,
        "intent_reason": result.reason,
        "cypher_retry_count": 0,
        "cypher_error": "",
    }
