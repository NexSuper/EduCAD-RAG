"""LangGraph 主状态图编排与持久化记忆入口。

职责：
- 组装 preprocess(改写+路由二合一) -> (direct_reply | 双路并行 Fan-out)：
  - 支路 A（知识图谱）：align_entities -> generate_cypher <-> check_cypher -> query_kg
  - 支路 B（三维模型）：hyde_recall_model -> rerank_models
  两条无依赖支路并行执行后，在 defer=True 的 generate_answer 节点汇合（Fan-in）；
- 绑定 SqliteSaver（data/checkpoints.sqlite）实现按 thread_id 隔离的多用户持久化记忆；
- 提供流式调用接口 `stream_chat()`（基于 LangGraph 原生 stream_mode=["custom", "values"]）。
"""

import sqlite3
from typing import Any, Iterator

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from educad_agent.agent.nodes.direct_reply import direct_reply_node
from educad_agent.agent.nodes.knowledge_path import (
    MAX_CYPHER_RETRIES,
    align_entities_node,
    check_cypher_node,
    generate_answer_node,
    generate_cypher_node,
    hyde_recall_model_node,
    query_kg_node,
    rerank_models_node,
)
from educad_agent.agent.nodes.preprocess import preprocess_node
from educad_agent.agent.state import EduCADState
from educad_agent.core.settings import settings


def _route_after_intent(state: EduCADState) -> list[str] | str:
    """专业问答时双路并行扇出（Fan-out），同时启动图谱检索与 HyDE 模型召回。"""
    if state.get("intent") == "domain_qa":
        return ["align_entities", "hyde_recall_model"]
    return "direct_reply"


def _route_after_cypher_check(state: EduCADState) -> str:
    has_err = bool(state.get("cypher_error"))
    retries = state.get("cypher_retry_count", 0)
    if has_err and retries < MAX_CYPHER_RETRIES:
        return "generate_cypher"
    return "query_kg"


def build_graph():
    """构建并编译带 SQLite 持久化记忆的 LangGraph 智能体。"""
    builder = StateGraph(EduCADState)

    # 1. 注册业务节点（generate_answer 使用 defer=True 等待两条不等长并行支路全部完成后只执行一次）
    builder.add_node("preprocess", preprocess_node)
    builder.add_node("direct_reply", direct_reply_node)
    builder.add_node("align_entities", align_entities_node)
    builder.add_node("generate_cypher", generate_cypher_node)
    builder.add_node("check_cypher", check_cypher_node)
    builder.add_node("query_kg", query_kg_node)
    builder.add_node("hyde_recall_model", hyde_recall_model_node)
    builder.add_node("rerank_models", rerank_models_node)
    builder.add_node("generate_answer", generate_answer_node, defer=True)

    # 2. 连接边与条件路由（Fan-out -> 双路并行 -> Fan-in）
    builder.add_edge(START, "preprocess")
    builder.add_conditional_edges(
        "preprocess",
        _route_after_intent,
        ["align_entities", "hyde_recall_model", "direct_reply"],
    )
    builder.add_edge("direct_reply", END)

    # 支路 A：知识图谱检索（带 Cypher 预检重试回路）
    builder.add_edge("align_entities", "generate_cypher")
    builder.add_edge("generate_cypher", "check_cypher")
    builder.add_conditional_edges(
        "check_cypher",
        _route_after_cypher_check,
        {"generate_cypher": "generate_cypher", "query_kg": "query_kg"},
    )
    builder.add_edge("query_kg", "generate_answer")

    # 支路 B：独立 HyDE 转译 + 向量粗召回 + 通用几何指纹重排
    builder.add_edge("hyde_recall_model", "rerank_models")
    builder.add_edge("rerank_models", "generate_answer")

    builder.add_edge("generate_answer", END)

    # 3. 绑定 SQLite 持久化记忆（重启不丢对话）
    db_path = settings.checkpoint_db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    return builder.compile(checkpointer=checkpointer)


# 全局编译好的图实例，供命令行、FastAPI 等直接复用
educad_graph = build_graph()


def stream_chat(user_input: str, thread_id: str = "demo_user") -> Iterator[tuple[str, Any]]:
    """流式执行一轮对话，依次产出 ("custom", 思考步骤) 与 ("values", 最新完整状态)。"""
    config = {"configurable": {"thread_id": thread_id}}
    yield from educad_graph.stream(
        {"user_input": user_input},
        config=config,
        stream_mode=["custom", "values"],
    )


if __name__ == "__main__":
    # 命令行两轮连续对话实测（同一 thread_id 验证多轮记忆 + 关联图谱 + HyDE 模型召回）
    test_thread = "step8_smoke_test"
    questions = [
        "什么是相贯线？",
    ]

    for turn, q in enumerate(questions, 1):
        print(f"\n{'=' * 25} 第 {turn} 轮提问 {'=' * 25}")
        print(f"用户：{q}\n")
        final_state: dict[str, Any] = {}
        for mode, chunk in stream_chat(q, thread_id=test_thread):
            if mode == "custom":
                print(f"  [思考进度 | {chunk.get('step')}] {chunk.get('msg')}")
            elif mode == "values":
                final_state = chunk

        print("\n--- 最终回答 ---")
        print(final_state.get("final_answer", ""))
        sel = final_state.get("selected_model")
        if sel:
            print(f"\n[配套三维模型] model_id={sel['model_id']} | path={sel['json_rel_path']} | score={sel['score']}")
        sub = final_state.get("kg_subgraph") or {}
        print(f"[局部知识子图] 节点数={len(sub.get('nodes', []))}, 边数={len(sub.get('edges', []))}")
