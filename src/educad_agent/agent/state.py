"""LangGraph 全局状态（EduCADState）定义模块（Step 7）。

职责：
- 相当于工作流的“共享病历本”，定义在各节点之间流转的全部字段；
- `total=False` 允许启动时只传入 `user_input`，其余字段由下游节点按需填充。
"""

from typing import Any, Literal, TypedDict

IntentType = Literal["domain_qa", "general_chat"]


class EduCADState(TypedDict, total=False):
    # ---------- 1. 基础对话与多轮记忆 ----------
    user_input: str                         # 用户本轮原始提问
    rewritten_query: str                    # 结合历史做完指代消解后的完整问题
    history_messages: list[dict[str, str]]  # 多轮对话历史 [{"role": "user/assistant", "content": "..."}]
    intent: IntentType                      # 路由意图：专业图谱+模型问答 vs 通用闲聊
    intent_reason: str                      # 路由判断简述（便于思考过程展示）

    # ---------- 2. 知识图谱召回区（Step 8 填充） ----------
    extracted_terms: list[str]              # 从问题抽出的工程图学候选词
    matched_entities: list[dict[str, Any]]  # Milvus 对齐出的 Neo4j 规范实体列表
    cypher_queries: list[str]               # 大模型生成的 Cypher 查询语句
    cypher_error: str                       # Neo4j EXPLAIN 校验报错信息（供重试自纠）
    cypher_retry_count: int                 # Cypher 自纠重试次数（防止死循环）
    kg_records: list[dict[str, Any]]        # Neo4j 执行返回的知识点与关联记录
    kg_subgraph: dict[str, Any]             # 供前端 PyVis 可视化的局部图谱 {"nodes": [...], "edges": [...]}

    # ---------- 3. CAD 模型召回与展示区（Step 8 & 9 填充） ----------
    model_top_k: int                        # 前端指定召回的候选 CAD 模型数量（默认 3，范围 1~5）
    cad_hyde_query: str                     # HyDE 转译出的英文建模步骤查询文本
    matched_models: list[dict[str, Any]]    # Milvus 召回的 Top-K CAD 模型候选
    selected_model: dict[str, Any] | None   # 最终选中的展示模型（含 model_id / json_rel_path / glb_path）

    # ---------- 4. 最终输出 ----------
    final_answer: str                       # 返回给用户的最终回答文本
