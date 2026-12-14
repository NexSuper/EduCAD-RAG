"""LangGraph 各节点 Pydantic 结构化输出模板（Step 7）。

职责：
- 配合 core/llm.py 中的 `get_structured_llm(schema)` 使用；
- 强约束大模型输出固定字段与类型，彻底替代老旧的 JsonOutputParser。
"""

from typing import Literal

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    """首轮无历史时的纯意图路由输出结构（跳过改写，减少输出 Token）。"""

    intent: Literal["domain_qa", "general_chat"] = Field(
        description=(
            "若问题涉及工程图学概念、投影规律、立体/组合体视图、或需要查找/展示三维 CAD 模型，"
            "选 'domain_qa'；若只是打招呼、闲聊或与工程制图/CAD 完全无关的话题，选 'general_chat'。"
        )
    )
    reason: str = Field(description="一句话说明路由判断依据（20字以内）")


class PreprocessDecision(BaseModel):
    """多轮对话预处理（语义改写 + 意图路由二合一）的单次结构化输出。"""

    rewritten_query: str = Field(
        description=(
            "结合历史对话消除“它/这个/两者/那另一种”等指代后的完整独立中文问句；"
            "若原问题已表达完整或仅是打招呼，则直接保持原意输出。"
        )
    )
    intent: Literal["domain_qa", "general_chat"] = Field(
        description=(
            "若改写后的问题涉及工程图学概念、投影规律、视图表达或需要查找/展示三维 CAD 模型，"
            "选 'domain_qa'；若只是打招呼、感谢、闲聊或与工程制图/CAD 完全无关，选 'general_chat'。"
        )
    )
    reason: str = Field(description="一句话说明路由判断依据（20字以内）")


class ExtractedTerms(BaseModel):
    """实体候选词抽取节点的输出结构（供 Step 8 去 Milvus 对齐 Neo4j 标准节点）。"""

    terms: list[str] = Field(
        default_factory=list,
        description="从用户问题中提取的 1~5 个工程图学核心概念、几何体、性质或方法关键词",
    )


class CypherPlan(BaseModel):
    """Cypher 生成节点的输出结构（供 Step 8 校验并查询 Neo4j）。"""

    queries: list[str] = Field(
        default_factory=list,
        description="1~3 条只读 Cypher 查询语句（仅使用 MATCH/WHERE/RETURN，严禁修改数据库）",
    )


class ModelRerankResult(BaseModel):
    """CAD 候选模型结构特征重排节点的输出结构。"""

    ranked_model_ids: list[str] = Field(
        description="按与用户问题所述几何外形/概念的真实吻合度从高到低重排后的 model_id 列表"
    )
    reason: str = Field(
        description="用简洁中文一句话说明为何新 Top-1 最匹配，以及外形不符的候选为何降权"
    )
