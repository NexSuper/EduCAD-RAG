"""智能体各节点 Pydantic 结构化输出模型定义。

职责：
- 为意图路由、实体抽取、案例结构重排、Cypher 生成、自然语言编辑参数解析等节点提供强类型 Schema；
- 配合 llm.with_structured_output 使用，替代老旧的 JsonOutputParser 文本解析。
"""
