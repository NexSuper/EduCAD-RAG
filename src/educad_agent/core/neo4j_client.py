"""Neo4j 图数据库客户端封装模块。

职责：
- 管理 Neo4j Driver 连接生命周期，提供单条查询与 UNWIND 批量事务写入（MERGE 去重）；
- 提供 Cypher 语法预检（EXPLAIN 校验）功能，配合 LangGraph 自纠环防止查询报错；
- 导出图谱模式层元数据（cad_kg_metadata.json）及全量实体名称列表。
"""
