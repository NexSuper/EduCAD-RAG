"""知识图谱入库与元数据导出模块。

职责：
- 读取抽取后的三元组 JSON，创建节点唯一约束并以断点续传方式批量导入 Neo4j；
- 导入完成后自动调用 neo4j_client 导出图谱模式层说明书（data/kg/cad_kg_metadata.json）。
"""
