"""工程制图知识图谱抽取模块。

职责：
- 从 data/raw/ 中的工程制图教材与课程资料文本中抽取结构化三元组；
- 使用 llm.with_structured_output 对齐论文 4 类节点（ConceptCategory / Concept / ModelFeature / AnalyticalMethod）与 5 类关系；
- 支持断点续跑，并将结果保存至 data/kg/kg_triples.json。
"""
