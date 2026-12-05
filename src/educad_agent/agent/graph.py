"""LangGraph 状态图编译与执行入口。

职责：
- 组装 rewrite -> router -> (knowledge_path / edit_path / direct_reply) 双通路工作流及 Cypher 自校验循环；
- 绑定 SqliteSaver 实现按 thread_id 隔离的多用户持久化记忆；
- 提供导出 Mermaid 架构图工具函数及异步流式调用接口（astream）。
"""
