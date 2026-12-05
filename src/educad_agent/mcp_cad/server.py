"""FastMCP 参数化 CAD 工具服务端（采用现代 Streamable HTTP / stdio 协议）。

职责：
- 将查询模型信息、校验并编辑参数化模型、渲染多视图等能力封装为标准 MCP Tools；
- 通过 Streamable HTTP（/mcp 单端点）或 stdio 对外暴露，供 LangGraph 智能体动态调用。
"""
