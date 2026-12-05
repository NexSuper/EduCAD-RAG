"""FastAPI 应用启动入口。

职责：
- 初始化 FastAPI 实例、CORS 中间件与生命周期钩子（初始化数据库连接/MCP 客户端）；
- 挂载 data/cases/assets/ 静态目录（/assets），供前端直接加载五视图 PNG 与 .glb 3D 模型。
"""
