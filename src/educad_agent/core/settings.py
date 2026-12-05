"""全局配置管理模块。

职责：
- 基于 pydantic-settings 读取并校验 .env 中的环境变量（LLM、Neo4j、Embedding、MCP 等）；
- 统一管理项目根目录、data/、案例脚本、索引及 SQLite 记忆库等路径配置。
"""
