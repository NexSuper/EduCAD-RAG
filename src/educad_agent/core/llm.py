"""大语言模型统一工厂模块。

职责：
- 封装 OpenAI 兼容的 ChatModel 初始化逻辑（langchain-openai）；
- 支持通过配置一键切换云端 API（DeepSeek / Qwen）或本地 vLLM 微调模型；
- 为下游节点提供统一的 with_structured_output 结构化输出调用入口。
"""
