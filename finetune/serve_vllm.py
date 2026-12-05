"""vLLM 本地推理服务启动脚本。

职责：
- 将合并后的微调模型（或基座模型 + 多 LoRA 适配器）通过 vLLM 启动为 OpenAI 兼容 API 服务；
- 启动后在 .env 中设置 LLM_PROVIDER=vllm 即可无缝接入 EduCAD-Agent 主流程。
"""
