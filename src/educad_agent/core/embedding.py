"""文本向量化（Embedding）封装模块。

职责：
- 加载本地或 HuggingFace 开源中文/多语言向量模型（如 BAAI/bge-m3 或 bge-large-zh-v1.5）；
- 自动检测 CUDA/CPU 设备，提供统一的文本编码与归一化接口供 Faiss 索引和检索使用。
"""
