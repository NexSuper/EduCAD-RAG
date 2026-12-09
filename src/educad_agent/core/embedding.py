"""在线文本向量化（Embedding）客户端模块。

职责：
- 通过 OpenAI 兼容接口调用在线 Embedding 服务（如硅基流动 / 通义百炼 BAAI/bge-m3）；
- 支持分批编码（避免单次请求超限）与 L2 归一化，直接输出 Faiss 所需的 float32 二维数组。
"""

import numpy as np
from openai import OpenAI

from educad_agent.core.settings import settings


class EmbeddingClient:
    """轻量级在线 Embedding 客户端（无需本地安装 PyTorch）。"""

    def __init__(self, batch_size: int = 32) -> None:
        if not settings.embedding_api_key:
            raise ValueError("未检测到 EMBEDDING_API_KEY，请先在项目根目录 .env 中配置。")

        self.client = OpenAI(
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
        )
        self.model = settings.embedding_model
        self.batch_size = batch_size

    def embed_texts(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        """批量将文本列表编码为 float32 向量矩阵，形状为 (len(texts), dim)。"""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            # 按 index 排序确保返回顺序与输入严格一致
            batch_vecs = [item.embedding for item in sorted(resp.data, key=lambda x: x.index)]
            vectors.extend(batch_vecs)

        arr = np.asarray(vectors, dtype=np.float32)
        if normalize:
            # L2 归一化后，内积（IndexFlatIP）即等价于余弦相似度
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.clip(norms, 1e-12, None)
        return arr

    def embed_query(self, text: str, normalize: bool = True) -> np.ndarray:
        """编码单条查询文本，返回形状为 (1, dim) 的 float32 数组，可直接送入 faiss.search。"""
        return self.embed_texts([text], normalize=normalize)


def get_embedding_client(batch_size: int = 32) -> EmbeddingClient:
    """工厂函数：按需创建 EmbeddingClient（避免 import 时就强制校验环境变量）。"""
    return EmbeddingClient(batch_size=batch_size)


if __name__ == "__main__":
    client = get_embedding_client()
    samples = ["正垂面具有积聚性", "垂直于V面的平面在正面投影积聚为一条斜直线", "法兰盘圆周均布孔"]
    vecs = client.embed_texts(samples)
    print(f"[向量化测试] 模型={client.model}, 矩阵形状={vecs.shape}, dtype={vecs.dtype}")

    # 归一化后直接点积即可得到余弦相似度
    sim_related = float(vecs[0] @ vecs[1])
    sim_unrelated = float(vecs[0] @ vecs[2])
    print(f"[语义相似度测试] 相关句相似度={sim_related:.4f}, 无关句相似度={sim_unrelated:.4f}")
