"""Milvus 向量数据库客户端封装模块（现代 MilvusClient 高层 API）。

职责：
- 连接本地 Milvus Docker（默认 http://127.0.0.1:19530）；
- 管理两张核心向量集合：
  1. educad_kg_entities：存储 Neo4j 规范实体名，用于把用户口语化提问对齐到标准图谱节点；
  2. educad_cad_models ：存储 CAD 模型自然语言描述，用于按语义召回 model_id 与对应 JSON 路径；
- 提供 upsert 幂等写入、断点存在性查询与余弦相似度检索（COSINE）。
"""

from typing import Any

import numpy as np
from pymilvus import DataType, MilvusClient

from educad_agent.core.settings import settings

KG_ENTITY_COLLECTION = "educad_kg_entities"
CAD_MODEL_COLLECTION = "educad_cad_models"


def _to_vec_list(vec: np.ndarray | list[float]) -> list[float]:
    """将 (1, dim) 或 (dim,) 的 numpy 向量统一转为 Python list[float]。"""
    if isinstance(vec, np.ndarray):
        return vec.reshape(-1).astype(np.float32).tolist()
    return [float(x) for x in vec]


class EduCADMilvusClient:
    """面向 EduCAD-Agent 的精简 Milvus 客户端。"""

    def __init__(self) -> None:
        self.client = MilvusClient(
            uri=settings.milvus_uri,
            token=settings.milvus_token,
            db_name=settings.milvus_db,
        )

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "EduCADMilvusClient":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # ---------------------- 1. 创建集合与索引 ----------------------
    def ensure_kg_entity_collection(self, dim: int, recreate: bool = False) -> None:
        """确保图谱实体对齐集合存在（主键为规范实体名 name）。"""
        if recreate and self.client.has_collection(KG_ENTITY_COLLECTION):
            self.client.drop_collection(KG_ENTITY_COLLECTION)
        if self.client.has_collection(KG_ENTITY_COLLECTION):
            return

        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("name", DataType.VARCHAR, max_length=256, is_primary=True)
        schema.add_field("entity_type", DataType.VARCHAR, max_length=64)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=dim)

        index_params = self.client.prepare_index_params()
        index_params.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")

        self.client.create_collection(
            collection_name=KG_ENTITY_COLLECTION,
            schema=schema,
            index_params=index_params,
        )

    def ensure_cad_model_collection(self, dim: int, recreate: bool = False) -> None:
        """确保 CAD 模型描述集合存在（主键为 model_id，如 '00000003'）。"""
        if recreate and self.client.has_collection(CAD_MODEL_COLLECTION):
            self.client.drop_collection(CAD_MODEL_COLLECTION)
        if self.client.has_collection(CAD_MODEL_COLLECTION):
            return

        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("model_id", DataType.VARCHAR, max_length=64, is_primary=True)
        schema.add_field("json_rel_path", DataType.VARCHAR, max_length=256)
        schema.add_field("description", DataType.VARCHAR, max_length=8192)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=dim)

        index_params = self.client.prepare_index_params()
        index_params.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")

        self.client.create_collection(
            collection_name=CAD_MODEL_COLLECTION,
            schema=schema,
            index_params=index_params,
        )

    # ---------------------- 2. 幂等写入与断点查询 ----------------------
    def upsert_entities(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        res = self.client.upsert(collection_name=KG_ENTITY_COLLECTION, data=rows)
        return int(res.get("upsert_count", len(rows)))

    def upsert_models(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        res = self.client.upsert(collection_name=CAD_MODEL_COLLECTION, data=rows)
        return int(res.get("upsert_count", len(rows)))

    def get_existing_model_ids(self, candidate_ids: list[str]) -> set[str]:
        """批量检查哪些 model_id 已入库，用于断点续传跳过。"""
        if not candidate_ids or not self.client.has_collection(CAD_MODEL_COLLECTION):
            return set()
        found = self.client.get(
            collection_name=CAD_MODEL_COLLECTION,
            ids=candidate_ids,
            output_fields=["model_id"],
        )
        return {item["model_id"] for item in found}

    # ---------------------- 3. 向量相似度检索 ----------------------
    def search_entities(
        self, query_vec: np.ndarray | list[float], top_k: int = 3, threshold: float = 0.60
    ) -> list[dict[str, Any]]:
        """检索与用户口语最相近的 Neo4j 规范实体名。"""
        if not self.client.has_collection(KG_ENTITY_COLLECTION):
            return []
        hits = self.client.search(
            collection_name=KG_ENTITY_COLLECTION,
            data=[_to_vec_list(query_vec)],
            limit=top_k,
            output_fields=["name", "entity_type"],
            search_params={"metric_type": "COSINE"},
        )[0]
        return [
            {
                "name": h["entity"]["name"],
                "entity_type": h["entity"]["entity_type"],
                "score": round(float(h["distance"]), 4),
            }
            for h in hits
            if float(h["distance"]) >= threshold
        ]

    def search_models(
        self, query_vec: np.ndarray | list[float], top_k: int = 3
    ) -> list[dict[str, Any]]:
        """按自然语言描述召回最相关的 CAD 模型（返回 model_id、JSON 路径与描述）。"""
        if not self.client.has_collection(CAD_MODEL_COLLECTION):
            return []
        hits = self.client.search(
            collection_name=CAD_MODEL_COLLECTION,
            data=[_to_vec_list(query_vec)],
            limit=top_k,
            output_fields=["model_id", "json_rel_path", "description"],
            search_params={"metric_type": "COSINE"},
        )[0]
        return [
            {
                "model_id": h["entity"]["model_id"],
                "json_rel_path": h["entity"]["json_rel_path"],
                "description": h["entity"]["description"],
                "score": round(float(h["distance"]), 4),
            }
            for h in hits
        ]


def get_milvus_client() -> EduCADMilvusClient:
    """工厂函数：按需创建 Milvus 客户端。"""
    return EduCADMilvusClient()


if __name__ == "__main__":
    with get_milvus_client() as mc:
        cols = mc.client.list_collections()
        print(f"[连通性测试] 成功连接 Milvus ({settings.milvus_uri})!")
        print(f"[当前集合列表] {cols}")
