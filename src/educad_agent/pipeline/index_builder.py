"""Milvus 双集合向量索引离线构建脚本（Step 6）。

职责：
1. 同步 Neo4j 图谱规范实体名 -> Milvus 集合 `educad_kg_entities`（用于口语提问实体对齐）；
2. 扫描 data/cases/annotations/*.txt 与 scripts/*_lite.json 配对 -> Milvus 集合 `educad_cad_models`
   （支持 --limit N 限量试导与断点续传，用于按语义召回 model_id 及对应建模 JSON）。
"""

import argparse
from pathlib import Path

from tqdm import tqdm

from educad_agent.core.embedding import EmbeddingClient, get_embedding_client
from educad_agent.core.milvus_client import EduCADMilvusClient, get_milvus_client
from educad_agent.core.neo4j_client import get_neo4j_client
from educad_agent.core.settings import settings

# Milvus description 字段上限为 8192 字节，按字节安全截断避免个别超长文件写入失败
MAX_DESC_BYTES = 7800


def _truncate_utf8(text: str, max_bytes: int = MAX_DESC_BYTES) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def build_kg_entity_index(
    emb: EmbeddingClient, mc: EduCADMilvusClient, recreate: bool = False
) -> int:
    """从 Neo4j 读取全部规范实体，向量化后写入 Milvus `educad_kg_entities`。"""
    with get_neo4j_client() as neo4j:
        rows = neo4j.run_query(
            """
            MATCH (n {project: $project})
            WHERE n.name IS NOT NULL
            RETURN DISTINCT n.name AS name,
                            head(labels(n)) AS entity_type,
                            coalesce(n.definition, '') AS definition
            ORDER BY name
            """,
            {"project": neo4j.project},
        )

    if not rows:
        print("[跳过] Neo4j 中暂无实体数据，请先运行 kg_importer.py")
        return 0

    # 拼入定义一起编码，大幅提升口语描述对齐到专业术语的召回率（主键依然只存干净的 name）
    texts = [f"{r['name']}：{r['definition']}" if r["definition"] else r["name"] for r in rows]
    vecs = emb.embed_texts(texts, normalize=True)
    mc.ensure_kg_entity_collection(dim=int(vecs.shape[1]), recreate=recreate)

    data = [
        {
            "name": r["name"],
            "entity_type": r["entity_type"] or "GeometricEntity",
            "vector": vecs[i].tolist(),
        }
        for i, r in enumerate(rows)
    ]
    count = mc.upsert_entities(data)
    print(f"[图谱实体库完成] 已写入/更新 {count} 个实体 -> educad_kg_entities (dim={vecs.shape[1]})")
    return count


def iter_paired_cad_models(limit: int | None = None) -> list[dict]:
    """扫描 annotations/ 与 scripts/，按文件名配对 {model_id}.txt <-> {model_id}_lite.json。"""
    annot_root = settings.cases_annotations_dir
    script_root = settings.cases_scripts_dir
    if not annot_root.exists() or not script_root.exists():
        raise FileNotFoundError(f"未找到模型目录：{annot_root} 或 {script_root}")

    pairs: list[dict] = []
    # 按分桶目录和文件名有序遍历，保证每次限量试导顺序一致
    for bucket_dir in sorted(p for p in annot_root.iterdir() if p.is_dir()):
        for txt_path in sorted(bucket_dir.glob("*.txt")):
            model_id = txt_path.stem
            json_rel = f"{bucket_dir.name}/{model_id}_lite.json"
            json_path = script_root / json_rel
            if not json_path.exists():
                continue
            pairs.append({
                "model_id": model_id,
                "txt_path": txt_path,
                "json_rel_path": json_rel,
            })
            if limit is not None and len(pairs) >= limit:
                return pairs
    return pairs


def build_cad_model_index(
    emb: EmbeddingClient,
    mc: EduCADMilvusClient,
    limit: int | None = 100,
    batch_size: int = 20,
    recreate: bool = False,
) -> int:
    """分批编码 CAD 模型描述并写入 Milvus `educad_cad_models`（自动断点续传）。"""
    pairs = iter_paired_cad_models(limit=limit)
    if not pairs:
        print("[跳过] 未发现可配对的模型 .txt 与 *_lite.json")
        return 0

    # 先用第 1 条探测向量维度，确保集合已就绪
    probe_text = _truncate_utf8(pairs[0]["txt_path"].read_text(encoding="utf-8").strip())
    dim = int(emb.embed_query(probe_text).shape[1])
    mc.ensure_cad_model_collection(dim=dim, recreate=recreate)

    inserted = 0
    skipped = 0
    for start in tqdm(range(0, len(pairs), batch_size), desc="写入 CAD 模型向量库"):
        batch = pairs[start : start + batch_size]
        candidate_ids = [item["model_id"] for item in batch]

        # 断点续传：跳过已入库的 model_id
        existing = set() if recreate else mc.get_existing_model_ids(candidate_ids)
        todo = [item for item in batch if item["model_id"] not in existing]
        skipped += len(batch) - len(todo)
        if not todo:
            continue

        descriptions = [
            _truncate_utf8(item["txt_path"].read_text(encoding="utf-8").strip())
            for item in todo
        ]
        vecs = emb.embed_texts(descriptions, normalize=True)

        rows = [
            {
                "model_id": item["model_id"],
                "json_rel_path": item["json_rel_path"],
                "description": descriptions[i],
                "vector": vecs[i].tolist(),
            }
            for i, item in enumerate(todo)
        ]
        inserted += mc.upsert_models(rows)

    print(
        f"[CAD 模型库完成] 本次写入={inserted}, 断点跳过={skipped}, 总目标={len(pairs)} "
        f"-> educad_cad_models (dim={dim})"
    )
    return inserted


def verify_retrieval(emb: EmbeddingClient, mc: EduCADMilvusClient) -> None:
    """运行两次检索冒烟测试：1) 中文口语对齐图谱实体；2) HyDE 建模描述召回模型 JSON。"""
    print("\n=== 1. 图谱实体口语对齐测试 ===")
    q_entity = "直线投影缩成一个点是什么性质"
    ent_hits = mc.search_entities(emb.embed_query(q_entity), top_k=3, threshold=0.45)
    print(f"查询：{q_entity}")
    for h in ent_hits:
        print(f"  -> {h['name']} ({h['entity_type']})  score={h['score']}")

    print("\n=== 2. HyDE 建模风格召回 CAD 模型测试 ===")
    q_hyde = (
        "Step 1 - Prism: Create a cylindrical solid by extruding a circular profile along the Z-axis.\n"
        "Step 2 - Prism: Create a second cylindrical solid along the X-axis intersecting the first cylinder.\n"
        "Step 3 - Fuse: Boolean union the two intersecting cylinders, then Cut a through hole."
    )
    model_hits = mc.search_models(emb.embed_query(q_hyde), top_k=3)
    for h in model_hits:
        json_full = settings.cases_scripts_dir / h["json_rel_path"]
        first_line = h["description"].splitlines()[0] if h["description"] else ""
        print(
            f"  -> model_id={h['model_id']} | score={h['score']} | "
            f"JSON存在={json_full.exists()} ({h['json_rel_path']})"
        )
        print(f"     首行摘要: {first_line[:100]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="构建 Milvus 双集合向量索引（图谱实体 + CAD 模型）")
    parser.add_argument("--limit", type=int, default=100, help="导入前 N 个 CAD 模型（设为 0 则导全量）")
    parser.add_argument("--batch-size", type=int, default=20, help="单批向量化与写入条数")
    parser.add_argument("--recreate", action="store_true", help="重建集合（清空旧向量）")
    args = parser.parse_args()

    model_limit = None if args.limit <= 0 else args.limit
    emb_client = get_embedding_client(batch_size=args.batch_size)

    with get_milvus_client() as milvus:
        build_kg_entity_index(emb_client, milvus, recreate=args.recreate)
        build_cad_model_index(
            emb_client, milvus, limit=model_limit, batch_size=args.batch_size, recreate=args.recreate
        )
        verify_retrieval(emb_client, milvus)
