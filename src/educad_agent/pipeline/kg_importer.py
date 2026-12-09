"""知识图谱入库 Neo4j 与模式层元数据导出模块（Step 5）。

职责：
- 读取 data/kg/kg_triples.json，按标签与关系类型分组，用 UNWIND + MERGE 幂等批量写入 Neo4j；
- 所有节点与关系均绑定 project="EduCAD"，支持重复运行去重，以及 --clear 安全重建当前项目数据；
- 入库完成后自动导出图谱结构说明书 data/kg/cad_kg_metadata.json（供后续 LangGraph 生成 Cypher）。
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from educad_agent.core.neo4j_client import Neo4jClient, get_neo4j_client
from educad_agent.core.settings import settings

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _safe_ident(value: str, fallback: str) -> str:
    """校验 Cypher 标签/关系名，避免非法字符导致语法报错。"""
    cleaned = (value or "").strip()
    return cleaned if _IDENT_RE.match(cleaned) else fallback


def ensure_constraints(client: Neo4jClient, labels: set[str]) -> None:
    """为每种节点标签创建 (project, name) 唯一索引/约束，加速 MERGE 并防重复。"""
    for label in sorted(labels):
        name = f"uniq_{client.project.lower()}_{label.lower()}_name"
        cypher = (
            f"CREATE CONSTRAINT {name} IF NOT EXISTS "
            f"FOR (n:`{label}`) REQUIRE (n.project, n.name) IS UNIQUE"
        )
        try:
            client.run_write(cypher)
        except Exception as exc:
            # 社区版低版本若不支持复合唯一约束，降级为普通索引继续导入
            print(f"[提示] 跳过约束 {name}：{exc}")


def clear_project_graph(client: Neo4jClient) -> None:
    """只清空当前项目（project=EduCAD）的节点与关系，不影响同库其他项目。"""
    client.run_write(
        "MATCH (n {project: $project}) DETACH DELETE n",
        {"project": client.project},
    )
    print(f"[清理完成] 已清空 project={client.project} 下的历史图谱数据。")


def import_entities(client: Neo4jClient, entities: list[dict]) -> int:
    """按节点标签分组，用 UNWIND + MERGE 批量写入实体。"""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for ent in entities:
        name = (ent.get("name") or "").strip()
        if not name:
            continue
        label = _safe_ident(ent.get("type", ""), "GeometricEntity")
        grouped[label].append({
            "name": name,
            "definition": ent.get("definition", ""),
            "detail": ent.get("detail", ""),
            "source_chapters": ent.get("source_chapters", []),
        })

    ensure_constraints(client, set(grouped.keys()))

    total = 0
    for label, rows in grouped.items():
        cypher = f"""
        UNWIND $rows AS row
        MERGE (n:`{label}` {{project: $project, name: row.name}})
        SET n.definition = row.definition,
            n.detail = row.detail,
            n.source_chapters = row.source_chapters
        """
        client.run_write(cypher, {"rows": rows, "project": client.project})
        total += len(rows)
    return total


def import_relations(client: Neo4jClient, relations: list[dict]) -> int:
    """按 (头标签, 关系类型, 尾标签) 分组，用 UNWIND + MERGE 批量写入关系。"""
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for rel in relations:
        subj = (rel.get("subject") or "").strip()
        obj = (rel.get("object") or "").strip()
        if not subj or not obj or subj == obj:
            continue
        s_label = _safe_ident(rel.get("subject_type", ""), "GeometricEntity")
        o_label = _safe_ident(rel.get("object_type", ""), "GeometricEntity")
        rel_type = _safe_ident(rel.get("relation", ""), "BELONGS_TO").upper()
        grouped[(s_label, rel_type, o_label)].append({
            "subject": subj,
            "object": obj,
            "description": rel.get("description", ""),
        })

    total = 0
    for (s_label, rel_type, o_label), rows in grouped.items():
        cypher = f"""
        UNWIND $rows AS row
        MATCH (a:`{s_label}` {{project: $project, name: row.subject}})
        MATCH (b:`{o_label}` {{project: $project, name: row.object}})
        MERGE (a)-[r:`{rel_type}`]->(b)
        SET r.project = $project,
            r.description = row.description
        """
        client.run_write(cypher, {"rows": rows, "project": client.project})
        total += len(rows)
    return total


def run_import(triples_path: Path | None = None, clear_first: bool = False) -> dict:
    """执行完整入库并导出 cad_kg_metadata.json。"""
    src = triples_path or settings.kg_triples_path
    if not src.exists():
        raise FileNotFoundError(f"未找到三元组文件：{src}，请先运行 kg_extractor.py")

    data = json.loads(src.read_text(encoding="utf-8"))
    entities = data.get("entities", [])
    relations = data.get("relations", [])

    with get_neo4j_client() as client:
        client.verify_connectivity()
        if clear_first:
            clear_project_graph(client)

        e_cnt = import_entities(client, entities)
        r_cnt = import_relations(client, relations)
        metadata = client.export_metadata()

        # 回查库中实际节点数与关系数
        node_num = client.run_query(
            "MATCH (n {project: $p}) RETURN count(n) AS c", {"p": client.project}
        )[0]["c"]
        rel_num = client.run_query(
            "MATCH (a {project: $p})-[r]->(b {project: $p}) RETURN count(r) AS c",
            {"p": client.project},
        )[0]["c"]

    print(f"[入库完成] 本次写入 实体={e_cnt}, 关系={r_cnt} | 库内实际 节点={node_num}, 关系={rel_num}")
    print(f"[元数据已导出] {settings.kg_metadata_path}")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将抽取的三元组导入 Neo4j 并导出图谱元数据")
    parser.add_argument("--clear", action="store_true", help="导入前先清空当前项目的历史图谱数据")
    args = parser.parse_args()

    meta = run_import(clear_first=args.clear)
    print("\n=== 导出的图谱元数据 (cad_kg_metadata.json) ===")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
