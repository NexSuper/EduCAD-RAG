"""Neo4j 图数据库客户端封装模块。

职责：
- 管理 Neo4j Driver 连接（支持 with 上下文管理，自动关闭连接）；
- 提供查询（run_query）、事务写入（run_write）与 Cypher 语法预检（validate_cypher）；
- 提供全量实体名称拉取（供 Faiss 建索引）与图谱模式层元数据导出（cad_kg_metadata.json）。
"""

import json
from pathlib import Path
from typing import Any

from neo4j import GraphDatabase

from educad_agent.core.settings import settings


class Neo4jClient:
    """面向 EduCAD-Agent 的精简 Neo4j 客户端。"""

    def __init__(self) -> None:
        if not settings.neo4j_password:
            raise ValueError("未检测到 NEO4J_PASSWORD，请先在项目根目录 .env 中配置。")

        self.project = settings.neo4j_project
        self.driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )

    def close(self) -> None:
        self.driver.close()

    def __enter__(self) -> "Neo4jClient":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def verify_connectivity(self) -> None:
        """检查与本地 Neo4j Docker 的连通性与认证是否正常。"""
        self.driver.verify_connectivity()

    def run_query(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """执行只读或单条 Cypher 语句，返回字典列表。"""
        with self.driver.session() as session:
            result = session.run(cypher, params or {})
            return [record.data() for record in result]

    def run_write(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """在托管写事务中执行 Cypher（适合 UNWIND 批量 MERGE 导入，失败自动回滚）。"""
        with self.driver.session() as session:
            return session.execute_write(
                lambda tx: [record.data() for record in tx.run(cypher, params or {})]
            )

    def validate_cypher(self, cypher: str) -> tuple[bool, str]:
        """用 EXPLAIN 仅解析语法而不实际执行，返回 (是否合法, 错误信息)。"""
        cleaned = cypher.strip()
        if not cleaned:
            return False, "Cypher 语句为空"
        try:
            with self.driver.session() as session:
                session.run(f"EXPLAIN {cleaned}").consume()
            return True, ""
        except Exception as exc:
            return False, str(exc)

    def get_all_node_names(self, label: str | None = None) -> list[str]:
        """获取当前项目下的所有规范实体名称（用于构建 Faiss 实体对齐索引）。"""
        label_part = f":`{label}`" if label else ""
        cypher = f"""
        MATCH (n{label_part})
        WHERE n.project = $project AND n.name IS NOT NULL
        RETURN DISTINCT n.name AS name
        ORDER BY name
        """
        rows = self.run_query(cypher, {"project": self.project})
        return [row["name"] for row in rows]

    def export_metadata(self, output_path: Path | None = None) -> dict[str, Any]:
        """导出当前项目图谱的模式层说明书（节点标签、属性、关系类型、三元组结构）。"""
        params = {"project": self.project}

        # 1. 节点标签及其属性键
        node_rows = self.run_query(
            """
            MATCH (n)
            WHERE n.project = $project
            UNWIND labels(n) AS label
            UNWIND keys(n) AS prop
            WITH DISTINCT label, prop
            WHERE prop <> 'project'
            RETURN label, collect(DISTINCT prop) AS properties
            ORDER BY label
            """,
            params,
        )

        # 2. 所有关系类型
        rel_rows = self.run_query(
            """
            MATCH (n)-[r]->(m)
            WHERE n.project = $project AND m.project = $project
            RETURN DISTINCT type(r) AS rel_type
            ORDER BY rel_type
            """,
            params,
        )

        # 3. 实际存在的三元组模式 (from_label)-[rel_type]->(to_label)
        triple_rows = self.run_query(
            """
            MATCH (n)-[r]->(m)
            WHERE n.project = $project AND m.project = $project
            RETURN DISTINCT head(labels(n)) AS from_label,
                            type(r) AS rel_type,
                            head(labels(m)) AS to_label
            ORDER BY from_label, rel_type, to_label
            """,
            params,
        )

        metadata = {
            "project": self.project,
            "labels": [
                {"name": r["label"], "properties": sorted(r["properties"])}
                for r in node_rows
            ],
            "relationships": [r["rel_type"] for r in rel_rows],
            "triples": [
                {"from": r["from_label"], "rel_type": r["rel_type"], "to": r["to_label"]}
                for r in triple_rows
            ],
        }

        target = output_path or settings.kg_metadata_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return metadata


def get_neo4j_client() -> Neo4jClient:
    """工厂函数：按需创建 Neo4jClient。"""
    return Neo4jClient()


if __name__ == "__main__":
    with get_neo4j_client() as client:
        # 1. 连通性握手测试
        client.verify_connectivity()
        print(f"[连通性测试] 成功连接 Neo4j ({settings.neo4j_uri})!")

        # 2. 统计当前项目已有数据量（只读，不改动数据库）
        stats = client.run_query(
            "MATCH (n {project: $project}) RETURN count(n) AS node_count",
            {"project": client.project},
        )
        print(f"[项目数据统计] project={client.project}, 当前节点数={stats[0]['node_count']}")

        # 3. EXPLAIN 语法预检测试
        ok1, err1 = client.validate_cypher("MATCH (n:Concept) RETURN n.name LIMIT 5")
        ok2, err2 = client.validate_cypher("MATCH (n:Concept) RETUN n.name")
        print(f"[语法预检测试] 合法语句={ok1}, 非法语句={ok2} (捕获错误: {err2.splitlines()[0]})")
