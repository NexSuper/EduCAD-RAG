"""知识图谱关联检索 + HyDE 模型召回融合问答通路（Step 8）。

包含 6 个职责单一的精简节点：
1. align_entities_node    ：抽关键词 -> Milvus 对齐 Neo4j 规范实体；
2. generate_cypher_node   ：结合 cad_kg_metadata.json 生成只读 Cypher（支持报错自纠）；
3. check_cypher_node      ：只读安全护栏 + Neo4j EXPLAIN 语法预检；
4. query_kg_node          ：执行 Cypher + 1~2 跳确定性关联知识子图扩展（纵向/横向兄弟对比/属性方法）；
5. hyde_recall_model_node ：独立于图谱，仅依据 rewritten_query 做 HyDE 英文步骤转译 -> Milvus 召回模型；
6. generate_answer_node   ：融合图谱关联知识 + 选中模型建模步骤，生成专业中文教学讲解。
"""

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.config import get_stream_writer

from educad_agent.agent.schemas import CypherPlan, ExtractedTerms
from educad_agent.agent.state import EduCADState
from educad_agent.core.embedding import get_embedding_client
from educad_agent.core.llm import get_llm, get_structured_llm
from educad_agent.core.milvus_client import get_milvus_client
from educad_agent.core.neo4j_client import get_neo4j_client
from educad_agent.core.settings import settings

MAX_CYPHER_RETRIES = 2
_WRITE_OP_RE = re.compile(r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP)\b", re.IGNORECASE)

# ====================== Prompt 集中管理 ======================
_EXTRACT_TERMS_PROMPT = """你是工程图学关键词提取助手。
请从用户问题中提取 1~5 个最核心的工程图学术语、几何体、投影性质或作图方法关键词（中文）。
只提取核心名词/短语，不要带“是什么”“怎么画”“区别”等疑问词。"""

_CYPHER_PROMPT = """你是 Neo4j Cypher 查询生成专家。请严格依据【图谱元数据】和【已对齐的标准实体名】，为用户问题生成 1~2 条只读 Cypher 查询语句。

要求：
1. 只允许使用 MATCH / OPTIONAL MATCH / WHERE / RETURN / LIMIT，严禁任何写操作；
2. 所有节点匹配必须带项目隔离条件：`n.project = 'EduCAD'`；
3. 优先使用【已对齐的标准实体名】精准匹配 `n.name`，并返回节点的 `name`、`definition`、`detail` 以及关联关系；
4. 每条查询必须加 `LIMIT 20`。"""

_HYDE_PROMPT = """You are a CAD modeling query translator for vector retrieval.
Given a student's engineering graphics / CAD question, write a concise 3~5 step English parametric CAD modeling description of ONE representative 3D model that best illustrates the concept or fulfills the request.

Style Reference (MUST follow this exact format):
Step 1 - Prism
Create a solid by extruding a circular profile with radius 0.01 centered at coordinates 0.0, 0.0, 0.0 along the Z-axis direction defined by vector 0.0, 0.0, 1.0. The extrusion height is set to 0.03.

Step 2 - Prism
Create a second solid by extruding a circular profile along the X-axis direction 1.0, 0.0, 0.0 intersecting the first solid.

Step 3 - Fuse
Perform a Boolean union operation to fuse the two solids into a single combined body, or Cut a through hole.

Rules:
1. Output ONLY the English step-by-step description (Step 1 - ... Step 2 - ...), no Chinese, no extra explanation.
2. Use standard operation names: Prism, Revolve, Translation, Rotation, Chamfer, Fillet, Fuse, Cut.
3. Focus on geometry shapes (circular/rectangular profile), axis orientations (Z/X/Y-axis), and Boolean operations."""

_ANSWER_PROMPT = """你是 EduCAD-Agent，一名专业、耐心的工程图学与 CAD 教学助手。
请结合【知识图谱检索结果（含核心定义与关联知识网）】和【配套三维 CAD 教学模型描述】，用清晰、有条理的中文回答学生问题。

要求：
1. 【教材知识点与关联拓展】：优先严格依据【知识图谱检索结果】中的教材原文定义（definition）和特性（detail）作答，并自然串联图谱中召回的上位分类、横向对比概念（如正投影法 vs 斜投影法）或关联性质；若图谱暂未收录某部分（如教材未全量导入），请简短说明并按标准工程图学知识补充。
2. 【三维 CAD 模型结构解读】：简要解读【配套三维 CAD 模型】（注明 model_id），说明它通过哪些关键建模步骤（如 Prism 拉伸、Fuse 布尔并、Cut 布尔差、Chamfer 倒角、Fillet 圆角等）构建三维几何特征，帮助学生建立“概念 <-> 三维实体”的联系。
3. 严禁编造模型描述中不存在的特征；排版清晰分点，适合本科生课后学习。"""


def _emit(step: str, msg: str) -> None:
    try:
        get_stream_writer()({"type": "step", "step": step, "msg": msg})
    except RuntimeError:
        pass


# ====================== 节点 3：实体关键词抽取 + Milvus 实体对齐 ======================
def align_entities_node(state: EduCADState) -> dict:
    query = state.get("rewritten_query") or state["user_input"]

    # 1. 从问句抽候选关键词
    extracted: ExtractedTerms = get_structured_llm(ExtractedTerms, temperature=0.0).invoke([
        SystemMessage(content=_EXTRACT_TERMS_PROMPT),
        HumanMessage(content=query),
    ])
    terms = extracted.terms or [query]

    # 2. 用 Milvus 对齐到 Neo4j 规范实体名（按 name 去重保留最高分）
    emb = get_embedding_client()
    best_by_name: dict[str, dict[str, Any]] = {}
    with get_milvus_client() as mc:
        for term in terms:
            hits = mc.search_entities(emb.embed_query(term), top_k=5, threshold=0.55)
            for h in hits:
                name = h["name"]
                if name not in best_by_name or h["score"] > best_by_name[name]["score"]:
                    best_by_name[name] = h

    matched = sorted(best_by_name.values(), key=lambda x: x["score"], reverse=True)[:8]
    names_preview = "、".join(m["name"] for m in matched) or "（无高置信命中）"
    _emit("align_entities", f"提取关键词 {terms} -> 对齐到图谱实体：{names_preview}")
    return {"extracted_terms": terms, "matched_entities": matched}


# ====================== 节点 4：结合元数据生成只读 Cypher ======================
def generate_cypher_node(state: EduCADState) -> dict:
    query = state.get("rewritten_query") or state["user_input"]
    matched = state.get("matched_entities") or []
    last_error = state.get("cypher_error", "")

    metadata_text = (
        settings.kg_metadata_path.read_text(encoding="utf-8")
        if settings.kg_metadata_path.exists()
        else "{}"
    )

    user_msg = (
        f"【用户问题】\n{query}\n\n"
        f"【已对齐的标准实体】\n{json.dumps(matched, ensure_ascii=False)}\n\n"
        f"【图谱元数据 cad_kg_metadata.json】\n{metadata_text}"
    )
    if last_error:
        user_msg += f"\n\n【上次 Cypher 校验报错，请修正】\n{last_error}"

    plan: CypherPlan = get_structured_llm(CypherPlan, temperature=0.0).invoke([
        SystemMessage(content=_CYPHER_PROMPT),
        HumanMessage(content=user_msg),
    ])
    _emit("generate_cypher", f"已生成 {len(plan.queries)} 条只读 Cypher 查询")
    return {"cypher_queries": plan.queries}


# ====================== 节点 5：只读安全护栏 + Neo4j EXPLAIN 预检 ======================
def check_cypher_node(state: EduCADState) -> dict:
    queries = state.get("cypher_queries") or []
    retry = state.get("cypher_retry_count", 0)

    if not queries:
        return {"cypher_error": "未生成任何 Cypher 语句", "cypher_retry_count": retry + 1}

    errors: list[str] = []
    with get_neo4j_client() as neo4j:
        for q in queries:
            if _WRITE_OP_RE.search(q):
                errors.append(f"禁止写操作语句：{q}")
                continue
            ok, err = neo4j.validate_cypher(q)
            if not ok:
                errors.append(f"语法错误 ({q}) -> {err.splitlines()[0]}")

    if errors:
        err_msg = "; ".join(errors)
        _emit("check_cypher", f"Cypher 预检未通过（第 {retry + 1} 次）：{err_msg}")
        return {"cypher_error": err_msg, "cypher_retry_count": retry + 1}

    _emit("check_cypher", "Cypher 只读检查与 Neo4j EXPLAIN 语法校验通过")
    return {"cypher_error": ""}


# ====================== 节点 6：执行 Cypher + 1~2 跳关联知识子图扩展 ======================
def query_kg_node(state: EduCADState) -> dict:
    queries = state.get("cypher_queries") or []
    cypher_error = state.get("cypher_error", "")
    matched = state.get("matched_entities") or []
    entity_names = [m["name"] for m in matched]

    direct_results: list[dict[str, Any]] = []
    one_hop_rows: list[dict[str, Any]] = []
    sibling_rows: list[dict[str, Any]] = []

    with get_neo4j_client() as neo4j:
        project = neo4j.project

        # 1. 若 Cypher 预检通过，执行精准查询
        if not cypher_error:
            for q in queries:
                try:
                    rows = neo4j.run_query(q)
                    if rows:
                        direct_results.extend(rows[:15])
                except Exception:
                    pass

        # 2. 确定性关联知识扩展（保证每次都拉出 1 跳关系网 + 2 跳横向兄弟对比，绝不退化成单点字典）
        if entity_names:
            one_hop_rows = neo4j.run_query(
                """
                MATCH (n {project: $p})-[r]-(m {project: $p})
                WHERE n.name IN $names
                RETURN n.name AS src, head(labels(n)) AS src_type,
                       coalesce(n.definition, '') AS src_def, coalesce(n.detail, '') AS src_detail,
                       type(r) AS rel, coalesce(r.description, '') AS rel_desc,
                       m.name AS dst, head(labels(m)) AS dst_type,
                       coalesce(m.definition, '') AS dst_def
                LIMIT 25
                """,
                {"p": project, "names": entity_names},
            )
            sibling_rows = neo4j.run_query(
                """
                MATCH (n {project: $p})-[:BELONGS_TO]->(parent {project: $p})<-[:BELONGS_TO]-(sib {project: $p})
                WHERE n.name IN $names AND sib.name <> n.name
                RETURN n.name AS target, parent.name AS common_parent,
                       sib.name AS sibling_name, head(labels(sib)) AS sibling_type,
                       coalesce(sib.definition, '') AS sibling_def
                LIMIT 15
                """,
                {"p": project, "names": entity_names},
            )

    # 3. 整理成供前端 PyVis 直接画图的局部子图结构 {"nodes": [...], "edges": [...]}
    nodes_map: dict[str, dict[str, str]] = {}
    edges: list[dict[str, str]] = []
    seen_edges: set[tuple[str, str, str]] = set()

    for row in one_hop_rows:
        nodes_map.setdefault(row["src"], {"name": row["src"], "type": row["src_type"], "definition": row["src_def"]})
        nodes_map.setdefault(row["dst"], {"name": row["dst"], "type": row["dst_type"], "definition": row["dst_def"]})
        ekey = (row["src"], row["rel"], row["dst"])
        if ekey not in seen_edges:
            seen_edges.add(ekey)
            edges.append({"source": row["src"], "target": row["dst"], "relation": row["rel"], "desc": row["rel_desc"]})

    for row in sibling_rows:
        nodes_map.setdefault(row["common_parent"], {"name": row["common_parent"], "type": "KnowledgeTopic", "definition": ""})
        nodes_map.setdefault(row["sibling_name"], {"name": row["sibling_name"], "type": row["sibling_type"], "definition": row["sibling_def"]})
        ekey = (row["sibling_name"], "BELONGS_TO", row["common_parent"])
        if ekey not in seen_edges:
            seen_edges.add(ekey)
            edges.append({"source": row["sibling_name"], "target": row["common_parent"], "relation": "BELONGS_TO", "desc": "同属上位分类"})

    kg_records = [
        {"section": "cypher_direct", "data": direct_results},
        {"section": "one_hop_relations", "data": one_hop_rows},
        {"section": "sibling_comparisons", "data": sibling_rows},
    ]
    kg_subgraph = {"nodes": list(nodes_map.values()), "edges": edges}

    _emit(
        "query_kg",
        f"图谱检索完成：精准命中 {len(direct_results)} 条，关联子图 {len(nodes_map)} 个节点 / {len(edges)} 条边（含 {len(sibling_rows)} 条横向对比）",
    )
    return {"kg_records": kg_records, "kg_subgraph": kg_subgraph}


# ====================== 节点 7：独立 HyDE 风格转译 + Milvus CAD 模型召回 ======================
def hyde_recall_model_node(state: EduCADState) -> dict:
    """完全独立于知识图谱，仅依据 rewritten_query 转译为英文建模步骤并召回 CAD 模型。"""
    query = state.get("rewritten_query") or state["user_input"]

    # 1. HyDE：转译为与 annotations/*.txt 同风格的英文分步建模描述
    hyde_resp = get_llm(temperature=0.2).invoke([
        SystemMessage(content=_HYDE_PROMPT),
        HumanMessage(content=f"Student question: {query}"),
    ])
    hyde_query = hyde_resp.content.strip()
    _emit("hyde_translate", f"HyDE 英文建模步骤转译：\n```text\n{hyde_query}\n```")
    
    # 2. 编码并检索 Milvus `educad_cad_models`（按前端指定 top_k 召回，范围 1~5）
    top_k = max(1, min(int(state.get("model_top_k") or 3), 5))
    emb = get_embedding_client()
    with get_milvus_client() as mc:
        hits = mc.search_models(emb.embed_query(hyde_query), top_k=top_k)

    # 3. 锁定 Top-1 作为本次展示模型，并核实 *_lite.json 存在
    selected = None
    if hits:
        top1 = dict(hits[0])
        json_full = settings.cases_scripts_dir / top1["json_rel_path"]
        top1["json_exists"] = json_full.exists()
        selected = top1
        _emit(
            "hyde_recall_model",
            f"HyDE 转译完成，召回最匹配模型：model_id={top1['model_id']}（相似度={top1['score']}）",
        )
    else:
        _emit("hyde_recall_model", "未在 Milvus 中召回匹配的三维模型")

    return {
        "cad_hyde_query": hyde_query,
        "matched_models": hits,
        "selected_model": selected,
    }


# ====================== 节点 8：融合知识图谱 + CAD 模型结构生成教学讲解 ======================
def generate_answer_node(state: EduCADState) -> dict:
    user_input = state["user_input"]
    query = state.get("rewritten_query") or user_input
    kg_records = state.get("kg_records") or []
    selected_model = state.get("selected_model")
    history = list(state.get("history_messages") or [])

    model_block = "暂无匹配的三维 CAD 模型。"
    if selected_model:
        model_block = (
            f"model_id: {selected_model['model_id']}\n"
            f"json_rel_path: {selected_model['json_rel_path']}\n"
            f"建模步骤描述:\n{selected_model['description'][:2500]}"
        )

    user_prompt = (
        f"【学生问题】\n{query}\n\n"
        f"【知识图谱检索结果（含核心定义、一跳关联与横向兄弟对比）】\n"
        f"{json.dumps(kg_records, ensure_ascii=False, indent=2)[:4500]}\n\n"
        f"【配套三维 CAD 教学模型描述】\n{model_block}"
    )

    _emit("generate_answer", "正在融合教材知识点与三维模型结构生成教学讲解...")
    llm = get_llm(temperature=0.3, streaming=True)
    resp = llm.invoke([
        SystemMessage(content=_ANSWER_PROMPT),
        HumanMessage(content=user_prompt),
    ])
    answer = resp.content.strip()

    # 记录本轮完整对话历史
    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": answer})
    history = history[-(settings.history_turns * 2) :]

    return {"final_answer": answer, "history_messages": history}
