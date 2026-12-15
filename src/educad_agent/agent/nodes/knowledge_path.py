"""知识图谱关联检索 + HyDE 模型召回融合问答通路（Step 8）。

包含 6 个职责单一的精简节点：
1. align_entities_node    ：抽关键词 -> Milvus 对齐 Neo4j 规范实体；
2. generate_cypher_node   ：结合 cad_kg_metadata.json 生成只读 Cypher（支持报错自纠）；
3. check_cypher_node      ：只读安全护栏 + Neo4j EXPLAIN 语法预检；
4. query_kg_node          ：执行 Cypher + 1~2 跳确定性关联知识子图扩展（纵向/横向兄弟对比/属性方法）；
5. hyde_recall_model_node ：独立于图谱，仅依据 rewritten_query 做 HyDE 英文步骤转译 -> Milvus 召回模型；
6. generate_answer_node   ：融合图谱关联知识 + 选中模型建模步骤，生成专业中文教学讲解。
"""

from collections import Counter
import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.config import get_stream_writer

from educad_agent.agent.schemas import CypherPlan, ExtractedTerms, ModelRerankResult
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

_RERANK_PROMPT = """你是工程图学与三维 CAD 几何结构重排专家。
你会收到【学生原问题】以及向量库粗召回的多个 CAD 候选模型（每个候选包含从 *_lite.json 自动提取的通用几何结构指纹与建模步骤摘要）。

请严格依据“整体三维几何外形与学生问题所指概念/零件的真实吻合度”对所有候选重新排序：
1. 重点核对草图图元构成（例如：法兰盘/轴/圆筒类回转体应以 Circle/Revol/同轴圆柱为主；若基底含大量直线 Edge 与多边形 Wire 则是方板/支架类零件，应明显降权）；
2. 结合建模步骤摘要核对空间轴向与组合关系（例如：相贯圆柱应有不同轴向圆柱相交，法兰盘应有同轴圆盘凸台与圆周多孔）；
3. ranked_model_ids 必须使用候选列表中真实存在的 model_id，按从最匹配到最不匹配排序；
4. reason 用简洁中文一句话讲清重排依据。"""

_ANSWER_PROMPT = """你是 EduCAD-Agent，一名专业、严谨、简洁的工程图学与 CAD 教学助手。
请严格依据【知识图谱检索结果（含核心定义与关联知识网）】和【配套三维 CAD 教学模型描述】，用清晰、紧凑的中文直接回答【学生问题】。

要求：
1. 【紧扣问题、忠实教材】：直接针对【学生问题】作答，优先忠实使用【知识图谱检索结果】中的教材原文定义（definition）、补充特性（detail）与直接相关的关联/对比概念；严禁随意发散无关知识点，严禁编造检索结果之外的生活比喻或未召回的细枝末节；仅当图谱确实缺少某项核心定义时，才简短注明并补充标准定义。
2. 【精炼解读配套 3D 模型】：用 3~5 句话简要解读【配套三维 CAD 模型】（注明 model_id），仅陈述描述中真实出现的关键建模步骤（如 Prism、Fuse、Cut、Chamfer、Fillet 等）并点明与本概念的联系，严禁编造描述中不存在的特征或过度铺陈参数。
3. 【排版精炼】：分点清晰、直击重点，避免冗长啰嗦，方便学生快速抓住核心要点。"""


def _emit(step: str, msg: str) -> None:
    try:
        get_stream_writer()({"type": "step", "step": step, "msg": msg})
    except RuntimeError:
        pass


# ====================== 节点 3：实体关键词抽取 + Milvus 实体对齐 ======================
def align_entities_node(state: EduCADState) -> dict:
    query = state.get("rewritten_query") or state["user_input"]

    # 1. 从问句抽候选关键词（快模型）
    extracted: ExtractedTerms = get_structured_llm(ExtractedTerms, temperature=0.0, tier="fast").invoke([
        SystemMessage(content=_EXTRACT_TERMS_PROMPT),
        HumanMessage(content=query),
    ])
    terms = extracted.terms or [query]

    # 2. 双路实体对齐：先查 Neo4j 精准名称命中（score=1.0，防“积聚性”被向量误召成“堆积”），
    #    再批量向量化用 Milvus 语义兜底对齐（收紧阈值减少无关噪声实体）
    best_by_name: dict[str, dict[str, Any]] = {}
    with get_neo4j_client() as neo4j:
        exact_rows = neo4j.run_query(
            """
            MATCH (n {project: $p})
            WHERE n.name IN $terms
            RETURN n.name AS name, head(labels(n)) AS entity_type
            """,
            {"p": neo4j.project, "terms": terms},
        )
    for row in exact_rows:
        best_by_name[row["name"]] = {
            "name": row["name"],
            "entity_type": row["entity_type"],
            "score": 1.0,
        }

    emb = get_embedding_client()
    term_vecs = emb.embed_texts(terms)
    with get_milvus_client() as mc:
        for vec in term_vecs:
            hits = mc.search_entities(vec, top_k=3, threshold=0.62)
            for h in hits:
                name = h["name"]
                if name not in best_by_name or h["score"] > best_by_name[name]["score"]:
                    best_by_name[name] = h

    matched = sorted(best_by_name.values(), key=lambda x: x["score"], reverse=True)[:5]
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
                UNWIND range(0, size($names) - 1) AS rank
                MATCH (n {project: $p, name: $names[rank]})-[r]-(m {project: $p})
                RETURN n.name AS src, head(labels(n)) AS src_type,
                       coalesce(n.definition, '') AS src_def, coalesce(n.detail, '') AS src_detail,
                       type(r) AS rel, coalesce(r.description, '') AS rel_desc,
                       m.name AS dst, head(labels(m)) AS dst_type,
                       coalesce(m.definition, '') AS dst_def
                ORDER BY rank ASC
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


# ====================== 节点 7：独立 HyDE 风格转译 + Milvus CAD 模型粗召回 ======================
# 纯容器包装节点黑名单（用于压缩特征树骨架时透传，不写死任何业务算子白名单）
_WRAPPER_TYPES = {"Group", "Face", "Wire", "Vertex", "Translation"}


def _extract_structure_fingerprint(json_rel_path: str) -> str:
    """通用零硬编码提取 *_lite.json 几何结构指纹（兼容现有及未来任意建模算子）。"""
    path = settings.cases_scripts_dir / json_rel_path
    if not path.is_file():
        return "（未找到脚本文件，仅依据文字描述判断）"
    try:
        root = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return "（脚本解析失败，仅依据文字描述判断）"

    creators: Counter[str] = Counter()
    operators: Counter[str] = Counter()

    def _collect(node: Any) -> None:
        if not isinstance(node, dict):
            return
        ntype = str(node.get("type") or "").strip()
        group = str(node.get("group") or "").strip()
        if ntype and ntype not in _WRAPPER_TYPES:
            if group == "creator":
                creators[ntype] += 1
            else:
                operators[ntype] += 1
        for child in node.get("features") or []:
            _collect(child)

    def _compact_tree(node: Any, depth: int = 0) -> list[str]:
        if not isinstance(node, dict) or depth > 5:
            return []
        ntype = str(node.get("type") or "").strip()
        child_tokens: list[str] = []
        for child in node.get("features") or []:
            child_tokens.extend(_compact_tree(child, depth + (0 if ntype in _WRAPPER_TYPES else 1)))

        if not ntype or ntype in _WRAPPER_TYPES:
            return child_tokens
        if not child_tokens:
            return [ntype]
        # 折叠同类兄弟节点，防止多边/多孔导致骨架过长
        grouped = Counter(child_tokens)
        inner = ", ".join(f"{k}×{v}" if v > 1 else k for k, v in grouped.most_common(6))
        return [f"{ntype}({inner})"]

    _collect(root)
    skeleton = ", ".join(_compact_tree(root))[:280]

    # 仅在基础草图完全明确时附一句客观统计提示，不强行对新型算子乱贴标签
    creator_keys = set(creators.keys())
    shape_hint = ""
    if creator_keys == {"Circle"}:
        shape_hint = " | 轮廓提示：纯圆形图元（典型盘/轴/法兰/圆柱类）"
    elif creator_keys == {"Edge"}:
        shape_hint = " | 轮廓提示：纯直边多边形图元（典型方体/棱柱类）"
    elif "Edge" in creator_keys and ("Circle" in creator_keys or "Arc" in creator_keys):
        shape_hint = " | 轮廓提示：直边与圆/圆弧混合图元（典型支架/带孔板件/组合体）"

    c_str = ", ".join(f"{k}×{v}" for k, v in creators.most_common(8)) or "无"
    o_str = ", ".join(f"{k}×{v}" for k, v in operators.most_common(8)) or "无"
    return f"图元=[{c_str}] | 算子=[{o_str}]{shape_hint}\n  特征树骨架={skeleton or '无'}"


def hyde_recall_model_node(state: EduCADState) -> dict:
    """完全独立于知识图谱，仅依据 rewritten_query 转译为英文建模步骤并粗召回 CAD 模型。"""
    query = state.get("rewritten_query") or state["user_input"]

    # 1. HyDE：用快模型转译为与 annotations/*.txt 同风格的英文分步建模描述
    hyde_resp = get_llm(temperature=0.2, tier="fast").invoke([
        SystemMessage(content=_HYDE_PROMPT),
        HumanMessage(content=f"Student question: {query}"),
    ])
    hyde_query = hyde_resp.content.strip()
    _emit("hyde_translate", f"HyDE 英文建模步骤转译：\n```text\n{hyde_query}\n```")

    # 2. 扩大初筛池（至少召回 6 个候选），留给下一步 rerank_models_node 精排
    top_k = max(1, min(int(state.get("model_top_k") or 3), 5))
    recall_k = max(top_k * 2, 6)
    emb = get_embedding_client()
    with get_milvus_client() as mc:
        hits = mc.search_models(emb.embed_query(hyde_query), top_k=recall_k)

    if hits:
        preview = "、".join(f"{h['model_id']}({h['score']})" for h in hits[:4])
        _emit("hyde_recall_model", f"Milvus 粗召回 {len(hits)} 个候选模型：{preview} ...")
    else:
        _emit("hyde_recall_model", "未在 Milvus 中召回匹配的三维模型")

    return {
        "cad_hyde_query": hyde_query,
        "matched_models": hits,
        "selected_model": hits[0] if hits else None,
    }


# ====================== 节点 7.5：通用几何结构指纹 + LLM 重排 ======================
def rerank_models_node(state: EduCADState) -> dict:
    """结合 *_lite.json 通用几何结构指纹与建模步骤摘要，对粗召回候选进行精排。"""
    query = state.get("rewritten_query") or state["user_input"]
    candidates = list(state.get("matched_models") or [])
    top_k = max(1, min(int(state.get("model_top_k") or 3), 5))

    if not candidates:
        return {"matched_models": [], "selected_model": None}

    if len(candidates) == 1:
        only = dict(candidates[0])
        only["json_exists"] = (settings.cases_scripts_dir / only["json_rel_path"]).exists()
        _emit("rerank_models", f"仅 1 个候选模型，直接选中 {only['model_id']}")
        return {"matched_models": [only], "selected_model": only}

    old_top1 = candidates[0]["model_id"]
    blocks: list[str] = []
    for idx, item in enumerate(candidates, 1):
        fp = _extract_structure_fingerprint(item["json_rel_path"])
        summary = (item.get("description") or "")[:360].replace("\n\n", "\n")
        blocks.append(
            f"[候选 {idx}] model_id={item['model_id']} | 向量初筛分={item.get('score', '-')}\n"
            f"  {fp}\n"
            f"  建模摘要：{summary}"
        )

    user_msg = f"【学生原问题】\n{query}\n\n【粗召回候选列表】\n\n" + "\n\n".join(blocks)
    rerank_res: ModelRerankResult = get_structured_llm(ModelRerankResult, temperature=0.0, tier="fast").invoke([
        SystemMessage(content=_RERANK_PROMPT),
        HumanMessage(content=user_msg),
    ])

    # 按重排顺序重组候选，防遗漏补齐剩余项，再截断至 top_k
    by_id = {c["model_id"]: dict(c) for c in candidates}
    ordered: list[dict[str, Any]] = []
    seen: set[str] = set()
    for mid in rerank_res.ranked_model_ids:
        if mid in by_id and mid not in seen:
            ordered.append(by_id[mid])
            seen.add(mid)
    for c in candidates:
        if c["model_id"] not in seen:
            ordered.append(dict(c))

    final_models = ordered[:top_k]
    top1 = final_models[0]
    top1["json_exists"] = (settings.cases_scripts_dir / top1["json_rel_path"]).exists()

    change_note = f"{old_top1} -> {top1['model_id']}" if old_top1 != top1["model_id"] else f"保持 {top1['model_id']}"
    _emit("rerank_models", f"结构特征重排完成（Top-1: {change_note}）：{rerank_res.reason}")
    return {"matched_models": final_models, "selected_model": top1}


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
