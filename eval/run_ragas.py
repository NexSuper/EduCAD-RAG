"""EduCAD-Agent RAGAS 自动化评测与消融对比主脚本。

评测方案：
- 数据集：eval/golden_dataset.json（30 题，覆盖概念定义 / 关联对比 / 求解方法 / 三维形体）
- 对照组（Baseline）：Naive Vector RAG（仅原问句向量搜 Milvus Top-3 单点实体定义 + 原问句直搜模型，无 Neo4j 1~2 跳关联、无 HyDE 与特征树重排）
- 实验组（Full）    ：完整版 EduCAD-Agent（LangGraph 双路并行：Neo4j Cypher + 1~2 跳关联子图 + HyDE 跨语言 + 几何特征树重排）
- 评测指标：RAGAS 4 项经典指标（Faithfulness / Answer Relevancy / Context Precision / Context Recall）
- 产物输出：
  1. eval/outputs/predictions_{baseline|full}.json（支持断点续跑）
  2. eval/outputs/ragas_scores.json
  3. eval/outputs/ragas_report.md（可直接复制到 README 与 PPT 的对比报表）
  4. eval/outputs/ragas_ablation_overview.png（300 DPI 16:9 学术白底总览对比图）

运行方式：
    uv sync --extra eval
    uv run python eval/run_ragas.py --mode both
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time
from typing import Any
import uuid

from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage, SystemMessage

from educad_agent.agent.graph import educad_graph
from educad_agent.agent.nodes.knowledge_path import _ANSWER_PROMPT
from educad_agent.core.embedding import get_embedding_client
from educad_agent.core.llm import get_llm
from educad_agent.core.milvus_client import get_milvus_client
from educad_agent.core.neo4j_client import get_neo4j_client

EVAL_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVAL_DIR / "golden_dataset.json"
OUT_DIR = EVAL_DIR / "outputs"


# ====================== 1. 适配硅基流动在线 Embedding 给 RAGAS ======================
class _EduCADRagasEmbeddings(Embeddings):
    """复用项目现有在线 EmbeddingClient，无需额外配置模型或本地 GPU。"""

    def __init__(self) -> None:
        self._client = get_embedding_client()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        arr = self._client.embed_texts(texts, normalize=True)
        return arr.tolist()

    def embed_query(self, text: str) -> list[float]:
        arr = self._client.embed_query(text, normalize=True)
        return arr.reshape(-1).tolist()


# ====================== 2. 将图谱与模型结构整理为紧凑语义块（4~6 块，避免 30+ 碎片导致超时与精确率噪声） ======================
def _format_full_contexts(state: dict[str, Any]) -> list[str]:
    """把 EduCAD-Agent 检索到的图谱记录与选中 CAD 模型按语义分组聚合为 4~6 个高密度上下文块。"""
    contexts: list[str] = []
    kg_records = state.get("kg_records") or []

    # 1. 聚合核心实体的教材原文定义与详情（放最前，匹配 generate_answer 真实所见）
    entity_defs: dict[str, str] = {}
    one_hop_lines: list[str] = []
    sibling_lines: list[str] = []
    direct_lines: list[str] = []

    for block in kg_records:
        section = block.get("section")
        rows = block.get("data") or []
        if section == "one_hop_relations":
            for r in rows:
                src = (r.get("src") or "").strip()
                src_def = (r.get("src_def") or "").strip()
                src_det = (r.get("src_detail") or "").strip()
                rel = (r.get("rel") or "").strip()
                dst = (r.get("dst") or "").strip()
                dst_def = (r.get("dst_def") or "").strip()
                if src and (src_def or src_det) and src not in entity_defs:
                    entity_defs[src] = f"【{src}】定义：{src_def}；补充：{src_det}".strip("；： ")
                if dst and dst_def and dst not in entity_defs:
                    entity_defs[dst] = f"【{dst}】定义：{dst_def}"
                if src and rel and dst:
                    one_hop_lines.append(f"{src} -[{rel}]-> {dst}")
        elif section == "sibling_comparisons":
            for r in rows:
                t = (r.get("target") or "").strip()
                p = (r.get("common_parent") or "").strip()
                s = (r.get("sibling_name") or "").strip()
                s_def = (r.get("sibling_def") or "").strip()
                if t and p and s:
                    item = f"{t} 与 {s} 同属【{p}】" + (f"（{s}：{s_def}）" if s_def else "")
                    sibling_lines.append(item)
        elif section == "cypher_direct":
            for r in rows[:10]:
                kv = "，".join(f"{k}:{v}" for k, v in r.items() if v)
                if kv:
                    direct_lines.append(kv[:260])

    # 按语义块装配（严格控制在 4~6 块，兼顾高召回、高精确率与 RAGAS 评测速度）
    if entity_defs:
        def_items = list(entity_defs.values())
        # 优先输出前 8 个最核心实体定义块（避免单块过长）
        contexts.append("教材核心实体原文定义与特性：\n" + "\n".join(def_items[:8]))
        if len(def_items) > 8:
            contexts.append("关联延伸实体原文定义：\n" + "\n".join(def_items[8:16]))

    if direct_lines:
        unique_direct = list(dict.fromkeys(direct_lines))[:6]
        contexts.append("知识图谱 Cypher 精准查询命中：\n" + "\n".join(unique_direct))

    if one_hop_lines:
        unique_rel = list(dict.fromkeys(one_hop_lines))[:20]
        contexts.append("知识图谱 1 跳语义关联网络：\n" + "；".join(unique_rel))

    if sibling_lines:
        unique_sib = list(dict.fromkeys(sibling_lines))[:10]
        contexts.append("知识图谱 2 跳横向兄弟概念对比：\n" + "\n".join(unique_sib))

    sel = state.get("selected_model")
    if isinstance(sel, dict) and sel.get("model_id"):
        desc = (sel.get("description") or "")[:900].replace("\n\n", "\n")
        contexts.append(f"配套三维 CAD 模型（model_id={sel['model_id']}）建模步骤：\n{desc}")

    return contexts or ["（未检索到相关知识图谱与模型上下文）"]


# ====================== 3. Baseline（Naive Vector RAG）与 Full 采集 ======================
def run_baseline_one(question: str) -> dict[str, Any]:
    """对照组（Naive Vector RAG）：仅原问句单点向量查 3 个实体定义 + 原问句直搜模型，无图谱关联扩展与 HyDE 重排。"""
    t0 = time.perf_counter()
    emb = get_embedding_client()
    q_vec = emb.embed_query(question)

    with get_milvus_client() as mc:
        ent_hits = mc.search_entities(q_vec, top_k=3, threshold=0.45)
        model_hits = mc.search_models(q_vec, top_k=1)

    ent_names = [e["name"] for e in ent_hits]
    contexts: list[str] = []
    if ent_names:
        with get_neo4j_client() as neo4j:
            rows = neo4j.run_query(
                """
                MATCH (n {project: $p})
                WHERE n.name IN $names
                RETURN n.name AS name, coalesce(n.definition, '') AS definition
                """,
                {"p": neo4j.project, "names": ent_names},
            )
        for r in rows:
            if r.get("definition"):
                contexts.append(f"知识点【{r['name']}】：{r['definition']}")
            else:
                contexts.append(f"知识点【{r['name']}】")

    model_block = "暂无匹配的三维 CAD 模型。"
    selected_model_id = None
    if model_hits:
        m = model_hits[0]
        selected_model_id = m["model_id"]
        desc = (m.get("description") or "")[:900].replace("\n\n", "\n")
        contexts.append(f"三维 CAD 模型（model_id={m['model_id']}）建模步骤：\n{desc}")
        model_block = f"model_id: {m['model_id']}\n建模步骤描述:\n{desc}"

    if not contexts:
        contexts = ["（未检索到相关上下文）"]

    user_prompt = (
        f"【学生问题】\n{question}\n\n"
        f"【检索到的单点知识条目】\n" + "\n".join(contexts) + "\n\n"
        f"【配套三维 CAD 教学模型描述】\n{model_block}"
    )
    resp = get_llm(temperature=0.3, streaming=False, tier="main").invoke([
        SystemMessage(content=_ANSWER_PROMPT),
        HumanMessage(content=user_prompt),
    ])
    latency_s = round(time.perf_counter() - t0, 2)
    return {
        "response": resp.content.strip(),
        "retrieved_contexts": contexts,
        "selected_model_id": selected_model_id,
        "latency_s": latency_s,
    }


def run_full_one(question: str) -> dict[str, Any]:
    """实验组（完整版 EduCAD-Agent）：跑真实并行 LangGraph 全流程。"""
    t0 = time.perf_counter()
    tid = f"ragas_eval_{uuid.uuid4().hex[:10]}"
    state = educad_graph.invoke(
        {"user_input": question, "model_top_k": 3},
        config={"configurable": {"thread_id": tid}},
    )
    latency_s = round(time.perf_counter() - t0, 2)
    sel = state.get("selected_model")
    return {
        "response": (state.get("final_answer") or "").strip(),
        "retrieved_contexts": _format_full_contexts(state),
        "selected_model_id": sel.get("model_id") if isinstance(sel, dict) else None,
        "latency_s": latency_s,
    }


def collect_predictions(dataset: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    """带断点续跑的样本采集：每跑完 1 题立即落盘，避免中断重跑。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = OUT_DIR / f"predictions_{mode}.json"
    existing: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for row in json.loads(cache_path.read_text(encoding="utf-8")):
            existing[row["id"]] = row

    runner = run_full_one if mode == "full" else run_baseline_one
    results: list[dict[str, Any]] = []

    print(f"\n================ 阶段 1：采集 [{mode.upper()}] 推理结果（共 {len(dataset)} 题） ================")
    for idx, item in enumerate(dataset, 1):
        qid = item["id"]
        if qid in existing:
            print(f"  [{idx:02d}/{len(dataset)}] {qid} 已缓存跳过")
            results.append(existing[qid])
            continue

        print(f"  [{idx:02d}/{len(dataset)}] 运行 {qid} ({item['category']})：{item['question']}")
        out = runner(item["question"])
        record = {
            "id": qid,
            "category": item["category"],
            "user_input": item["question"],
            "reference": item["reference"],
            **out,
        }
        existing[qid] = record
        results.append(record)
        cache_path.write_text(
            json.dumps(list(existing.values()), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"      -> 完成 ({out['latency_s']}s) | 上下文 {len(out['retrieved_contexts'])} 条 | model={out['selected_model_id']}")

    return results


# ====================== 4. 调用 RAGAS 计算 4 项经典指标 ======================
def evaluate_with_ragas(records: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    """复用 DeepSeek 与硅基流动 Embedding，调用 RAGAS 计算 4 项经典指标。"""
    from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    print(f"\n================ 阶段 2：RAGAS 评测 [{mode.upper()}]（4 项经典指标） ================")
    samples = [
        SingleTurnSample(
            user_input=r["user_input"],
            retrieved_contexts=r["retrieved_contexts"],
            response=r["response"],
            reference=r["reference"],
        )
        for r in records
    ]
    eval_ds = EvaluationDataset(samples=samples)

    # DeepSeek 等兼容接口仅支持 n=1，开启 bypass_n=True 且 ResponseRelevancy 设 strictness=1 彻底避免 400 报错
    judge_llm = LangchainLLMWrapper(
        get_llm(temperature=0.0, streaming=False, tier="main"),
        bypass_n=True,
    )
    judge_emb = LangchainEmbeddingsWrapper(_EduCADRagasEmbeddings())

    metrics = [
        Faithfulness(llm=judge_llm),
        ResponseRelevancy(llm=judge_llm, embeddings=judge_emb, strictness=1),
        LLMContextPrecisionWithReference(llm=judge_llm),
        LLMContextRecall(llm=judge_llm),
    ]

    result = evaluate(
        dataset=eval_ds,
        metrics=metrics,
        run_config=RunConfig(max_workers=6, timeout=180, max_retries=3),
        raise_exceptions=False,
    )
    df = result.to_pandas()

    # 兼容不同 RAGAS 小版本的列名映射
    col_map = {
        "faithfulness": ["faithfulness"],
        "answer_relevancy": ["answer_relevancy", "response_relevancy"],
        "context_precision": ["llm_context_precision_with_reference", "context_precision"],
        "context_recall": ["context_recall", "llm_context_recall"],
    }

    def _get_val(row: Any, metric_key: str) -> float | None:
        for cand in col_map[metric_key]:
            if cand in df.columns:
                val = row[cand]
                if val is not None and not (isinstance(val, float) and math.isnan(val)):
                    return round(float(val), 4)
        return None

    per_item: list[dict[str, Any]] = []
    by_cat_bucket: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    global_bucket: dict[str, list[float]] = defaultdict(list)

    for rec, (_, df_row) in zip(records, df.iterrows()):
        scores = {k: _get_val(df_row, k) for k in col_map}
        for k, v in scores.items():
            if v is not None:
                global_bucket[k].append(v)
                by_cat_bucket[rec["category"]][k].append(v)
        per_item.append({
            "id": rec["id"],
            "category": rec["category"],
            "question": rec["user_input"],
            "latency_s": rec.get("latency_s"),
            "selected_model_id": rec.get("selected_model_id"),
            **scores,
        })

    summary = {
        k: round(sum(vals) / len(vals), 4) if vals else 0.0
        for k, vals in ((k, global_bucket[k]) for k in col_map)
    }
    by_category = {
        cat: {
            k: round(sum(b[k]) / len(b[k]), 4) if b[k] else 0.0
            for k in col_map
        }
        for cat, b in by_cat_bucket.items()
    }
    avg_latency = round(
        sum(float(r.get("latency_s") or 0) for r in records) / max(len(records), 1), 2
    )
    return {
        "summary": summary,
        "by_category": by_category,
        "avg_latency_s": avg_latency,
        "items": per_item,
    }


# ====================== 5. 生成 Markdown 对比报表 ======================
def write_markdown_report(scores: dict[str, Any], out_path: Path) -> None:
    full = scores.get("full") or {}
    base = scores.get("baseline") or {}
    n = scores.get("num_questions", 0)
    metric_names = [
        ("faithfulness", "Faithfulness（忠实度 / 防幻觉）"),
        ("answer_relevancy", "Answer Relevancy（回答相关性）"),
        ("context_precision", "Context Precision（上下文精确率）"),
        ("context_recall", "Context Recall（上下文召回率）"),
    ]

    lines = [
        f"# EduCAD-Agent RAGAS 自动化评测与消融实验报告（N = {n} 题）",
        "",
        "## 1. 总体消融对比（可直接复制进 README / 面试 PPT）",
        "",
    ]

    if full and base:
        lines.append("| RAGAS 核心指标 | Baseline（Naive Vector RAG） | EduCAD-Agent（完整版） | 绝对提升（Δ） |")
        lines.append("| :--- | :---: | :---: | :---: |")
        for k, label in metric_names:
            vb = base["summary"].get(k, 0.0)
            vf = full["summary"].get(k, 0.0)
            diff = vf - vb
            sign = "+" if diff >= 0 else ""
            lines.append(f"| **{label}** | `{vb:.4f}` | **`{vf:.4f}`** | **{sign}{diff * 100:.2f}%** |")
        avg_b = sum(base["summary"].values()) / 4
        avg_f = sum(full["summary"].values()) / 4
        diff_avg = avg_f - avg_b
        sign = "+" if diff_avg >= 0 else ""
        lines.append(f"| **四项综合均分** | `{avg_b:.4f}` | **`{avg_f:.4f}`** | **{sign}{diff_avg * 100:.2f}%** |")
    elif full:
        lines.append("| RAGAS 核心指标 | EduCAD-Agent（完整版） |")
        lines.append("| :--- | :---: |")
        for k, label in metric_names:
            lines.append(f"| **{label}** | **`{full['summary'].get(k, 0.0):.4f}`** |")

    # 按题型拆分
    if full and full.get("by_category"):
        lines.extend(["", "## 2. 分题型细粒度表现（EduCAD-Agent 完整版）", ""])
        lines.append("| 题型分类 | Faithfulness | Answer Relevancy | Context Precision | Context Recall |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for cat, m in full["by_category"].items():
            lines.append(
                f"| {cat} | `{m['faithfulness']:.4f}` | `{m['answer_relevancy']:.4f}` | `{m['context_precision']:.4f}` | `{m['context_recall']:.4f}` |"
            )

    # Bottom-3 Bad Cases（便于面试讲分析与持续迭代）
    if full and full.get("items"):
        ranked = sorted(
            full["items"],
            key=lambda x: sum(x.get(k) or 0.0 for k, _ in metric_names) / 4,
        )[:3]
        lines.extend(["", "## 3. 完整版待优化案例（Bottom-3 Bad Cases）", ""])
        lines.append("| 题号 | 题型 | 问题 | Faithfulness | Relevancy | Precision | Recall |")
        lines.append("| :---: | :---: | :--- | :---: | :---: | :---: | :---: |")
        for r in ranked:
            lines.append(
                f"| {r['id']} | {r['category']} | {r['question']} | {r.get('faithfulness')} | {r.get('answer_relevancy')} | {r.get('context_precision')} | {r.get('context_recall')} |"
            )

    lines.extend([
        "",
        "## 4. 可视化图表",
        "",
        "![RAGAS 消融总览](ragas_ablation_overview.png)",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="EduCAD-Agent RAGAS 4 项经典指标评测与消融对比")
    parser.add_argument("--mode", choices=["both", "full", "baseline"], default="both", help="运行模式（默认 both 跑消融对比）")
    parser.add_argument("--limit", type=int, default=0, help="仅跑前 N 题用于快速冒烟（0 表示全量 30 题）")
    parser.add_argument("--skip-collect", action="store_true", help="跳过推理采集，直接用已缓存 predictions 跑 RAGAS 打分")
    args = parser.parse_args()

    dataset: list[dict[str, Any]] = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if args.limit > 0:
        dataset = dataset[: args.limit]

    modes = ["baseline", "full"] if args.mode == "both" else [args.mode]
    all_scores: dict[str, Any] = {"num_questions": len(dataset)}

    for m in modes:
        if args.skip_collect:
            cache_path = OUT_DIR / f"predictions_{m}.json"
            records = json.loads(cache_path.read_text(encoding="utf-8"))[: len(dataset)]
        else:
            records = collect_predictions(dataset, mode=m)
        all_scores[m] = evaluate_with_ragas(records, mode=m)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scores_path = OUT_DIR / "ragas_scores.json"
    scores_path.write_text(json.dumps(all_scores, ensure_ascii=False, indent=2), encoding="utf-8")

    report_path = OUT_DIR / "ragas_report.md"
    write_markdown_report(all_scores, report_path)

    from plot_results import plot_ragas_results

    p1 = plot_ragas_results(scores_path, OUT_DIR)
    print(f"\n评测全部完成！产物路径：\n  - 分数明细：{scores_path}\n  - Markdown 报表：{report_path}\n  - 总览对比图：{p1}")


if __name__ == "__main__":
    main()
