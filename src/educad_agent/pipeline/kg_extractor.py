"""工程图学教材小节切块与知识图谱三元组抽取模块（Step 4）。

职责：
- 使用 pymupdf 读取 3 份文字教材 PDF（第 2、3、4 章），清洗页码/图号/复习题后按小节标题切块（不做父子切块）；
- 按“类-物-理-法-图” 5 类节点 + 6 类有向关系，调用 llm.with_structured_output 抽取三元组；
- 支持断点续跑与 --limit 小样本试抽，结果保存至 data/kg/kg_triples.json。
"""

import argparse
import json
import re
from pathlib import Path
from typing import Literal

import pymupdf
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from tqdm import tqdm

from educad_agent.core.llm import get_structured_llm
from educad_agent.core.settings import settings

# 只处理 3 份文字教材（2 份纯图纸习题集不走纯文本抽取）
TEXTBOOK_PDFS = [
    "第2章正投影基础.pdf",
    "第3章基本立体及其表面交线的投影.pdf",
    "第4章组合体的视图.pdf",
]

# ====================== 1. 图谱 Schema（5 类节点 + 6 类关系） ======================
EntityType = Literal[ #Literal只允许取列举出来的那几个具体值，别的字符串都不合法
    "KnowledgeTopic",   # 类：知识主题与上位分类
    "GeometricEntity",  # 物：空间几何对象、基本立体与表面交线
    "ProjectionRule",   # 理：投影性质、投影规律与制图原则
    "Method",           # 法：作图、求解与读图分析方法
    "DrawingElement",   # 图：二维视图、图线、线框与尺寸标注要素
]

RelationType = Literal[
    "BELONGS_TO",       # 归属分类：(实体) -> (知识主题/上位类)
    "HAS_PROPERTY",     # 具有性质/规律：(几何对象/图样要素) -> (投影规律/原则)
    "PRODUCES",         # 截切/相交/组合产生：(几何对象) -> (交线/几何结果)
    "SOLVED_BY",        # 采用某方法求解/读图：(几何对象/主题) -> (方法)
    "USES_RULE",        # 方法或图样依据某规律：(方法/图样) -> (规律/要素)
    "EXPRESSED_BY",     # 三维对象在二维图样中的表达与标注：(几何对象) -> (图样要素)
]


class ExtractedEntity(BaseModel):
    name: str = Field(description="规范的工程图学中文术语名，不含序号或例题字母")
    type: EntityType = Field(description="实体类型，严格从 5 类中选一")
    definition: str = Field(default="", description="依据原文提炼的一句话定义，未提及则留空") #带默认值的是可选的
    detail: str = Field(default="", description="投影特性、判定条件或注意事项摘要，未提及则留空")


class ExtractedRelation(BaseModel):
    subject: str = Field(description="头实体名称，必须与 entities 中的 name 完全一致")
    subject_type: EntityType
    relation: RelationType = Field(description="关系类型，严格从 6 类中选一")
    object: str = Field(description="尾实体名称，必须与 entities 中的 name 完全一致")
    object_type: EntityType
    description: str = Field(default="", description="一句话关系说明（如截切条件、对应关系要点等）")


class KGChunkResult(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list)
    relations: list[ExtractedRelation] = Field(default_factory=list)


# ====================== 2. 大模型抽取系统提示词 ======================
SYSTEM_PROMPT = """你是工程图学知识图谱构建专家。请严格依据给定的《工程图学》教材小节文本，抽取规范的实体与有向关系。

【一、五类实体（“类-物-理-法-图”，严格 5 选 1）】
1. KnowledgeTopic（类）：知识章节或上位分类，如 平行投影、特殊位置直线、特殊位置平面、曲面立体、表面交线、组合体尺寸标注。
2. GeometricEntity（物）：空间几何元素、基本立体、组合体或交线，如 正垂面、铅垂线、重影点、棱柱、圆柱、圆锥、圆球、截交线、相贯线、叠加式组合体。
3. ProjectionRule（理）：投影性质、投影规律或制图原则，如 积聚性、全等性、相仿性、从属性不变、三等规律、相切处不画交线、主视图选择原则。
4. Method（法）：作图、求解或读图分析方法，如 积聚性法、辅助平面法、比例作图法、形体分析法、线面分析法。
5. DrawingElement（图）：二维视图、图线、线框或尺寸标注要素，如 主视图、俯视图、左视图、粗实线、虚线、封闭线框、尺寸基准、定形尺寸、定位尺寸、总体尺寸。

【二、六类有向关系（严格 6 选 1，注意箭头方向）】
1. BELONGS_TO：具体对象/子主题 归属于 上位分类（例：正垂面 -> 特殊位置平面；圆柱 -> 曲面立体）
2. HAS_PROPERTY：几何对象或图样 具有 某种投影性质/规律（例：正垂面 -> 积聚性；三视图 -> 三等规律）
3. PRODUCES：几何立体经截切/相交/组合 产生 某几何结果（例：圆柱 -> 椭圆截交线，description 写清“斜平面截切”）
4. SOLVED_BY：几何对象或问题 采用 某种方法求解或读图（例：相贯线 -> 辅助平面法；组合体读图 -> 线面分析法）
5. USES_RULE：方法或图样 依据 某种投影规律或要素（例：积聚性法 -> 积聚性）
6. EXPRESSED_BY：三维对象在二维图样中 由某图样/标注要素表达（例：不可见轮廓 -> 虚线；组合体 -> 定形尺寸）

【三、严格过滤红线】
1. 严禁抽取例题中的具体字母/符号（如 点A、点K、直线EF、△ABC、平面P）、具体例题尺寸数值（如 20mm、1:2）以及图号/表号（如 图2-13、表2-1、例1）。
2. 每条关系的 subject 和 object 必须完全对应 entities 中已列出的 name，禁止出现悬空实体。
3. 严禁编造原文未体现的知识；实体名保持简洁规范，去掉序号（写“积聚性”而非“（1）积聚性”）。
4. 若当前片段仅为纯例题作图步骤且无新通用知识点，返回空列表即可。
"""


# ====================== 3. PDF 清洗与按小节语义切块 ======================
_SECTION_RE = re.compile(r"^(§\s*\d+\.\d+.*|[一二三四五六七八九十]+、.*|本\s*章\s*小\s*结)$")
_FIG_LINE_RE = re.compile(r"^(图\s*\d+[-－]\d+.*|表\s*\d+[-－]\d+.*|[（(][a-e][)）](\s*[（(][a-e][)）])*)$")


def clean_pdf_text(pdf_path: Path) -> str:
    """提取单份 PDF 文本，去除孤立页码、图号占位行及末尾复习参考题。"""
    doc = pymupdf.open(pdf_path)
    lines: list[str] = []
    for page in doc:
        for raw_line in page.get_text("text").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            # 遇到“复习参考题”即停止（末尾纯习题不入图谱）
            if re.match(r"^复\s*习\s*参\s*考\s*题", line):
                return "\n".join(lines)
            # 过滤纯页码和孤立图题/子图编号
            if line.isdigit() or _FIG_LINE_RE.match(line):
                continue
            lines.append(line)
    return "\n".join(lines)


def split_into_section_chunks(pdf_path: Path, max_chars: int = 1800, overlap: int = 150) -> list[dict]:
    """按小节标题切块；对超长小节按行软切分。"""
    chapter_name = pdf_path.stem
    text = clean_pdf_text(pdf_path)

    raw_sections: list[tuple[str, list[str]]] = []
    current_major = ""
    current_title = chapter_name
    buffer: list[str] = []

    for line in text.splitlines():
        if len(line) <= 36 and _SECTION_RE.match(line):
            if buffer:
                raw_sections.append((current_title, buffer))
                buffer = []
            if line.startswith("§"):
                current_major = line
                current_title = f"{chapter_name} > {line}"
            else:
                prefix = f"{chapter_name} > {current_major}" if current_major else chapter_name
                current_title = f"{prefix} > {line}"
            buffer.append(line)
        else:
            buffer.append(line)
    if buffer:
        raw_sections.append((current_title, buffer))

    # 合并过短片段（如仅含标题的引导行），并对超长小节做软切
    chunks: list[dict] = []
    idx = 0
    for title, sec_lines in raw_sections:
        content = "\n".join(sec_lines).strip()
        if len(content) < 80:
            if chunks:
                chunks[-1]["text"] += "\n" + content
            continue

        start = 0
        while start < len(content):
            end = start + max_chars
            piece = content[start:end].strip()
            idx += 1
            chunks.append({
                "chunk_id": f"{chapter_name}_{idx:03d}",
                "chapter_path": title,
                "text": piece,
            })
            if end >= len(content):
                break
            start = end - overlap
    return chunks


# ====================== 4. 合并去重与断点续跑主流程 ======================
def merge_all_chunks(chunk_records: list[dict]) -> tuple[list[dict], list[dict]]:
    """将各小节抽取结果按实体名与三元组主键去重合并，供 Step 5 直接导入 Neo4j。"""
    entity_map: dict[tuple[str, str], dict] = {}
    relation_map: dict[tuple[str, str, str, str, str], dict] = {}

    for rec in chunk_records:
        chapter = rec["chapter_path"]
        for ent in rec["entities"]:
            key = (ent["name"], ent["type"])
            if key not in entity_map:
                entity_map[key] = {**ent, "source_chapters": [chapter]}
            else:
                existing = entity_map[key]
                # 保留更完整的定义与细节描述
                if len(ent.get("definition", "")) > len(existing.get("definition", "")):
                    existing["definition"] = ent["definition"]
                if len(ent.get("detail", "")) > len(existing.get("detail", "")):
                    existing["detail"] = ent["detail"]
                if chapter not in existing["source_chapters"]:
                    existing["source_chapters"].append(chapter)

        for rel in rec["relations"]:
            rkey = (rel["subject"], rel["subject_type"], rel["relation"], rel["object"], rel["object_type"])
            if rkey not in relation_map or len(rel.get("description", "")) > len(relation_map[rkey].get("description", "")):
                relation_map[rkey] = rel

    return list(entity_map.values()), list(relation_map.values())


def run_extraction(limit: int | None = None, reset: bool = False) -> Path:
    """执行教材三元组抽取，支持断点续跑与 --limit 小样本试抽。"""
    out_path = settings.kg_triples_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. 准备全部小节切块
    all_chunks: list[dict] = []
    for pdf_name in TEXTBOOK_PDFS:
        pdf_path = settings.resolved_textbook_dir / pdf_name
        if not pdf_path.exists():
            raise FileNotFoundError(f"未找到教材文件：{pdf_path}")
        all_chunks.extend(split_into_section_chunks(pdf_path))

    if limit is not None:
        all_chunks = all_chunks[:limit]

    # 2. 加载历史断点
    chunk_records: list[dict] = []
    if out_path.exists() and not reset:
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        chunk_records = saved.get("chunks", [])
    done_ids = {rec["chunk_id"] for rec in chunk_records}

    # 3. 逐块调用大模型结构化抽取
    structured_llm = get_structured_llm(KGChunkResult, temperature=0.0)
    print(f"待处理小节数：{len(all_chunks)}（已完成断点：{len(done_ids)}）")

    for chunk in tqdm(all_chunks, desc="抽取工程图学三元组"):
        if chunk["chunk_id"] in done_ids:
            continue

        user_prompt = f"章节来源：{chunk['chapter_path']}\n\n教材文本：\n{chunk['text']}"
        result: KGChunkResult = structured_llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ])

        # 防御性校验：仅保留头尾实体均存在的有效关系
        valid_names = {e.name for e in result.entities}
        clean_rels = [
            r.model_dump()
            for r in result.relations
            if r.subject in valid_names and r.object in valid_names and r.subject != r.object
        ]

        chunk_records.append({
            "chunk_id": chunk["chunk_id"],
            "chapter_path": chunk["chapter_path"],
            "char_count": len(chunk["text"]),
            "entities": [e.model_dump() for e in result.entities],
            "relations": clean_rels,
        })
        done_ids.add(chunk["chunk_id"])

        # 每抽完一块立即落盘（支持随时中断续跑）
        merged_entities, merged_relations = merge_all_chunks(chunk_records)
        payload = {
            "summary": {
                "processed_chunks": len(chunk_records),
                "unique_entities": len(merged_entities),
                "unique_relations": len(merged_relations),
            },
            "entities": merged_entities,
            "relations": merged_relations,
            "chunks": chunk_records,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从工程图学教材 PDF 抽取知识图谱三元组")
    parser.add_argument("--limit", type=int, default=None, help="只试抽前 N 个小节（留空则抽全量）")
    parser.add_argument("--reset", action="store_true", help="清空历史结果并从头抽取")
    args = parser.parse_args()

    saved_path = run_extraction(limit=args.limit, reset=args.reset)
    data = json.loads(saved_path.read_text(encoding="utf-8"))
    print("\n=== 抽取汇总 ===")
    print(json.dumps(data["summary"], ensure_ascii=False, indent=2))
    print(f"结果已保存至：{saved_path}")
