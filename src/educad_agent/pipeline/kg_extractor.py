"""工程图学教材小节切块与知识图谱三元组抽取模块（Step 4）。

职责：
- 使用 pymupdf 读取 3 份文字教材 PDF（第 2、3、4 章），跳过章首学习目标导语并清洗页码/图号/复习题，按正文小节切块（不做父子切块）；
- 按“类-物-理-法-图” 5 类节点 + 6 类有向关系，调用 llm.with_structured_output 严格忠实原文抽取三元组；
- 支持按实体名全局唯一去重（消除类型漂移）与断点续跑，结果保存至 data/kg/kg_triples.json。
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
EntityType = Literal[
    "KnowledgeTopic",   # 类：知识主题与上位分类
    "GeometricEntity",  # 物：空间几何对象、基本立体与表面交线
    "ProjectionRule",   # 理：投影性质、投影规律与制图原则
    "Method",           # 法：投影、作图、求解与读图分析方法
    "DrawingElement",   # 图：二维视图、图线、线框与尺寸标注要素
]

RelationType = Literal[
    "BELONGS_TO",       # 归属分类：(实体) -> (知识主题/上位类)
    "HAS_PROPERTY",     # 具有性质/规律：(几何对象/方法/图样) -> (投影规律/原则)
    "PRODUCES",         # 截切/相交/组合产生：(几何对象) -> (交线/几何结果)
    "SOLVED_BY",        # 采用某方法求解/读图：(几何对象/主题) -> (方法)
    "USES_RULE",        # 方法或图样依据某规律：(方法/图样) -> (规律/要素)
    "EXPRESSED_BY",     # 三维对象在二维图样中的表达与标注：(几何对象) -> (图样要素)
]

# 同名实体跨小节出现类型冲突时的优先级（具体类型优先于泛化的 KnowledgeTopic）
_TYPE_PRIORITY = {
    "Method": 5,
    "ProjectionRule": 4,
    "GeometricEntity": 3,
    "DrawingElement": 2,
    "KnowledgeTopic": 1,
}


class ExtractedEntity(BaseModel):
    name: str = Field(description="规范的工程图学中文术语名，简洁无序号，不含例题字母或整句描述")
    type: EntityType = Field(description="实体类型，严格从 5 类中选一")
    definition: str = Field(
        default="",
        description="严格摘录或忠实概括当前原文给出的定义（保留核心几何条件）；若原文未给出定义必须留空，严禁脑补",
    )
    detail: str = Field(
        default="",
        description="严格依据原文提炼的投影特性、变化规律、判定条件或要点；原文未提及则留空",
    )


class ExtractedRelation(BaseModel):
    subject: str = Field(description="头实体名称，必须与 entities 中的 name 完全一致")
    subject_type: EntityType
    relation: RelationType = Field(description="关系类型，严格从 6 类中选一")
    object: str = Field(description="尾实体名称，必须与 entities 中的 name 完全一致")
    object_type: EntityType
    description: str = Field(default="", description="依据原文的一句话关系说明（如截切条件、规律要点等）")


class KGChunkResult(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list)
    relations: list[ExtractedRelation] = Field(default_factory=list)


# ====================== 2. 大模型抽取系统提示词 ======================
SYSTEM_PROMPT = """你是工程图学知识图谱构建专家。请严格依据给定的《工程图学》教材正文小节，抽取规范的实体与有向关系。

【一、五类实体（“类-物-理-法-图”，严格 5 选 1）】
1. KnowledgeTopic（类）：知识章节或上位大类，如 投影法、特殊位置直线、特殊位置平面、曲面立体、表面交线、组合体尺寸标注。
2. GeometricEntity（物）：空间几何元素、基本立体、组合体或交线，如 正垂面、铅垂线、重影点、棱柱、圆柱、圆锥、圆球、截交线、相贯线、投射中心、投射线、投影面。
3. ProjectionRule（理）：教材正式命名的投影性质、投影规律或制图原则，如 同素性、从属性不变、平行性不变、简单比不变、相仿性、积聚性、全等性、三等规律。
4. Method（法）：投影、作图、求解或读图分析方法，如 中心投影法、平行投影法、正投影法、斜投影法、积聚性法、辅助平面法、比例作图法、形体分析法、线面分析法。
5. DrawingElement（图）：二维投影图、视图、图线、线框或尺寸标注要素，如 中心投影、平行投影、主视图、俯视图、左视图、粗实线、虚线、封闭线框、尺寸基准、定形尺寸、定位尺寸。

【二、统一归类铁律（消除类型漂移）】
- 凡以“……法”结尾的投影/作图/读图/分析方法（如 中心投影法、平行投影法、正投影法、斜投影法、辅助平面法），一律归为 Method（不要归为 KnowledgeTopic）。
- ProjectionRule 节点名必须是教材正式命名的简洁专业术语（一般 2~8 个字，如 积聚性、全等性、同素性、相仿性）；严禁将一整句陈述或现象描述拆成节点名（例如“投射线通过投射中心”、“中心投影大小随距离变化”），这类说明请直接写入对应实体的 detail 属性！

【三、六类有向关系（严格 6 选 1，注意箭头方向）】
1. BELONGS_TO：具体对象/方法/子主题 归属于 上位分类（例：中心投影法 -> 投影法；正投影法 -> 平行投影法）
2. HAS_PROPERTY：几何对象/方法/图样 具有 某正式投影性质或规律（例：平行投影法 -> 同素性；平行投影法 -> 积聚性）
3. PRODUCES：几何立体或投影方法 产生 某几何结果或投影图（例：圆柱 -> 椭圆截交线，description 写清“斜平面截切”）
4. SOLVED_BY：几何对象或问题 采用 某种方法求解或读图（例：相贯线 -> 辅助平面法）
5. USES_RULE：方法或图样 依据 某种正式投影规律或要素（例：积聚性法 -> 积聚性）
6. EXPRESSED_BY：三维对象在二维图样中 由某图样/标注要素表达（例：不可见轮廓 -> 虚线；组合体 -> 定形尺寸）

【四、忠实原文与过滤红线】
1. 忠实原文：definition 与 detail 必须直接摘录或紧贴教材原文表述，保留关键几何条件与推导前提（例如“把中心投影法中的投影中心移至无穷远处，各投射线相互平行”）。如果当前片段仅提及某术语名称但未给出定义，definition 必须留空 ""，严禁凭通用记忆脑补！
2. 严禁抽取例题中的具体字母/符号（如 点A、点S、直线EF、△ABC、平面H、k=ab/AB）、具体尺寸数字（如 20mm）以及图号/表号（如 图2-13、表2-1、例1）。
3. 每条关系的 subject 和 object 必须完全对应 entities 中已列出的 name，禁止悬空边。
4. 若当前片段仅为纯例题演算且无新知识点，返回空列表即可。
"""


# ====================== 3. PDF 清洗与按正文小节切块 ======================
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
            if re.match(r"^复\s*习\s*参\s*考\s*题", line):
                return "\n".join(lines)
            if line.isdigit() or _FIG_LINE_RE.match(line):
                continue
            lines.append(line)
    return "\n".join(lines)


def split_into_section_chunks(pdf_path: Path, max_chars: int = 1800, overlap: int = 150) -> list[dict]:
    """跳过章首学习目标导语，按正文小节标题切块。"""
    chapter_name = pdf_path.stem
    text = clean_pdf_text(pdf_path)

    raw_sections: list[tuple[str, bool, list[str]]] = []  # (title, is_major_intro, lines)
    started_body = False
    current_major = ""
    current_title = ""
    is_major_intro = False
    buffer: list[str] = []

    for line in text.splitlines():
        if len(line) <= 36 and _SECTION_RE.match(line):
            if started_body and buffer:
                raw_sections.append((current_title, is_major_intro, buffer))
                buffer = []
            started_body = True
            if line.startswith("§"):
                current_major = line
                current_title = f"{chapter_name} / {line}"
                is_major_intro = True
            else:
                prefix = f"{chapter_name} / {current_major}" if current_major else chapter_name
                current_title = f"{prefix} / {line}"
                is_major_intro = False
            buffer.append(line)
        elif started_body:
            # 只有进入第一个正文小节（§X.Y 或 一、）之后才收集文本，自动跳过章首学习目标导语
            buffer.append(line)

    if started_body and buffer:
        raw_sections.append((current_title, is_major_intro, buffer))

    # 若某个 §X.Y 节导语很短（<260字），直接合并到紧随其后的第一个“一、…”正文小节开头
    merged_sections: list[tuple[str, str]] = []
    pending_intro = ""
    for title, major_intro, sec_lines in raw_sections:
        content = "\n".join(sec_lines).strip()
        if major_intro and len(content) < 260:
            pending_intro = (pending_intro + "\n" + content).strip()
            continue
        if pending_intro:
            content = pending_intro + "\n" + content
            pending_intro = ""
        merged_sections.append((title, content))
    if pending_intro:
        merged_sections.append((chapter_name, pending_intro))

    # 仅对超长小节按字符窗口软切分
    chunks: list[dict] = []
    idx = 0
    for title, content in merged_sections:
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


# ====================== 4. 按实体名全局唯一去重与断点续跑 ======================
def merge_all_chunks(chunk_records: list[dict]) -> tuple[list[dict], list[dict]]:
    """按实体 name 全局唯一合并（消除同名类型漂移），并同步修正关系里的实体类型。"""
    entity_map: dict[str, dict] = {}

    # 1. 合并所有实体：同名只保留 1 个节点，冲突时按 _TYPE_PRIORITY 选主类型
    for rec in chunk_records:
        chapter = rec["chapter_path"]
        for ent in rec["entities"]:
            name = ent["name"].strip()
            if not name:
                continue
            if name not in entity_map:
                entity_map[name] = {**ent, "name": name, "source_chapters": [chapter]}
            else:
                existing = entity_map[name]
                if _TYPE_PRIORITY.get(ent["type"], 0) > _TYPE_PRIORITY.get(existing["type"], 0):
                    existing["type"] = ent["type"]
                if len(ent.get("definition", "")) > len(existing.get("definition", "")):
                    existing["definition"] = ent["definition"]
                if len(ent.get("detail", "")) > len(existing.get("detail", "")):
                    existing["detail"] = ent["detail"]
                if chapter not in existing["source_chapters"]:
                    existing["source_chapters"].append(chapter)

    # 2. 合并关系并同步为统一后的实体主类型
    relation_map: dict[tuple[str, str, str], dict] = {}
    for rec in chunk_records:
        for rel in rec["relations"]:
            subj = rel["subject"].strip()
            obj = rel["object"].strip()
            if subj not in entity_map or obj not in entity_map or subj == obj:
                continue
            normalized_rel = {
                "subject": subj,
                "subject_type": entity_map[subj]["type"],
                "relation": rel["relation"],
                "object": obj,
                "object_type": entity_map[obj]["type"],
                "description": rel.get("description", ""),
            }
            rkey = (subj, normalized_rel["relation"], obj)
            if rkey not in relation_map or len(normalized_rel["description"]) > len(relation_map[rkey]["description"]):
                relation_map[rkey] = normalized_rel

    return list(entity_map.values()), list(relation_map.values())


def run_extraction(limit: int | None = None, reset: bool = False) -> Path:
    """执行教材三元组抽取，支持断点续跑与 --limit 小样本试抽。"""
    out_path = settings.kg_triples_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_chunks: list[dict] = []
    for pdf_name in TEXTBOOK_PDFS:
        pdf_path = settings.resolved_textbook_dir / pdf_name
        if not pdf_path.exists():
            raise FileNotFoundError(f"未找到教材文件：{pdf_path}")
        all_chunks.extend(split_into_section_chunks(pdf_path))

    if limit is not None:
        all_chunks = all_chunks[:limit]

    chunk_records: list[dict] = []
    if out_path.exists() and not reset:
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        chunk_records = saved.get("chunks", [])
    done_ids = {rec["chunk_id"] for rec in chunk_records}

    structured_llm = get_structured_llm(KGChunkResult, temperature=0.0)
    print(f"待处理小节数：{len(all_chunks)}（已完成断点：{len(done_ids)}）")

    for chunk in tqdm(all_chunks, desc="抽取工程图学三元组"):
        if chunk["chunk_id"] in done_ids:
            continue

        user_prompt = f"章节来源：{chunk['chapter_path']}\n\n教材正文：\n{chunk['text']}"
        result: KGChunkResult = structured_llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ])

        valid_names = {e.name.strip() for e in result.entities if e.name.strip()}
        clean_rels = [
            r.model_dump()
            for r in result.relations
            if r.subject.strip() in valid_names
            and r.object.strip() in valid_names
            and r.subject.strip() != r.object.strip()
        ]

        chunk_records.append({
            "chunk_id": chunk["chunk_id"],
            "chapter_path": chunk["chapter_path"],
            "char_count": len(chunk["text"]),
            "entities": [e.model_dump() for e in result.entities],
            "relations": clean_rels,
        })
        done_ids.add(chunk["chunk_id"])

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
