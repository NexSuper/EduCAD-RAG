# 📐 EduCAD-Agent

> **融合工程图学知识图谱（Neo4j）+ HyDE 跨语言三维模型检索（Milvus）+ LangGraph 多智能体编排的交互式教学问答系统**

`EduCAD-Agent` 面向工程图学与 CAD 课程课后辅导场景，打通了 **“教材结构化知识图谱关联推理 → 假设性建模步骤转译（HyDE）召回三维模型 → 可选 OpenCASCADE/mclpm 实时渲染 3D 可交互展示”** 的完整工程闭环，采用现代 Python 工程栈（`uv` + `LangGraph 1.x` + `FastAPI SSE` + `Streamlit`）实现。

---

## ✨ 核心特性

- **教材级知识图谱构建（“类-物-理-法-图”五维本体）**
  - 按教材小节语义切块，基于 `llm.with_structured_output` 忠实原文抽取 5 类节点（`KnowledgeTopic`、`GeometricEntity`、`ProjectionRule`、`Method`、`DrawingElement`）与 6 类强语义有向关系（`BELONGS_TO`、`HAS_PROPERTY`、`PRODUCES`、`SOLVED_BY`、`USES_RULE`、`EXPRESSED_BY`），内置全局按名去重、断点续跑与 `cad_kg_metadata.json` 模式层说明书导出。
- **图谱关联知识检索 + Cypher 双重安全护栏**
  - 结合 Milvus（带定义编码）实现口语提问到规范图谱实体的语义对齐；
  - 生成 Cypher 前强制只读关键字拦截 + Neo4j `EXPLAIN` 语法预检（失败带报错重试，上限 2 次防死循环）；
  - 叠加确定性 **1 跳全向关联 + 2 跳横向兄弟对比** 子图扩展，既防止图谱退化为单点字典，又直接输出给前端 PyVis 绘制交互式局部图谱。
- **独立 HyDE 跨语言建模风格转译**
  - 针对“中文抽象概念提问”与“英文分步 CAD 建模描述”之间的语义鸿沟，通过 Few-Shot LLM 将用户问题转译为同风格英文建模步骤，再经 Milvus 精准召回 Top-3 候选模型（`model_id` 与轻量化 `*_lite.json`）。
- **跨环境 3D 渲染与开源零门槛降级**
  - 主 `uv` 环境通过轻量 HTTP 接口调用独立 `conda`（`pythonocc-core` + `mclpm`）渲染服务导出二进制 STL，再由 `trimesh` 转为 `.glb` 并本地缓存，在浏览器中通过 `<model-viewer>` 实现 360° 交互预览；
  - 未启动 3D 渲染服务时自动优雅降级为“建模步骤 + `*_lite.json` 折叠预览”，克隆即可零报错运行。
- **现代全栈流式体验**
  - `LangGraph` 原生 `stream_mode=["custom", "messages", "values"]` + `SqliteSaver` 多用户/多会话 `thread_id` 持久化记忆；
  - `FastAPI` 推送标准 SSE（实时节点思考步骤 + 终态回答逐字打字机流 + 图谱与模型载荷）；
  - `Streamlit` 双栏界面：左栏聊天与折叠思考追踪，右栏 3D 预览 / PyVis 局部图谱 / Top-3 候选一键切换。

---

## 🏗️ 系统架构与 LangGraph 状态流转

```mermaid
flowchart LR
    subgraph UI["交互展示层"]
        ST["Streamlit 双栏前端 (ui/app.py)<br/>多会话管理 / 思考过程折叠 / 打字机流<br/>3D Model-Viewer / PyVis 图谱 / Top-3 切换"]
    end

    subgraph API["后端服务层 (FastAPI)"]
        FA["api/main.py & api/routes.py<br/>POST /api/chat/stream (SSE)<br/>POST /api/models/render<br/>StaticFiles /assets (.glb)"]
    end

    subgraph AGENT["LangGraph 1.x 多智能体编排 (SqliteSaver 持久化记忆)"]
        RW["rewrite<br/>多轮语义转写"] --> RT{"router<br/>意图分流"}
        RT -- "general_chat" --> DR["direct_reply<br/>通用回复"]
        RT -- "domain_qa" --> AE["align_entities<br/>Milvus 实体对齐"]
        AE --> GC["generate_cypher"] <--> CC["check_cypher<br/>只读护栏 + EXPLAIN"]
        CC --> QK["query_kg<br/>Cypher + 1~2跳关联子图"]
        QK --> HM["hyde_recall_model<br/>HyDE 转译 → Milvus 召回模型"]
        HM --> GA["generate_answer<br/>融合图谱与模型结构讲解"]
    end

    subgraph DATA["存储与可选几何引擎"]
        N4J[("Neo4j Docker<br/>工程图学知识图谱")]
        MV[("Milvus Docker<br/>实体对齐 + CAD 模型库")]
        OCC["可选: conda mclcad (18021)<br/>mclpm + OCC 导出 STL/STEP"]
    end

    ST <-- "SSE / HTTP" --> FA
    FA --> RW
    AE & HM <--> MV
    CC & QK <--> N4J
    FA -. "按需缓存转 .glb" .-> OCC
```

---

## 🛠️ 技术栈

| 模块 | 核心技术 |
| :--- | :--- |
| **工程与环境管理** | Python 3.11+、`uv`、`pydantic-settings`、`python-dotenv` |
| **图数据库与向量库** | Neo4j（Docker，Cypher + `EXPLAIN` 预检）、Milvus（Docker，`pymilvus` `MilvusClient` + `COSINE`） |
| **大模型与智能体** | OpenAI 兼容 LLM（DeepSeek / Qwen）、在线跨语言 Embedding（如 `Qwen3-Embedding-4B` / `BGE-M3`）、`LangChain`（`with_structured_output`）、`LangGraph 1.x`（`StateGraph` + `SqliteSaver`） |
| **前后端与可视化** | `FastAPI` + `Uvicorn`（原生 SSE）、`Streamlit`、`PyVis`、`<model-viewer>`、`trimesh` |
| **可选 3D 几何内核** | 独立 `conda` 环境下的 `mclpm` + `pythonocc-core`（进程外 HTTP 解耦） |

---

## 📂 项目目录结构

```text
EduCAD-Agent/
├── pyproject.toml                   # uv 依赖与构建配置
├── .env.example                     # 环境变量模板（复制为 .env 使用）
├── docker-compose.yml               # Neo4j Docker 编排示例
├── scripts/
│   └── mclpm_render_server.py       # 可选：运行在 conda mclcad 环境的 OCC STL/STEP 渲染服务
├── data/
│   ├── kg/                          # 抽取的三元组与导出的 cad_kg_metadata.json
│   ├── cases/
│   │   ├── annotations/             # CAD 模型自然语言描述 (.txt，不入 Git)
│   │   ├── scripts/                 # CAD 轻量化建模脚本 (*_lite.json，不入 Git)
│   │   └── assets/                  # 渲染缓存产物 (.stl / .glb，不入 Git)
│   └── checkpoints.sqlite           # LangGraph 多用户会话记忆库（自动生成）
└── src/educad_agent/
    ├── core/                        # 公共基础设施：settings / llm / embedding / neo4j / milvus / cad_renderer
    ├── pipeline/                    # 离线建库：kg_extractor / kg_importer / index_builder
    ├── agent/                       # LangGraph 状态机：state / schemas / graph / nodes/*
    ├── api/                         # FastAPI 异步 SSE 流式后端：main / routes
    └── ui/                          # Streamlit 双栏 3D + PyVis 前端：app / components
```

---

## 🚀 快速启动指南

### 1. 安装依赖（`uv`）

```powershell
git clone <your-repo-url>
cd EduCAD-Agent
uv sync --extra ui
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，填入你的 LLM、在线 Embedding API、Neo4j 与 Milvus 地址：

```powershell
cp .env.example .env
```

关键配置项说明：
- `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL`：OpenAI 兼容对话模型（如 DeepSeek）
- `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL` / `EMBEDDING_MODEL`：OpenAI 兼容向量模型（推荐中英跨语言模型，如 `Qwen/Qwen3-Embedding-4B` 或 `BAAI/bge-m3`）
- `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD`：本地 Neo4j Docker 连接信息
- `MILVUS_URI`：本地 Milvus Docker 连接地址（默认 `http://127.0.0.1:19530`）
- `MCLPM_URL`：可选的 3D 渲染服务地址（默认 `http://127.0.0.1:18021`，未启动自动降级）

### 3. 启动基础数据库（Neo4j & Milvus）

- Neo4j 可使用根目录 `docker-compose.yml` 一键启动：`docker compose up -d`（Web 控制台 `http://localhost:7474`）；
- Milvus Standalone 按官方 Docker Compose 启动并监听 `19530` 端口。

### 4. 离线构建知识图谱与向量库（首次运行）

```powershell
# 1) 从教材 PDF 抽取知识图谱三元组（可加 --limit 3 小样本试跑）
uv run python -m educad_agent.pipeline.kg_extractor

# 2) 导入 Neo4j 并导出模式层说明书 cad_kg_metadata.json
uv run python -m educad_agent.pipeline.kg_importer --clear

# 3) 构建 Milvus 双集合（图谱实体对齐库 + CAD 模型描述库，支持断点续传）
uv run python -m educad_agent.pipeline.index_builder --limit 1000
```

### 5. 启动全栈服务

```powershell
# 终端 1（可选：开启真 3D .glb 渲染；需在装有 pythonocc-core + mclpm 的 conda 环境执行）
conda activate mclcad
python scripts/mclpm_render_server.py --port 18021

# 终端 2：启动 FastAPI 异步流式后端（默认 8000 端口，Swagger 文档见 /docs）
uv run uvicorn educad_agent.api.main:app --host 127.0.0.1 --port 8000

# 终端 3：启动 Streamlit 双栏前端（自动打开 http://localhost:8501）
uv run streamlit run src/educad_agent/ui/app.py
```

---

## 📄 开源说明

- 本仓库不包含任何闭源 CAD 几何内核源码与私有数据集；`scripts/mclpm_render_server.py` 仅作为可选的外部 HTTP 渲染桥接脚本，在未配置 `mclpm` / `pythonocc-core` 时系统会自动降级展示模型描述与 JSON 结构，保证开箱可运行。
