# EduCAD-Agent

> **融合工程图学知识图谱（Neo4j）+ HyDE 跨语言检索与几何特征树重排（Milvus）+ LangGraph 多智能体编排的交互式教学问答系统**

`EduCAD-Agent` 面向工程图学与 CAD 课程课后辅导场景，打通了 **“教材结构化知识图谱关联推理 → 假设性建模步骤转译（HyDE）宽召回 → 通用几何特征树结构指纹 LLM 重排 → 可选 OpenCASCADE/mclpm 实时渲染 3D 可交互展示”** 的完整工程闭环，采用现代全栈架构（`uv` + `LangGraph 1.x` + `FastAPI SSE` + `React 19 + TypeScript + Tailwind CSS`）实现。

---

## 核心特性

- **教材级知识图谱构建（“类-物-理-法-图”五维本体）**
  - 按教材小节语义切块，基于 `llm.with_structured_output` 忠实原文抽取 5 类节点（`KnowledgeTopic`、`GeometricEntity`、`ProjectionRule`、`Method`、`DrawingElement`）与 6 类强语义有向关系（`BELONGS_TO`、`HAS_PROPERTY`、`PRODUCES`、`SOLVED_BY`、`USES_RULE`、`EXPRESSED_BY`），内置全局按名去重、断点续跑与 `cad_kg_metadata.json` 模式层说明书导出。
- **图谱关联知识检索 + Cypher 双重安全护栏**
  - 结合 Milvus（带定义编码）实现口语提问到规范图谱实体的语义对齐；
  - 生成 Cypher 前强制只读关键字拦截 + Neo4j `EXPLAIN` 语法预检（失败带报错重试，上限 2 次防死循环）；
  - 叠加确定性 **1 跳全向关联 + 2 跳横向兄弟对比** 子图扩展，既防止图谱退化为单点字典，又直接驱动前端原生 Canvas 交互式局部知识图谱。
- **独立 HyDE 跨语言转译 + 通用几何结构指纹重排（Rerank）**
  - **宽召回**：通过 Few-Shot LLM 将中文抽象提问转译为同风格英文建模步骤，经 Milvus 宽召回 `max(top_k * 2, 6)` 个候选模型；
  - **通用精排**：零硬编码递归遍历每个候选模型的 `*_lite.json` 特征树，通用提取“建模操作类型分布 + 拓扑层级骨架 + 英文建模摘要”，由大模型结构化输出重排顺序与选型理由，显著避免“语义相近但几何轮廓不符”（如法兰盘错召成方形支座）的误差。
- **跨环境 3D 渲染与开源零门槛降级**
  - 主 `uv` 环境通过轻量 HTTP 接口调用独立 `conda`（`pythonocc-core` + `mclpm`）渲染服务导出二进制 STL，再由 `trimesh` 转为 `.glb` 并本地缓存，在浏览器中通过本地打包的 `@google/model-viewer` 实现 360° 交互预览；
  - 未启动 3D 渲染服务时自动优雅降级为“建模步骤 + `*_lite.json` 折叠预览”，克隆即可零报错运行。
- **现代全栈流式体验（React + TypeScript + Tailwind）**
  - `LangGraph` 原生 `stream_mode=["custom", "messages", "values"]` + `SqliteSaver` 多会话 `thread_id` 持久化记忆；
  - `FastAPI` 推送标准 SSE（实时思考检索步骤含 HyDE 与重排理由 + 终态回答逐字打字机流 + 图谱与模型载荷）；
  - **React + Vite 深色极简三栏工作区**：左侧多会话管理（本地持久化）与设置弹窗；中间流式对话（支持 Markdown 表格、KaTeX 公式、对话内联 3D 模型卡片与中断停止）；右侧可折叠检查器支持 `3D 模型（单图 / Top-K 批量网格对比 / JSON 树）` 与 `vis-network 原生深色知识图谱` 一键切换。

---

## 系统架构与 LangGraph 状态流转

```mermaid
flowchart LR
    subgraph UI["现代 Web 前端 (React + TS + Tailwind)"]
        FE["frontend/ (Vite :5173)<br/>多会话侧栏 / 实时思考折叠 / 对话内联 3D<br/>右侧可折叠检查器: Top-K 网格 3D / vis-network 图谱"]
    end

    subgraph API["后端服务层 (FastAPI :8000)"]
        FA["api/main.py & api/routes.py<br/>POST /api/chat/stream (SSE)<br/>POST /api/models/render<br/>GET /api/models/json & /assets (.glb)"]
    end

    subgraph AGENT["LangGraph 1.x 多智能体编排 (SqliteSaver 持久化记忆)"]
        PP{"preprocess<br/>改写+路由二合一<br/>(首轮跳过改写)"} -- "general_chat" --> DR["direct_reply<br/>通用回复"]
        PP -- "domain_qa (并行支路A)" --> AE["align_entities<br/>Milvus 实体对齐"]
        AE --> GC["generate_cypher"] <--> CC["check_cypher<br/>只读护栏 + EXPLAIN"]
        CC --> QK["query_kg<br/>Cypher + 1~2跳关联子图"]
        PP -- "domain_qa (并行支路B)" --> HM["hyde_recall_model<br/>HyDE 转译 → Milvus 宽召回"]
        HM --> RR["rerank_models<br/>通用特征树指纹 LLM 重排"]
        QK & RR --> GA["generate_answer (defer 汇合)<br/>融合图谱与模型结构讲解"]
    end

    subgraph DATA["存储与可选几何引擎"]
        N4J[("Neo4j Docker<br/>工程图学知识图谱")]
        MV[("Milvus Docker<br/>实体对齐 + CAD 模型库")]
        OCC["可选: conda mclcad (18021)<br/>mclpm + OCC 导出 STL/STEP"]
    end

    FE <-- "SSE / HTTP" --> FA
    FA --> PP
    AE & HM <--> MV
    CC & QK <--> N4J
    FA -. "按需缓存转 .glb" .-> OCC
```

---

## 技术栈

| 模块 | 核心技术 |
| :--- | :--- |
| **工程与环境管理** | Python 3.11+、`uv`、`pydantic-settings`、`python-dotenv`、Node.js 20+ |
| **图数据库与向量库** | Neo4j（Docker，Cypher + `EXPLAIN` 预检）、Milvus（Docker，`pymilvus` `MilvusClient` + `COSINE`） |
| **大模型与智能体** | OpenAI 兼容 LLM（DeepSeek / Qwen）、在线跨语言 Embedding（如 `Qwen3-Embedding-4B` / `BGE-M3`）、`LangChain`（`with_structured_output`）、`LangGraph 1.x`（`StateGraph` + `SqliteSaver`） |
| **后端与 3D 转换** | `FastAPI` + `Uvicorn`（原生 SSE）、`trimesh` |
| **现代 Web 前端** | `Vite`、`React 19`、`TypeScript`、`Tailwind CSS v4`、`@google/model-viewer`、`vis-network`、`react-markdown` + `KaTeX`、`lucide-react` |
| **可选 3D 几何内核** | 独立 `conda` 环境下的 `mclpm` + `pythonocc-core`（进程外 HTTP 解耦） |

---

## 项目目录结构

```text
EduCAD-Agent/
├── pyproject.toml                   # Python 后端 uv 依赖与构建配置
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
├── frontend/                        # React + TypeScript + Tailwind 现代 Web 前端
│   ├── package.json
│   ├── vite.config.ts
│   └── src/
│       ├── App.tsx                  # 深色极简三栏工作区 + 多会话持久化 + 内联 3D
│       ├── api.ts                   # 原生 Fetch SSE 流式通信与 AbortController 中断
│       ├── types.ts                 # 前后端强类型数据契约
│       └── components/
│           ├── MarkdownMessage.tsx  # Markdown 表格 + KaTeX 公式渲染
│           ├── ModelViewer3D.tsx    # 本地打包 @google/model-viewer 3D 画布
│           ├── KnowledgeGraph.tsx   # vis-network 原生深色 Canvas 交互图谱
│           └── InspectorPanel.tsx   # 右侧可折叠 3D（单图/多图网格）与图谱检查器
└── src/educad_agent/
    ├── core/                        # 公共基础设施：settings / llm / embedding / neo4j / milvus / cad_renderer
    ├── pipeline/                    # 离线建库：kg_extractor / kg_importer / index_builder
    ├── agent/                       # LangGraph 状态机：state / schemas / graph / nodes/*
    └── api/                         # FastAPI 异步 SSE 流式后端：main / routes
```

---

## 快速启动指南

### 1. 安装后端与前端依赖

```powershell
git clone <your-repo-url>
cd EduCAD-Agent

# 安装 Python 后端依赖
uv sync

# 安装 React 前端依赖
cd frontend
npm install
cd ..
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

# 终端 3：启动 React + Vite 现代前端（浏览器访问 http://localhost:5173）
cd frontend
npm run dev
```

---

## 开源说明

- 本仓库不包含任何闭源 CAD 几何内核源码与私有数据集；`scripts/mclpm_render_server.py` 仅作为可选的外部 HTTP 渲染桥接脚本，在未配置 `mclpm` / `pythonocc-core` 时系统会自动降级展示模型描述与 JSON 结构，保证开箱可运行。
