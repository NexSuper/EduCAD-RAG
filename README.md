# EduCAD-Agent

> **融合工程图学知识图谱（Neo4j）+ HyDE 跨语言三维模型检索与特征树重排（Milvus）+ LangGraph 并行编排的交互式教学问答系统**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.x-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19_%2B_TypeScript_%2B_Tailwind-61DAFB?logo=react&logoColor=black)
![Neo4j](https://img.shields.io/badge/Neo4j-5.x-008CC1?logo=neo4j&logoColor=white)
![Milvus](https://img.shields.io/badge/Milvus-Vector_DB-00A1EA)
![License](https://img.shields.io/badge/License-MIT-green)

`EduCAD-Agent` 面向工程图学与 CAD 课程课后辅导场景，打通了 **“前置改写路由二合一 → 教材知识图谱关联检索与 HyDE 三维模型重排双路并行 → 后台异步 OCC 3D 渲染与流式讲解重叠输出”** 的完整工程闭环，采用现代全栈架构（`uv` + `LangGraph 1.x` + `FastAPI SSE` + `React 19 + TypeScript + Tailwind CSS v4`）实现。

---

## 界面演示

### 1. 三栏对话与三维 CAD 模型实时交互（含 Top-K 切换与几何结构重排）

![EduCAD-Agent 对话与 3D 模型展示](docs/image/chat_3d_demo.png)

### 2. Neo4j 工程图学局部知识图谱关联子图

![EduCAD-Agent 局部知识图谱可视化](docs/image/kg_subgraph_demo.png)

---

## 核心特性

- **教材级知识图谱构建（“类-物-理-法-图”五维本体）**
  - 按教材小节语义切块，基于大模型原生结构化输出忠实原文抽取 5 类节点（知识主题、几何实体、投影规律、分析方法、图样要素）与 6 类强语义有向关系（所属、具有性质、产生、求解方法、遵循规律、视图表达），内置全局按名去重、断点续跑与图谱模式层说明书导出。
- **图谱关联知识检索 + Cypher 双重安全护栏**
  - 采用 **“Neo4j 精准名称直匹配 + Milvus 语义兜底”** 双路实体对齐，既防专业短词被向量误召，又能把口语提问对齐到规范图谱实体；
  - 执行 Cypher（Neo4j 查询语句）前强制只读关键字拦截 + Neo4j `EXPLAIN` 语法预检（失败携带报错自纠重试，上限 2 次防死循环）；
  - 叠加确定性 **1 跳全向关联 + 2 跳横向兄弟对比** 子图扩展，既防止图谱退化为单点字典，又直接驱动前端原生 Canvas 交互式局部知识图谱。
- **独立 HyDE 跨语言转译 + 通用几何特征树结构指纹重排（Rerank）**
  - **宽召回**：通过 Few-Shot LLM 将中文抽象提问转译为同风格英文建模步骤，经 Milvus 扩大初筛池召回多个候选模型；
  - **通用精排**：零硬编码递归遍历候选模型的轻量化特征树脚本（`*_lite.json`），自动提取“基础图元统计 + 建模算子统计 + 折叠拓扑骨架”，结合建模摘要由大模型结构化输出精排顺序与选型理由，显著解决“文本语义相近但几何轮廓不符”（如法兰盘错召成方形支座）的问题，且天然兼容未来新增建模算子。

---

## 工程优化与性能设计（并发 · 降延迟 · 省 Token · 容错）

面向生产可用性与成本控制，系统在推理并发、Token 消耗与工程鲁棒性上做了针对性设计：

| 优化维度 | 具体工程实现 | 核心收益 |
| :--- | :--- | :--- |
| **图谱 & 模型双路并行** | 意图识别判定为专业问答后，通过 LangGraph 原生并行扇出（Fan-out）同时启动「知识图谱检索支路」与「三维模型检索重排支路」，两条支路状态完全隔离；汇合讲解节点启用延迟等待机制，即使图谱支路触发 Cypher 语法重试导致分支不等长，也确保全部收敛后**仅触发一次回答**。 | 端到端前置延迟从串行相加降至两条支路的较大值，大幅缩短首字等待（TTFT）。 |
| **3D 后台并行渲染** | FastAPI 流式后端维护轻量后台线程池，在实时推送中监听到精排拍板最终 Top-1 模型后**立即在后台异步启动 OCC 渲染**，与前端打字机流式讲解完全重叠（既避免提前误渲染粗召回旧 Top-1，也不阻塞首字输出）。 | 实测（1.5s 渲染 + 2.5s 吐字）：**文字结束 → 3D 出现尾延迟从 `1500ms` 降至 `0.1ms`**，实现“文字落笔即出 3D”。 |
| **前置合并 + 首轮短路** | 将多轮上下文改写与意图路由合并为单个前置理解节点：**首轮无历史对话彻底跳过改写**，多轮追问则单次结构化输出同步完成指代补全与路由。 | 首轮省去改写 Prompt 与输出 Token；多轮前置大模型往返直接砍半。 |
| **快慢模型分层路由** | 抽象“主力模型 / 轻量快模型”双档工厂：前置路由、关键词抽取、HyDE 转译、模型重排与日常闲聊全部下沉至低延迟快模型（支持跨服务商混搭或平滑替换为本地微调小模型；未单独配置时无缝回退主模型），仅 Cypher 生成与最终教学讲解调用主力模型。 | 显著降低中间调度节点延迟与 API 费用，同时兼顾开源零门槛配置。 |
| **特征树结构指纹压缩 + 批量向量化** | 重排阶段不直接灌入冗长的 `*_lite.json`（三维模型表示脚本）原文，而是通过通用递归压缩算法提取紧凑结构指纹；实体对齐阶段将多关键词循环向量化改为单次批量编码请求。 | 相比原始 JSON 节省 **~80% 重排输入 Token**，并减少多次 Embedding 网络往返。 |
| **跨环境解耦、安全护栏与优雅降级** | ① 只读 Cypher 正则拦截写操作 + Neo4j `EXPLAIN` 语法预检；② `uv` 主环境与 `conda`（`pythonocc-core`）进程外 HTTP 解耦，内置 `pythonocc 7.4→7.7+` 兼容补丁（受限于 python-occ 为预编译包，uv 无法直接安装，同时 mclpm 依赖 7.4 版本），未启 18021 服务自动降级展示建模步骤与 JSON；③ 模型文件读取防路径穿越、`.glb` 本地缓存、前端历史轮次自动收起内联 3D 防 WebGL 上下文溢出。 | 消除依赖冲突与安全风险，克隆即可零报错运行。 |

---

## RAGAS 自动化评测与消融对比

基于工程图学教材构建 30 道测试题（覆盖概念定义、关联对比、求解方法、三维形体 4 类场景），以 **Baseline（Naive Vector RAG：仅单点向量召回实体与模型）** 为对照组，使用 **RAGAS** 评测 4 项经典指标：

![EduCAD-Agent RAGAS 自动化评测与消融对比](docs/image/ragas_ablation_overview.png)

> 复现方式：安装可选评测依赖 `uv sync --extra eval`，准备测试集后执行 `uv run python eval/run_ragas.py --mode both`（支持断点续跑与独立重绘 `eval/plot_results.py`）。

---

## 系统架构与多智能体状态流转

```mermaid
flowchart TD
    UI["交互前端（React + TypeScript）<br/>多会话管理 · 实时思考过程 · 对话内联 3D 模型 · 交互式知识图谱"]

    API["流式后端服务（FastAPI + SSE）<br/>会话持久化记忆 · 逐字流式推送 · 后台异步 3D 渲染调度"]

    UI <--> |"SSE 实时流 / HTTP"| API

    subgraph AGENT["LangGraph 多智能体并行编排"]
        PP{"前置理解与意图分流（快模型）<br/>首轮免改写 · 多轮自动补全指代"}
        DR["通用对话直接回复（快模型）"]

        subgraph KG_PATH["并行支路 A：知识图谱关联检索"]
            AE["双路实体对齐（快模型）<br/>精准名称匹配 + 向量语义兜底"]
            GC["生成图谱查询语句（主模型）"]
            CC["安全护栏与语法预检<br/>拦截写操作 + EXPLAIN 校验"]
            QK["图谱执行与关联扩展<br/>1 跳关系网 + 2 跳横向对比"]
            AE --> GC <--> CC --> QK
        end

        subgraph CAD_PATH["并行支路 B：跨语言三维模型检索"]
            HM["建模步骤转译 HyDE（快模型）<br/>中文提问 → 英文建模步骤 → 向量宽召回"]
            RR["几何特征树精排（快模型）<br/>压缩特征树指纹 → 筛选最匹配 Top-K"]
            HM --> RR
        end

        GA["融合知识图谱与模型结构 · 流式教学讲解（主模型）<br/>自动等待双支路全部完成后汇合输出"]

        PP -- "日常闲聊" --> DR
        PP -- "工程图学 / 零件提问" --> AE
        PP -- "工程图学 / 零件提问" --> HM
        QK --> GA
        RR --> GA
    end

    subgraph INFRA["底层存储与可选 3D 几何内核"]
        N4J[("Neo4j 图数据库<br/>教材结构化知识图谱")]
        MV[("Milvus 向量库<br/>规范实体库 + 三维模型库")]
        OCC["可选：独立 Conda 几何渲染服务<br/>OpenCASCADE 生成 3D 网格 (.glb)"]
    end

    API --> PP
    AE & HM <--> MV
    CC & QK <--> N4J
    RR -. "拍板 Top-1 后立即后台异步渲染" .-> OCC
```

---

## 技术栈

| 模块 | 核心技术 |
| :--- | :--- |
| **工程与环境管理** | Python 3.11+、`uv`、`pydantic-settings`、`python-dotenv`、Node.js 20+ |
| **图数据库与向量库** | Neo4j（Docker，Cypher + `EXPLAIN` 预检）、Milvus（Docker，`pymilvus` `MilvusClient` + `COSINE`） |
| **大模型与智能体** | OpenAI 兼容主/快双档 LLM（DeepSeek / Qwen / 本地模型）、在线跨语言 Embedding（如 `Qwen3-Embedding-4B` / `BGE-M3`）、`LangChain`（`with_structured_output`）、`LangGraph 1.x`（并行 `StateGraph` + `defer` + `SqliteSaver`） |
| **后端与 3D 转换** | `FastAPI` + `Uvicorn`（原生 SSE + 后台渲染线程池）、`trimesh` |
| **现代 Web 前端** | `Vite`、`React 19`、`TypeScript`、`Tailwind CSS v4`、`@google/model-viewer`、`vis-network`、`react-markdown` + `KaTeX`、`lucide-react` |
| **可选 3D 几何内核** | 独立 `conda` 环境下的 `mclpm` + `pythonocc-core`（进程外 HTTP 解耦） |

---

## 项目目录结构

```text
EduCAD-Agent/
├── pyproject.toml                   # Python 后端 uv 依赖与构建配置
├── .env.example                     # 环境变量模板（复制为 .env 使用）
├── docker-compose.yml               # Neo4j Docker 编排示例
├── LICENSE                          # MIT 开源协议
├── scripts/
│   └── mclpm_render_server.py       # 可选：运行在 conda mclcad 环境的 OCC STL/STEP 渲染服务
├── eval/                            # RAGAS 自动化评测与 Matplotlib 可视化脚本（run_ragas / plot_results）
├── frontend/                        # React 19 + TypeScript + Tailwind 现代 Web 前端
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
    ├── core/                        # 公共基础设施：settings / llm(双档) / embedding / neo4j / milvus / cad_renderer
    ├── pipeline/                    # 离线建库：kg_extractor / kg_importer / index_builder
    ├── agent/                       # LangGraph 状态机：state / schemas / graph / nodes(preprocess, direct_reply, knowledge_path)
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

#### （可选）配置 3D 几何渲染独立 Conda 环境（`mclcad`）

由于 `pythonocc-core`（OpenCASCADE 绑定）仅提供 Conda 预编译二进制包而无官方 PyPI Wheel，如需开启真 3D `.glb` 渲染，可创建独立 Conda 环境运行 `scripts/mclpm_render_server.py`（未配置时主系统仍可正常运行并自动降级）：

```powershell
# 1. 创建独立 Conda 环境（已实测验证版本：Python 3.11.12 + pythonocc-core 7.9.0）
conda create -n mclcad -c conda-forge python=3.11.12 pythonocc-core=7.9.0 numpy=2.4.6 -y
conda activate mclcad

# 2. 安装参数化建模求值库与轻量 HTTP 服务依赖
pip install mclpm==0.2.0 fastapi==0.165.0 uvicorn==0.55.0 pydantic==2.14.4
```


### 2. 配置环境变量

复制 `.env.example` 为 `.env`，填入你的 LLM、在线 Embedding API、Neo4j 与 Milvus 地址：

```powershell
cp .env.example .env
```

关键配置项说明：
- `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL`：主力对话模型（负责 Cypher 生成与最终教学讲解）
- `FAST_LLM_API_KEY` / `FAST_LLM_BASE_URL` / `FAST_LLM_MODEL`：**可选快模型**（负责路由、抽词、HyDE 转译、重排与闲聊；留空自动复用主模型，支持跨服务商混搭或接入本地微调模型）
- `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL` / `EMBEDDING_MODEL`：OpenAI 兼容向量模型（推荐中英跨语言模型，如 `Qwen/Qwen3-Embedding-4B` 或 `BAAI/bge-m3`）
- `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD`：本地 Neo4j Docker 连接信息
- `MILVUS_URI`：本地 Milvus Docker 连接地址（默认 `http://127.0.0.1:19530`）
- `MCLPM_URL`：可选的 3D 渲染服务地址（默认 `http://127.0.0.1:18021`，未启动自动优雅降级）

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

# 终端 2：启动 FastAPI 流式后端（默认 8000 端口，Swagger 文档见 /docs）
uv run uvicorn educad_agent.api.main:app --host 127.0.0.1 --port 8000

# 终端 3：启动 React + Vite 现代前端（浏览器访问 http://localhost:5173）
cd frontend
npm run dev
```

---

## Roadmap（后续演进方向）

- [ ] **离线结构指纹预计算与缓存**：将特征树结构指纹提前存入 Milvus 标量字段消除在线磁盘 I/O，并对静态教材图谱子图引入多级缓存，对用户常用问题进行缓存；
- [ ] **本地微调小模型替代快模型层**：基于领域数据 LoRA 微调轻量模型承接 `FAST_LLM_*` 路由与重排节点，进一步压缩推理延迟与调用成本；
- [ ] **二三维联动教学**：基于 `mclpm` 离屏渲染输出主/俯/左标准三视图，并与 3D 模型及参数化修改闭环联动。

---

## 开源说明与协议

- 本仓库不包含任何闭源 CAD 几何内核源码、私有教材原文与个人笔记数据；`scripts/mclpm_render_server.py` 仅作为可选的外部 HTTP 渲染桥接脚本，未配置 `mclpm` / `pythonocc-core` 时自动降级展示模型描述与特征树 JSON。
- 本项目基于 [MIT License](LICENSE) 开源。
