/** EduCAD-Agent 现代 Web 前端主入口（深度复刻 Antigravity 深色极简三栏工作区） */

import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowUp,
  Box,
  ChevronDown,
  ChevronRight,
  Compass,
  Layers,
  Loader2,
  Maximize2,
  Network,
  PanelLeft,
  PanelRight,
  Plus,
  RefreshCw,
  Settings,
  Square,
  Trash2,
  X,
} from "lucide-react";
import { checkHealth, renderCadModel, streamChat } from "./api";
import InspectorPanel, { type InspectorTab } from "./components/InspectorPanel";
import MarkdownMessage from "./components/MarkdownMessage";
import ModelViewer3D from "./components/ModelViewer3D";
import type { CADModelItem, ChatMessage, Conversation, HealthInfo, StepEvent } from "./types";

const STORAGE_CONVS_KEY = "educad_conversations_v1";
const STORAGE_SETTINGS_KEY = "educad_settings_v1";
const DEFAULT_API_BASE = "http://127.0.0.1:8000";

const QUICK_PROMPTS = [
  { icon: Compass, text: "什么是相贯线？一般用什么方法求解？" },
  { icon: Box, text: "什么是法兰盘？它通常由哪些基本几何体构成？" },
  { icon: Layers, text: "正投影的基本特性有哪些？请用表格对比。" },
];

const STEP_LABELS: Record<string, string> = {
  preprocess: "理解与路由",
  rewrite: "上下文改写",
  route: "意图路由",
  align_entities: "实体对齐",
  generate_cypher: "生成 Cypher",
  check_cypher: "Cypher 校验",
  query_kg: "图谱检索",
  kg_retrieve: "图谱检索",
  hyde_translate: "HyDE 转译",
  hyde_recall_model: "向量初筛",
  model_retrieve: "向量初筛",
  rerank_models: "几何重排",
  cad_render: "OCC 渲染",
  render_model: "OCC 渲染",
  generate_answer: "专业讲解",
  direct_reply: "直接回复",
};

function createEmptyConversation(): Conversation {
  return {
    id: `conv-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
    title: "新对话",
    updatedAt: Date.now(),
    messages: [],
    activeModel: null,
    matchedModels: [],
    kgSubgraph: { nodes: [], edges: [] },
    renderedCache: {},
  };
}

function formatRelativeTime(ts: number): string {
  const diffMin = Math.floor((Date.now() - ts) / 60000);
  if (diffMin < 1) return "刚刚";
  if (diffMin < 60) return `${diffMin}m`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h`;
  return `${Math.floor(diffHr / 24)}d`;
}

function loadInitialConversations(): Conversation[] {
  try {
    const raw = localStorage.getItem(STORAGE_CONVS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Conversation[];
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    }
  } catch {
    // 忽略损坏的本地缓存
  }
  return [createEmptyConversation()];
}

function loadInitialSettings(): { apiBase: string; defaultTopK: number } {
  try {
    const raw = localStorage.getItem(STORAGE_SETTINGS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      return {
        apiBase: typeof parsed.apiBase === "string" && parsed.apiBase ? parsed.apiBase : DEFAULT_API_BASE,
        defaultTopK: typeof parsed.defaultTopK === "number" ? parsed.defaultTopK : 3,
      };
    }
  } catch {
    // 使用默认值
  }
  return { apiBase: DEFAULT_API_BASE, defaultTopK: 3 };
}

/** 极简几何线条 Logo（无彩色 Emoji） */
function BrandMark({ size = 20 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" className="shrink-0">
      <path
        d="M12 3L20.5 7.8V16.2L12 21L3.5 16.2V7.8L12 3Z"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinejoin="round"
      />
      <path d="M12 12L20.5 7.8M12 12L3.5 7.8M12 12V21" stroke="currentColor" strokeWidth="1.4" opacity="0.7" />
    </svg>
  );
}

/** 思考与检索过程折叠卡片（展示 HyDE 转译、几何结构重排等实时轨迹） */
function ThoughtTrace({ steps, streaming }: { steps: StepEvent[]; streaming?: boolean }) {
  const [open, setOpen] = useState(Boolean(streaming));

  useEffect(() => {
    if (streaming) setOpen(true);
  }, [streaming]);

  if (steps.length === 0) return null;

  return (
    <div className="mb-3 rounded-lg border border-[#1f242d] bg-[#12151c]">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between px-3 py-2 text-xs text-[#9aa4b2] transition-colors hover:text-[#e6edf3]"
      >
        <span className="inline-flex items-center gap-2">
          {streaming ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin text-[#60a5fa]" />
          ) : open ? (
            <ChevronDown className="h-3.5 w-3.5" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" />
          )}
          <span>{streaming ? "正在检索与推理..." : `思考与检索过程（共 ${steps.length} 步）`}</span>
        </span>
        <span className="text-[11px] text-[#6e7681]">{open ? "收起" : "展开"}</span>
      </button>

      {open && (
        <div className="space-y-1.5 border-t border-[#1c212b] px-3 py-2.5 text-xs">
          {steps.map((s, idx) => (
            <div key={idx} className="flex items-start gap-2.5 leading-relaxed">
              <span className="mt-0.5 shrink-0 rounded bg-[#1a1f29] px-1.5 py-0.5 font-mono text-[10px] text-[#7ea6e0]">
                {STEP_LABELS[s.step] ?? s.step}
              </span>
              <span className="text-[#a5b0be] whitespace-pre-wrap break-words">{s.msg}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/** 对话内联 3D 模型卡片（最新一轮默认展开，历史轮次默认收起以保护 WebGL 上下文） */
function InlineModelCard({
  model,
  apiBase,
  defaultExpanded,
  hasGraph,
  onExpandInspector,
  onOpenGraph,
}: {
  model: CADModelItem;
  apiBase: string;
  defaultExpanded: boolean;
  hasGraph: boolean;
  onExpandInspector: () => void;
  onOpenGraph: () => void;
}) {
  const [expanded, setExpanded] = useState(defaultExpanded);

  return (
    <div className="mt-3.5 overflow-hidden rounded-xl border border-[#222731] bg-[#12161e]">
      <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="inline-flex items-center gap-2 text-xs text-[#e6edf3] hover:text-white"
        >
          {expanded ? <ChevronDown className="h-3.5 w-3.5 text-[#8b949e]" /> : <ChevronRight className="h-3.5 w-3.5 text-[#8b949e]" />}
          <Box className="h-3.5 w-3.5 text-[#60a5fa]" />
          <span className="font-medium">关联 3D 模型</span>
          <span className="rounded bg-[#1a202c] px-1.5 py-0.5 font-mono text-[11px] text-[#cbd5e1]">
            {model.model_id}
          </span>
          {typeof model.score === "number" && (
            <span className="text-[11px] text-[#7d8590]">相似度 {model.score.toFixed(4)}</span>
          )}
        </button>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onExpandInspector}
            className="inline-flex items-center gap-1 rounded-md border border-[#262d3a] bg-[#181d27] px-2 py-1 text-[11px] text-[#cbd5e1] transition-colors hover:border-[#3b82f6] hover:text-white"
          >
            <Maximize2 className="h-3 w-3" />
            <span>右侧放大 / 多图</span>
          </button>
          {hasGraph && (
            <button
              type="button"
              onClick={onOpenGraph}
              className="inline-flex items-center gap-1 rounded-md border border-[#262d3a] bg-[#181d27] px-2 py-1 text-[11px] text-[#cbd5e1] transition-colors hover:border-[#3b82f6] hover:text-white"
            >
              <Network className="h-3 w-3" />
              <span>知识图谱</span>
            </button>
          )}
        </div>
      </div>

      {expanded && (
        <div className="border-t border-[#1e232d] p-2.5">
          <ModelViewer3D
            glbUrl={model.glb_url}
            apiBase={apiBase}
            height={260}
            fallbackText={model.reason || "该模型暂未生成 GLB 预览，可点击右上角在右侧面板重试渲染"}
          />
        </div>
      )}
    </div>
  );
}

export default function App() {
  const initialSettings = useMemo(() => loadInitialSettings(), []);
  const [apiBase, setApiBase] = useState(initialSettings.apiBase);
  const [topK, setTopK] = useState(initialSettings.defaultTopK);
  const [health, setHealth] = useState<HealthInfo | null>(null);

  const [conversations, setConversations] = useState<Conversation[]>(() => loadInitialConversations());
  const [activeId, setActiveId] = useState<string>(() => loadInitialConversations()[0].id);

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("model");
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingSteps, setStreamingSteps] = useState<StepEvent[]>([]);
  const [streamingText, setStreamingText] = useState("");
  const [renderingIds, setRenderingIds] = useState<Set<string>>(new Set());

  const abortRef = useRef<AbortController | null>(null);
  const scrollBottomRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const activeConv = useMemo(
    () => conversations.find((c) => c.id === activeId) ?? conversations[0],
    [conversations, activeId]
  );

  // 确保 activeId 始终指向存在的会话
  useEffect(() => {
    if (!conversations.some((c) => c.id === activeId) && conversations.length > 0) {
      setActiveId(conversations[0].id);
    }
  }, [conversations, activeId]);

  // 持久化会话与配置到 localStorage
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_CONVS_KEY, JSON.stringify(conversations));
    } catch {
      // 存储配额溢出时静默忽略
    }
  }, [conversations]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_SETTINGS_KEY, JSON.stringify({ apiBase, defaultTopK: topK }));
    } catch {
      // 静默忽略
    }
  }, [apiBase, topK]);

  // 启动与修改后端地址时探测 /health
  const refreshHealth = async (url = apiBase) => {
    const info = await checkHealth(url);
    setHealth(info);
  };

  useEffect(() => {
    void refreshHealth(apiBase);
  }, [apiBase]);

  // 自动滚到底部
  useEffect(() => {
    scrollBottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeConv.messages.length, streamingText, streamingSteps.length]);

  // 自动撑高输入框
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [input]);

  const updateConversation = (convId: string, updater: (c: Conversation) => Conversation) => {
    setConversations((prev) => prev.map((c) => (c.id === convId ? updater(c) : c)));
  };

  const handleNewConversation = () => {
    if (isStreaming) abortRef.current?.abort();
    const conv = createEmptyConversation();
    setConversations((prev) => [conv, ...prev]);
    setActiveId(conv.id);
    setInput("");
  };

  const handleDeleteConversation = (convId: string) => {
    setConversations((prev) => {
      const next = prev.filter((c) => c.id !== convId);
      if (next.length === 0) {
        const fresh = createEmptyConversation();
        setActiveId(fresh.id);
        return [fresh];
      }
      if (convId === activeId) setActiveId(next[0].id);
      return next;
    });
  };

  /** 批量或单个触发 OCC 渲染并写入当前会话缓存 */
  const handleRenderModels = async (models: CADModelItem[]) => {
    const convId = activeConv.id;
    const toRender = models.filter((m) => !activeConv.renderedCache[m.model_id]?.glb_url && !m.glb_url);
    if (toRender.length === 0) return;

    setRenderingIds((prev) => {
      const next = new Set(prev);
      toRender.forEach((m) => next.add(m.model_id));
      return next;
    });

    await Promise.all(
      toRender.map(async (m) => {
        const result = await renderCadModel(apiBase, m);
        updateConversation(convId, (c) => ({
          ...c,
          renderedCache: { ...c.renderedCache, [m.model_id]: result },
          activeModel: c.activeModel?.model_id === m.model_id ? { ...c.activeModel, ...result } : c.activeModel,
        }));
        setRenderingIds((prev) => {
          const next = new Set(prev);
          next.delete(m.model_id);
          return next;
        });
      })
    );
  };

  const handleSelectModel = (model: CADModelItem) => {
    const cached = activeConv.renderedCache[model.model_id];
    const resolved = cached ? { ...model, ...cached } : model;
    updateConversation(activeConv.id, (c) => ({ ...c, activeModel: resolved }));
    if (!resolved.glb_url) {
      void handleRenderModels([resolved]);
    }
  };

  const handleSend = async (overrideText?: string) => {
    const prompt = (overrideText ?? input).trim();
    if (!prompt || isStreaming) return;

    const convId = activeConv.id;
    const userMsg: ChatMessage = {
      id: `msg-${Date.now()}-u`,
      role: "user",
      content: prompt,
      createdAt: Date.now(),
    };

    updateConversation(convId, (c) => ({
      ...c,
      title: c.messages.length === 0 ? prompt.slice(0, 22) + (prompt.length > 22 ? "..." : "") : c.title,
      updatedAt: Date.now(),
      messages: [...c.messages, userMsg],
    }));

    setInput("");
    setIsStreaming(true);
    setStreamingSteps([]);
    setStreamingText("");

    const controller = new AbortController();
    abortRef.current = controller;

    const collectedSteps: StepEvent[] = [];
    let collectedText = "";
    type FinalPayload = {
      selectedModel: CADModelItem | null;
      matchedModels: CADModelItem[];
      kgSubgraph: Conversation["kgSubgraph"];
      finalAnswer: string;
    };
    let finalPayload: FinalPayload | null = null;

    try {
      await streamChat(
        apiBase,
        { input: prompt, thread_id: convId, top_k: topK },
        {
          onStep: (step) => {
            collectedSteps.push(step);
            setStreamingSteps([...collectedSteps]);
          },
          onToken: (text) => {
            collectedText += text;
            setStreamingText(collectedText);
          },
          onResult: (payload) => {
            finalPayload = {
              selectedModel: payload.selected_model,
              matchedModels: payload.matched_models ?? [],
              kgSubgraph: payload.kg_subgraph ?? { nodes: [], edges: [] },
              finalAnswer: payload.final_answer || collectedText,
            };
          },
          onError: (msg) => {
            collectedText += `\n\n> 后端处理异常：${msg}`;
            setStreamingText(collectedText);
          },
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        collectedText += `\n\n> 请求失败：无法连接至 ${apiBase}（${String(err)}）`;
      } else if (!collectedText) {
        collectedText = "_已手动停止本次生成。_";
      }
    } finally {
      const resolved = finalPayload as FinalPayload | null;
      const answerText = resolved?.finalAnswer || collectedText || "（未返回有效内容）";
      const selectedModel = resolved?.selectedModel ?? null;
      const matchedModels = resolved?.matchedModels ?? [];
      const kgSubgraph = resolved?.kgSubgraph ?? { nodes: [], edges: [] };

      const assistantMsg: ChatMessage = {
        id: `msg-${Date.now()}-a`,
        role: "assistant",
        content: answerText,
        steps: collectedSteps,
        selectedModel,
        matchedModels,
        kgSubgraph,
        createdAt: Date.now(),
      };

      updateConversation(convId, (c) => {
        const nextCache = { ...c.renderedCache };
        if (selectedModel?.model_id) {
          nextCache[selectedModel.model_id] = selectedModel;
        }
        return {
          ...c,
          updatedAt: Date.now(),
          messages: [...c.messages, assistantMsg],
          activeModel: selectedModel ?? c.activeModel,
          matchedModels: matchedModels.length > 0 ? matchedModels : c.matchedModels,
          kgSubgraph: kgSubgraph.nodes.length > 0 ? kgSubgraph : c.kgSubgraph,
          renderedCache: nextCache,
        };
      });

      setIsStreaming(false);
      setStreamingSteps([]);
      setStreamingText("");
      abortRef.current = null;
    }
  };

  // 找到最新一条包含 3D 模型的助手消息 ID，仅默认展开这一条的内联 3D 画布
  const latestModelMsgId = useMemo(() => {
    for (let i = activeConv.messages.length - 1; i >= 0; i--) {
      if (activeConv.messages[i].selectedModel) return activeConv.messages[i].id;
    }
    return null;
  }, [activeConv.messages]);

  const openInspectorForMessage = (msg: ChatMessage, tab: InspectorTab) => {
    updateConversation(activeConv.id, (c) => ({
      ...c,
      activeModel: msg.selectedModel ?? c.activeModel,
      matchedModels: msg.matchedModels && msg.matchedModels.length > 0 ? msg.matchedModels : c.matchedModels,
      kgSubgraph: msg.kgSubgraph && msg.kgSubgraph.nodes.length > 0 ? msg.kgSubgraph : c.kgSubgraph,
    }));
    setInspectorTab(tab);
    setInspectorOpen(true);
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#0d0f13] text-[#e6edf3]">
      {/* 左侧边栏（Antigravity 深色极简会话栏） */}
      {sidebarOpen && (
        <aside className="flex h-full w-[256px] shrink-0 flex-col border-r border-[#1c2028] bg-[#111318]">
          <div className="flex h-11 items-center justify-between px-3">
            <div className="flex items-center gap-2 text-sm font-medium tracking-tight text-[#f1f5f9]">
              <BrandMark size={18} />
              <span>EduCAD</span>
            </div>
            <button
              type="button"
              onClick={() => setSidebarOpen(false)}
              title="收起侧边栏"
              className="rounded-md p-1.5 text-[#7d8590] transition-colors hover:bg-[#1a1f28] hover:text-[#e6edf3]"
            >
              <PanelLeft className="h-4 w-4" />
            </button>
          </div>

          {/* 新建对话按钮 */}
          <div className="px-2.5 pt-1 pb-3">
            <button
              type="button"
              onClick={handleNewConversation}
              className="flex w-full items-center gap-2 rounded-lg border border-[#242934] bg-[#191d25] px-3 py-2 text-xs font-medium text-[#e6edf3] transition-colors hover:border-[#323a49] hover:bg-[#202530]"
            >
              <Plus className="h-3.5 w-3.5 text-[#9aa4b2]" />
              <span>New Conversation</span>
            </button>
          </div>

          {/* 历史会话列表 */}
          <div className="px-3 pb-1.5 text-[11px] font-medium text-[#6e7681]">Conversations</div>
          <div className="flex-1 space-y-0.5 overflow-y-auto px-2">
            {conversations.map((conv) => {
              const isActive = conv.id === activeConv.id;
              return (
                <div
                  key={conv.id}
                  onClick={() => setActiveId(conv.id)}
                  className={`group flex cursor-pointer items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-xs transition-colors ${
                    isActive
                      ? "bg-[#191e27] text-[#f3f6fa]"
                      : "text-[#9aa4b2] hover:bg-[#161a22] hover:text-[#dbe2ea]"
                  }`}
                >
                  <span className="truncate">{conv.title}</span>
                  <div className="flex shrink-0 items-center gap-1.5">
                    {isActive ? (
                      <span className="h-1.5 w-1.5 rounded-full bg-[#3b82f6]" />
                    ) : (
                      <span className="text-[10px] text-[#616975] group-hover:hidden">
                        {formatRelativeTime(conv.updatedAt)}
                      </span>
                    )}
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleDeleteConversation(conv.id);
                      }}
                      title="删除对话"
                      className="hidden rounded p-0.5 text-[#6e7681] hover:bg-[#252c38] hover:text-[#f87171] group-hover:inline-flex"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>

          {/* 底部 Settings 入口 + 后端状态点 */}
          <div className="border-t border-[#1c2028] p-2">
            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              className="flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-xs text-[#9aa4b2] transition-colors hover:bg-[#181c24] hover:text-[#f1f5f9]"
            >
              <span className="inline-flex items-center gap-2">
                <Settings className="h-3.5 w-3.5" />
                <span>Settings</span>
              </span>
              <span className="inline-flex items-center gap-1.5 text-[10px] text-[#7d8590]">
                <span className={`h-1.5 w-1.5 rounded-full ${health ? "bg-[#10b981]" : "bg-[#ef4444]"}`} />
                <span>{health ? health.llm_model : "离线"}</span>
              </span>
            </button>
          </div>
        </aside>
      )}

      {/* 中间主对话区 */}
      <main className="flex min-w-0 flex-1 flex-col bg-[#0d0f13]">
        {/* 极简顶栏 */}
        <header className="flex h-11 shrink-0 items-center justify-between border-b border-[#191d24] px-4">
          <div className="flex min-w-0 items-center gap-2.5">
            {!sidebarOpen && (
              <button
                type="button"
                onClick={() => setSidebarOpen(true)}
                title="展开侧边栏"
                className="rounded-md p-1.5 text-[#8b949e] transition-colors hover:bg-[#181c24] hover:text-[#f1f5f9]"
              >
                <PanelLeft className="h-4 w-4" />
              </button>
            )}
            <span className="truncate text-xs font-medium text-[#cbd5e1]">{activeConv.title}</span>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setInspectorTab("model");
                setInspectorOpen((v) => !v);
              }}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs transition-colors ${
                inspectorOpen
                  ? "border-[#323c4e] bg-[#1b212d] text-[#f1f5f9]"
                  : "border-[#222731] bg-[#14171f] text-[#9aa4b2] hover:border-[#303746] hover:text-[#e6edf3]"
              }`}
            >
              <PanelRight className="h-3.5 w-3.5" />
              <span>模型与图谱</span>
              {(activeConv.matchedModels.length > 0 || activeConv.kgSubgraph.nodes.length > 0) && (
                <span className="rounded bg-[#222938] px-1 text-[10px] text-[#93c5fd]">
                  {activeConv.matchedModels.length}/{activeConv.kgSubgraph.nodes.length}
                </span>
              )}
            </button>
          </div>
        </header>

        {/* 消息滚动流 / 欢迎空状态 */}
        <div className="flex-1 overflow-y-auto px-5">
          {activeConv.messages.length === 0 && !isStreaming ? (
            <div className="mx-auto flex h-full max-w-[660px] flex-col items-center justify-center pb-12">
              <div className="mb-4 text-[#4b5563]">
                <BrandMark size={38} />
              </div>
              <h1 className="text-2xl font-medium tracking-tight text-[#f1f5f9]">
                EduCAD-Agent
              </h1>
              <p className="mt-1.5 text-sm text-[#7d8590]">
                工程图学知识图谱与三维 CAD 智能助教
              </p>

              <div className="mt-8 w-full max-w-[520px] space-y-1.5">
                {QUICK_PROMPTS.map((item) => {
                  const Icon = item.icon;
                  return (
                    <button
                      key={item.text}
                      type="button"
                      onClick={() => void handleSend(item.text)}
                      className="flex w-full items-center gap-3 rounded-lg px-3.5 py-2.5 text-left text-[13px] text-[#b8c4d4] transition-colors hover:bg-[#151921] hover:text-[#f8fafc]"
                    >
                      <Icon className="h-4 w-4 shrink-0 text-[#6e7681]" />
                      <span>{item.text}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ) : (
            <div className="mx-auto max-w-[760px] space-y-6 py-6">
              {activeConv.messages.map((msg) => {
                if (msg.role === "user") {
                  return (
                    <div key={msg.id} className="flex justify-end">
                      <div className="max-w-[82%] rounded-2xl border border-[#232833] bg-[#161a22] px-4 py-2.5 text-[14px] leading-relaxed text-[#f1f5f9] whitespace-pre-wrap">
                        {msg.content}
                      </div>
                    </div>
                  );
                }

                const resolvedInlineModel = msg.selectedModel
                  ? { ...msg.selectedModel, ...(activeConv.renderedCache[msg.selectedModel.model_id] ?? {}) }
                  : null;

                return (
                  <div key={msg.id} className="min-w-0">
                    {msg.steps && msg.steps.length > 0 && <ThoughtTrace steps={msg.steps} />}
                    <MarkdownMessage content={msg.content} />
                    {resolvedInlineModel && (
                      <InlineModelCard
                        model={resolvedInlineModel}
                        apiBase={apiBase}
                        defaultExpanded={msg.id === latestModelMsgId}
                        hasGraph={Boolean(msg.kgSubgraph && msg.kgSubgraph.nodes.length > 0)}
                        onExpandInspector={() => openInspectorForMessage(msg, "model")}
                        onOpenGraph={() => openInspectorForMessage(msg, "graph")}
                      />
                    )}
                  </div>
                );
              })}

              {/* 正在流式输出的实时轨迹与文本 */}
              {isStreaming && (
                <div className="min-w-0">
                  <ThoughtTrace steps={streamingSteps} streaming />
                  {streamingText ? (
                    <MarkdownMessage content={`${streamingText} ▍`} />
                  ) : (
                    <div className="flex items-center gap-2 text-xs text-[#6e7681]">
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      <span>等待智能体响应...</span>
                    </div>
                  )}
                </div>
              )}

              <div ref={scrollBottomRef} />
            </div>
          )}
        </div>

        {/* 底部 Antigravity 悬浮圆角输入胶囊 */}
        <div className="shrink-0 px-5 pt-2 pb-4">
          <div className="mx-auto max-w-[760px] rounded-2xl border border-[#252b36] bg-[#14171f] px-3.5 pt-3 pb-2.5 transition-colors focus-within:border-[#3b475c]">
            <textarea
              ref={textareaRef}
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void handleSend();
                }
              }}
              placeholder="输入工程图学问题，例如：什么是法兰盘？Enter 发送，Shift + Enter 换行"
              className="w-full resize-none bg-transparent text-sm leading-relaxed text-[#f1f5f9] placeholder-[#646d7a] focus:outline-none"
            />

            <div className="mt-2 flex items-center justify-between pt-1">
              <div className="flex items-center gap-3 text-xs text-[#8b949e]">
                <label className="inline-flex items-center gap-1.5">
                  <span>召回</span>
                  <select
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                    className="rounded-md border border-[#262c38] bg-[#101319] px-1.5 py-0.5 text-xs text-[#dbe2ea] focus:border-[#3b82f6] focus:outline-none"
                  >
                    {[1, 2, 3, 4, 5].map((n) => (
                      <option key={n} value={n}>
                        Top-{n}
                      </option>
                    ))}
                  </select>
                </label>

                <span className="hidden items-center gap-1.5 text-[11px] text-[#6e7681] sm:inline-flex">
                  <span className={`h-1.5 w-1.5 rounded-full ${health ? "bg-[#10b981]" : "bg-[#ef4444]"}`} />
                  <span>{health ? `${health.llm_model} · 结构重排` : "后端未连接"}</span>
                </span>
              </div>

              {isStreaming ? (
                <button
                  type="button"
                  onClick={() => abortRef.current?.abort()}
                  title="停止生成"
                  className="inline-flex h-8 w-8 items-center justify-center rounded-full bg-[#e6edf3] text-[#0d0f13] transition-opacity hover:opacity-90"
                >
                  <Square className="h-3.5 w-3.5 fill-current" />
                </button>
              ) : (
                <button
                  type="button"
                  disabled={!input.trim()}
                  onClick={() => void handleSend()}
                  title="发送"
                  className="inline-flex h-8 w-8 items-center justify-center rounded-full bg-[#f1f5f9] text-[#0d0f13] transition-opacity hover:opacity-90 disabled:bg-[#232833] disabled:text-[#5b6370]"
                >
                  <ArrowUp className="h-4 w-4" />
                </button>
              )}
            </div>
          </div>
        </div>
      </main>

      {/* 右侧可折叠模型/知识图谱检查器 */}
      {inspectorOpen && (
        <InspectorPanel
          tab={inspectorTab}
          onTabChange={setInspectorTab}
          onClose={() => setInspectorOpen(false)}
          apiBase={apiBase}
          activeModel={activeConv.activeModel}
          matchedModels={activeConv.matchedModels}
          kgSubgraph={activeConv.kgSubgraph}
          renderedCache={activeConv.renderedCache}
          renderingIds={renderingIds}
          onSelectModel={handleSelectModel}
          onRenderModels={(models) => void handleRenderModels(models)}
        />
      )}

      {/* Settings 弹窗 */}
      {settingsOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-xs"
          onClick={() => setSettingsOpen(false)}
        >
          <div
            className="w-full max-w-[440px] rounded-2xl border border-[#242a35] bg-[#13161d] p-5 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between pb-3 border-b border-[#1f242d]">
              <h2 className="text-sm font-medium text-[#f1f5f9]">连接与检索设置</h2>
              <button
                type="button"
                onClick={() => setSettingsOpen(false)}
                className="rounded-md p-1 text-[#7d8590] hover:bg-[#1e232e] hover:text-[#e6edf3]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mt-4 space-y-4 text-xs">
              <div>
                <label className="mb-1.5 block text-[#9aa4b2]">FastAPI 后端地址</label>
                <div className="flex gap-2">
                  <input
                    type="text"
                    value={apiBase}
                    onChange={(e) => setApiBase(e.target.value)}
                    className="flex-1 rounded-lg border border-[#262c38] bg-[#0e1116] px-3 py-2 text-xs text-[#e6edf3] focus:border-[#3b82f6] focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => void refreshHealth(apiBase)}
                    className="inline-flex items-center gap-1 rounded-lg border border-[#262c38] bg-[#1a1f29] px-3 py-2 text-xs text-[#cbd5e1] hover:border-[#3b82f6]"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    <span>检测</span>
                  </button>
                </div>
              </div>

              <div className="rounded-lg border border-[#202530] bg-[#0f1218] p-3 text-[11px] text-[#9aa4b2]">
                {health ? (
                  <div className="space-y-1">
                    <div className="flex items-center gap-1.5 text-[#34d399]">
                      <span className="h-1.5 w-1.5 rounded-full bg-[#10b981]" />
                      <span>后端服务在线</span>
                    </div>
                    <div>LLM 模型：{health.llm_model}</div>
                    <div>Neo4j 项目：{health.neo4j_project}</div>
                    <div>OCC 渲染服务：{health.mclpm_url}</div>
                  </div>
                ) : (
                  <div className="flex items-center gap-1.5 text-[#f87171]">
                    <span className="h-1.5 w-1.5 rounded-full bg-[#ef4444]" />
                    <span>无法连接到 {apiBase}/health，请先启动 FastAPI 后端。</span>
                  </div>
                )}
              </div>

              <div className="flex items-center justify-between pt-2 border-t border-[#1f242d]">
                <button
                  type="button"
                  onClick={() => {
                    const fresh = createEmptyConversation();
                    setConversations([fresh]);
                    setActiveId(fresh.id);
                    setSettingsOpen(false);
                  }}
                  className="text-xs text-[#f87171] hover:underline"
                >
                  清空全部本地对话
                </button>
                <button
                  type="button"
                  onClick={() => setSettingsOpen(false)}
                  className="rounded-lg bg-[#e6edf3] px-3.5 py-1.5 text-xs font-medium text-[#0d0f13] hover:opacity-90"
                >
                  完成
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
