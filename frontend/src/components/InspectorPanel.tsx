/** 右侧可折叠检查器面板：支持在「3D 模型（单图/多图对比 + Top-K 批量渲染）」与「局部知识图谱」间切换 */

import { useEffect, useState } from "react";
import {
  Box,
  ChevronDown,
  ChevronRight,
  Code2,
  FileText,
  LayoutGrid,
  Loader2,
  Network,
  Play,
  Square,
  X,
} from "lucide-react";
import { fetchModelJson } from "../api";
import type { CADModelItem, KGSubgraph } from "../types";
import KnowledgeGraph from "./KnowledgeGraph";
import ModelViewer3D from "./ModelViewer3D";

export type InspectorTab = "model" | "graph";

interface Props {
  tab: InspectorTab;
  onTabChange: (tab: InspectorTab) => void;
  onClose: () => void;
  apiBase: string;
  activeModel: CADModelItem | null;
  matchedModels: CADModelItem[];
  kgSubgraph: KGSubgraph;
  renderedCache: Record<string, CADModelItem>;
  renderingIds: Set<string>;
  onSelectModel: (model: CADModelItem) => void;
  onRenderModels: (models: CADModelItem[]) => void;
}

export default function InspectorPanel({
  tab,
  onTabChange,
  onClose,
  apiBase,
  activeModel,
  matchedModels,
  kgSubgraph,
  renderedCache,
  renderingIds,
  onSelectModel,
  onRenderModels,
}: Props) {
  const [viewMode, setViewMode] = useState<"single" | "grid">("single");
  const [batchCount, setBatchCount] = useState<number>(Math.min(3, Math.max(1, matchedModels.length)));
  const [showDesc, setShowDesc] = useState(false);
  const [showJson, setShowJson] = useState(false);
  const [jsonCache, setJsonCache] = useState<Record<string, string>>({});
  const [loadingJson, setLoadingJson] = useState(false);

  // 当候选列表数量变化时同步默认批量渲染个数
  useEffect(() => {
    if (matchedModels.length > 0) {
      setBatchCount((prev) => Math.min(Math.max(1, prev), matchedModels.length));
    }
  }, [matchedModels.length]);

  const resolveModel = (m: CADModelItem): CADModelItem => {
    const cached = renderedCache[m.model_id];
    return cached ? { ...m, ...cached } : m;
  };

  const currentModel = activeModel
    ? resolveModel(activeModel)
    : matchedModels[0]
      ? resolveModel(matchedModels[0])
      : null;

  const handleToggleJson = async () => {
    const next = !showJson;
    setShowJson(next);
    if (next && currentModel && !jsonCache[currentModel.model_id]) {
      setLoadingJson(true);
      const data = await fetchModelJson(apiBase, currentModel.json_rel_path);
      setJsonCache((prev) => ({
        ...prev,
        [currentModel.model_id]: data ? JSON.stringify(data, null, 2) : "// 无法读取该模型的 _lite.json",
      }));
      setLoadingJson(false);
    }
  };

  const handleBatchRender = () => {
    const targets = matchedModels.slice(0, batchCount);
    if (targets.length === 0) return;
    onRenderModels(targets);
    if (targets.length > 1) setViewMode("grid");
  };

  return (
    <aside className="flex h-full w-[440px] shrink-0 flex-col border-l border-[#1f242d] bg-[#101318]">
      {/* 顶部栏：分段切换 + 关闭按钮 */}
      <div className="flex h-11 shrink-0 items-center justify-between border-b border-[#1f242d] px-3">
        <div className="inline-flex rounded-lg border border-[#232832] bg-[#151921] p-0.5 text-xs">
          <button
            type="button"
            onClick={() => onTabChange("model")}
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 transition-colors ${
              tab === "model"
                ? "bg-[#232936] text-[#f1f5f9]"
                : "text-[#8b949e] hover:text-[#cbd5e1]"
            }`}
          >
            <Box className="h-3.5 w-3.5" />
            <span>三维模型</span>
            {matchedModels.length > 0 && (
              <span className="text-[10px] text-[#7d8590]">{matchedModels.length}</span>
            )}
          </button>
          <button
            type="button"
            onClick={() => onTabChange("graph")}
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 transition-colors ${
              tab === "graph"
                ? "bg-[#232936] text-[#f1f5f9]"
                : "text-[#8b949e] hover:text-[#cbd5e1]"
            }`}
          >
            <Network className="h-3.5 w-3.5" />
            <span>知识图谱</span>
            {kgSubgraph.nodes.length > 0 && (
              <span className="text-[10px] text-[#7d8590]">{kgSubgraph.nodes.length}</span>
            )}
          </button>
        </div>

        <button
          type="button"
          onClick={onClose}
          title="收起右侧面板"
          className="rounded-md p-1.5 text-[#8b949e] transition-colors hover:bg-[#1c212b] hover:text-[#e6edf3]"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* 内容主体 */}
      <div className="flex-1 overflow-y-auto p-3.5">
        {tab === "graph" ? (
          <KnowledgeGraph subgraph={kgSubgraph} />
        ) : matchedModels.length === 0 && !currentModel ? (
          <div className="flex h-72 flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-[#232832] bg-[#12161d] px-6 text-center text-xs text-[#6e7681]">
            <Box className="h-5 w-5 text-[#4b5563]" />
            <span>提问工程图学或零部件概念后，系统将自动召回并重排最匹配的 3D 模型。</span>
          </div>
        ) : (
          <div className="flex flex-col gap-3">
            {/* 工具栏：可选渲染 Top-K + 单图/网格切换 */}
            {matchedModels.length > 0 && (
              <div className="flex items-center justify-between gap-2 rounded-lg border border-[#222731] bg-[#141820] px-2.5 py-2">
                <div className="flex items-center gap-2 text-xs">
                  <span className="text-[#8b949e]">渲染前</span>
                  <select
                    value={batchCount}
                    onChange={(e) => setBatchCount(Number(e.target.value))}
                    className="rounded border border-[#2a313e] bg-[#0e1116] px-1.5 py-0.5 text-xs text-[#e6edf3] focus:border-[#3b82f6] focus:outline-none"
                  >
                    {matchedModels.map((_, i) => (
                      <option key={i + 1} value={i + 1}>
                        Top-{i + 1}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    onClick={handleBatchRender}
                    className="inline-flex items-center gap-1 rounded-md border border-[#2c3545] bg-[#1c2331] px-2 py-1 text-[11px] text-[#dbeafe] transition-colors hover:border-[#3b82f6] hover:bg-[#243045]"
                  >
                    <Play className="h-3 w-3" />
                    <span>批量渲染</span>
                  </button>
                </div>

                <div className="inline-flex rounded-md border border-[#232832] bg-[#0e1116] p-0.5">
                  <button
                    type="button"
                    onClick={() => setViewMode("single")}
                    title="单模型大图"
                    className={`rounded p-1 transition-colors ${
                      viewMode === "single"
                        ? "bg-[#232936] text-[#f1f5f9]"
                        : "text-[#6e7681] hover:text-[#cbd5e1]"
                    }`}
                  >
                    <Square className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setViewMode("grid")}
                    title="多模型网格对比"
                    className={`rounded p-1 transition-colors ${
                      viewMode === "grid"
                        ? "bg-[#232936] text-[#f1f5f9]"
                        : "text-[#6e7681] hover:text-[#cbd5e1]"
                    }`}
                  >
                    <LayoutGrid className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            )}

            {viewMode === "single" && currentModel ? (
              <>
                {/* 候选切换条 */}
                {matchedModels.length > 1 && (
                  <div className="flex flex-wrap gap-1.5">
                    {matchedModels.map((item, idx) => {
                      const isActive = item.model_id === currentModel.model_id;
                      const isRendering = renderingIds.has(item.model_id);
                      return (
                        <button
                          key={item.model_id}
                          type="button"
                          onClick={() => onSelectModel(item)}
                          className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] transition-colors ${
                            isActive
                              ? "border-[#3b82f6] bg-[#1b273a] text-[#f1f5f9]"
                              : "border-[#232832] bg-[#141820] text-[#9aa4b2] hover:border-[#343c4b] hover:text-[#e6edf3]"
                          }`}
                        >
                          <span>Top-{idx + 1}</span>
                          <span className="font-mono">{item.model_id}</span>
                          {isRendering && <Loader2 className="h-3 w-3 animate-spin text-[#60a5fa]" />}
                        </button>
                      );
                    })}
                  </div>
                )}

                {/* 当前模型元信息 */}
                <div className="flex items-center justify-between text-xs text-[#9aa4b2]">
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-[#f1f5f9]">{currentModel.model_id}</span>
                    {typeof currentModel.score === "number" && (
                      <span className="rounded bg-[#181d26] px-1.5 py-0.5 text-[11px] text-[#8b949e]">
                        相似度 {currentModel.score.toFixed(4)}
                      </span>
                    )}
                  </div>
                  {!currentModel.glb_url && !renderingIds.has(currentModel.model_id) && (
                    <button
                      type="button"
                      onClick={() => onRenderModels([currentModel])}
                      className="text-[11px] text-[#60a5fa] hover:underline"
                    >
                      立即渲染 3D
                    </button>
                  )}
                </div>

                {/* 大画布 3D 预览 */}
                <ModelViewer3D
                  glbUrl={currentModel.glb_url}
                  apiBase={apiBase}
                  height={320}
                  loading={renderingIds.has(currentModel.model_id)}
                  fallbackText={currentModel.reason || "点击「立即渲染 3D」生成三维交互预览"}
                  showHint
                />

                {/* 折叠区：英文建模步骤 */}
                <div className="rounded-lg border border-[#222731] bg-[#131720]">
                  <button
                    type="button"
                    onClick={() => setShowDesc((v) => !v)}
                    className="flex w-full items-center justify-between px-3 py-2 text-xs text-[#cbd5e1] hover:text-[#f8fafc]"
                  >
                    <span className="inline-flex items-center gap-1.5">
                      <FileText className="h-3.5 w-3.5 text-[#7d8590]" />
                      <span>建模步骤原文 (.txt)</span>
                    </span>
                    {showDesc ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                  </button>
                  {showDesc && (
                    <div className="max-h-48 overflow-y-auto border-t border-[#1f242d] px-3 py-2.5 text-[11px] leading-relaxed text-[#9aa4b2] whitespace-pre-wrap">
                      {currentModel.description || "暂无建模描述"}
                    </div>
                  )}
                </div>

                {/* 折叠区：_lite.json 参数树 */}
                <div className="rounded-lg border border-[#222731] bg-[#131720]">
                  <button
                    type="button"
                    onClick={handleToggleJson}
                    className="flex w-full items-center justify-between px-3 py-2 text-xs text-[#cbd5e1] hover:text-[#f8fafc]"
                  >
                    <span className="inline-flex items-center gap-1.5">
                      <Code2 className="h-3.5 w-3.5 text-[#7d8590]" />
                      <span>特征树 JSON (_lite.json)</span>
                    </span>
                    {showJson ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                  </button>
                  {showJson && (
                    <div className="max-h-56 overflow-auto border-t border-[#1f242d] bg-[#0d1016] p-3 font-mono text-[11px] text-[#9aa4b2]">
                      {loadingJson ? (
                        <span className="inline-flex items-center gap-1.5">
                          <Loader2 className="h-3 w-3 animate-spin" /> 读取中...
                        </span>
                      ) : (
                        <pre className="m-0 whitespace-pre">{jsonCache[currentModel.model_id] || ""}</pre>
                      )}
                    </div>
                  )}
                </div>
              </>
            ) : (
              /* 多模型 2 列网格对比视图 */
              <div className="grid grid-cols-2 gap-2.5">
                {matchedModels.slice(0, batchCount).map((raw, idx) => {
                  const m = resolveModel(raw);
                  const isLoading = renderingIds.has(m.model_id);
                  return (
                    <div
                      key={m.model_id}
                      className="flex flex-col gap-1.5 rounded-lg border border-[#222731] bg-[#131720] p-2"
                    >
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-mono text-[#e6edf3]">
                          #{idx + 1} {m.model_id}
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            onSelectModel(m);
                            setViewMode("single");
                          }}
                          className="text-[#60a5fa] hover:underline"
                        >
                          放大
                        </button>
                      </div>
                      <ModelViewer3D
                        glbUrl={m.glb_url}
                        apiBase={apiBase}
                        height={175}
                        loading={isLoading}
                        fallbackText="未渲染"
                      />
                      {!m.glb_url && !isLoading && (
                        <button
                          type="button"
                          onClick={() => onRenderModels([m])}
                          className="rounded border border-[#28303e] bg-[#181e28] py-1 text-[11px] text-[#cbd5e1] hover:border-[#3b82f6]"
                        >
                          渲染此模型
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
