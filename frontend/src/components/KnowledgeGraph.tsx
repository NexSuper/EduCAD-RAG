/** 原生深色 Canvas 交互式局部知识图谱组件（基于 vis-network，点击节点展示教材原文定义） */

import { useEffect, useRef, useState } from "react";
import { Network } from "vis-network";
import type { KGNode, KGSubgraph } from "../types";

const NODE_STYLES: Record<string, { color: string; label: string }> = {
  KnowledgeTopic: { color: "#6366f1", label: "类 · 知识主题" },
  GeometricEntity: { color: "#38bdf8", label: "物 · 几何实体" },
  ProjectionRule: { color: "#f59e0b", label: "理 · 投影规律" },
  Method: { color: "#10b981", label: "法 · 分析方法" },
  DrawingElement: { color: "#ec4899", label: "图 · 图样要素" },
};

interface Props {
  subgraph: KGSubgraph;
}

export default function KnowledgeGraph({ subgraph }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [selectedNode, setSelectedNode] = useState<KGNode | null>(null);

  useEffect(() => {
    setSelectedNode(null);
    const el = containerRef.current;
    if (!el || !subgraph.nodes.length) return;

    const nodeMap = new Map<string, KGNode>();
    const visNodes = subgraph.nodes.map((n) => {
      nodeMap.set(n.name, n);
      const style = NODE_STYLES[n.type] ?? { color: "#94a3b8", label: n.type };
      return {
        id: n.name,
        label: n.name,
        color: {
          background: style.color,
          border: "#0d0f13",
          highlight: { background: style.color, border: "#f8fafc" },
        },
        font: { color: "#e6edf3", size: 12, face: "system-ui, sans-serif" },
        size: 16,
      };
    });

    const visEdges = subgraph.edges.map((e, idx) => ({
      id: `${e.source}-${e.relation}-${e.target}-${idx}`,
      from: e.source,
      to: e.target,
      label: e.relation,
      arrows: "to",
      color: { color: "#363f4e", highlight: "#60a5fa" },
      font: { color: "#7d8590", size: 9, strokeWidth: 0 },
      smooth: { enabled: true, type: "dynamic", roundness: 0.3 },
    }));

    const network = new Network(
      el,
      { nodes: visNodes, edges: visEdges },
      {
        physics: {
          barnesHut: {
            gravitationalConstant: -3200,
            centralGravity: 0.3,
            springLength: 120,
            springConstant: 0.04,
          },
          stabilization: { iterations: 120 },
        },
        interaction: { hover: true, tooltipDelay: 150 },
      }
    );

    network.on("click", (params) => {
      if (params.nodes.length > 0) {
        const hit = nodeMap.get(String(params.nodes[0])) ?? null;
        setSelectedNode(hit);
      } else {
        setSelectedNode(null);
      }
    });

    return () => {
      network.destroy();
    };
  }, [subgraph]);

  if (!subgraph.nodes.length) {
    return (
      <div className="flex h-72 items-center justify-center rounded-lg border border-dashed border-[#232832] bg-[#11141a] px-6 text-center text-xs text-[#6e7681]">
        提问工程图学概念后，本轮触发的 Neo4j 关联知识子图将在此呈现。
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col gap-3">
      {/* 极简 5 色圆点图例 */}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[11px] text-[#9aa4b2]">
        {Object.entries(NODE_STYLES).map(([k, v]) => (
          <span key={k} className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full" style={{ backgroundColor: v.color }} />
            {v.label}
          </span>
        ))}
      </div>

      {/* 原生 Canvas 图谱区 */}
      <div className="relative flex-1 min-h-[380px] overflow-hidden rounded-lg border border-[#232832] bg-[#0f1218]">
        <div ref={containerRef} className="h-full w-full" />
        <div className="pointer-events-none absolute right-2.5 bottom-2 rounded bg-[#161920]/85 px-2 py-0.5 text-[10px] text-[#7d8590]">
          {subgraph.nodes.length} 节点 · {subgraph.edges.length} 边（点击节点看定义）
        </div>
      </div>

      {/* 底部选中节点详情卡片 */}
      <div className="rounded-lg border border-[#232832] bg-[#131720] px-3 py-2.5 text-xs">
        {selectedNode ? (
          <>
            <div className="flex items-center gap-2 font-medium text-[#f1f5f9]">
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: (NODE_STYLES[selectedNode.type] ?? { color: "#94a3b8" }).color }}
              />
              <span>{selectedNode.name}</span>
              <span className="text-[11px] font-normal text-[#7d8590]">
                {(NODE_STYLES[selectedNode.type] ?? { label: selectedNode.type }).label}
              </span>
            </div>
            <p className="mt-1 leading-relaxed text-[#b8c4d4]">
              {selectedNode.definition || "教材原文中该节点暂无独立定义条目，请结合相连节点理解。"}
            </p>
          </>
        ) : (
          <span className="text-[#6e7681]">点击画布中的任意节点，在此查看教材原文定义与分类。</span>
        )}
      </div>
    </div>
  );
}
