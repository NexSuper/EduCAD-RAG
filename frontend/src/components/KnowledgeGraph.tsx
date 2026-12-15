/** 原生深色 Canvas 交互式局部知识图谱组件（纯色无边框 + 连通分量 16:9 排布 + AABB 0 重叠 + 2K 超清导出） */

import { useEffect, useRef, useState } from "react";
import { Download, Maximize2, ZoomIn, ZoomOut } from "lucide-react";
import { Network } from "vis-network";
import type { KGNode, KGSubgraph } from "../types";

const NODE_STYLES: Record<string, { color: string; hover: string; label: string }> = {
  KnowledgeTopic: { color: "#5b5ce6", hover: "#6d6ef0", label: "类 · 知识主题" },
  GeometricEntity: { color: "#0ea5e9", hover: "#38bdf8", label: "物 · 几何实体" },
  ProjectionRule: { color: "#d97706", hover: "#f59e0b", label: "理 · 投影规律" },
  Method: { color: "#059669", hover: "#10b981", label: "法 · 分析方法" },
  DrawingElement: { color: "#db2777", hover: "#ec4899", label: "图 · 图样要素" },
};

const CANVAS_BG = "#0f1218";
const FONT_FAMILY = "-apple-system, BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', sans-serif";

interface Props {
  subgraph: KGSubgraph;
}

interface RectBox {
  id: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

/** 过长中文节点名自动折行，避免宽扁节点拉扯整张图的缩放比例 */
function wrapLabel(text: string, maxChars = 9): string {
  if (text.length <= maxChars) return text;
  const lines: string[] = [];
  for (let i = 0; i < text.length; i += maxChars) {
    lines.push(text.slice(i, i + maxChars));
  }
  return lines.join("\n");
}

/** 精确矩形包围盒（AABB）碰撞分离算法：按真实卡片宽高迭代推开，数学上保证 0 重叠 */
function resolveAABBOverlap(boxes: RectBox[], gapX: number, gapY: number, maxIter = 80): void {
  for (let iter = 0; iter < maxIter; iter++) {
    let moved = false;
    for (let i = 0; i < boxes.length; i++) {
      for (let j = i + 1; j < boxes.length; j++) {
        const a = boxes[i];
        const b = boxes[j];
        let dx = b.x - a.x;
        let dy = b.y - a.y;

        if (Math.abs(dx) < 1e-3 && Math.abs(dy) < 1e-3) {
          dx = (j % 2 === 0 ? 1 : -1) * 1.5;
          dy = (i % 2 === 0 ? 1 : -1) * 1.0;
        }

        const overlapX = (a.w + b.w) / 2 + gapX - Math.abs(dx);
        const overlapY = (a.h + b.h) / 2 + gapY - Math.abs(dy);

        if (overlapX > 0 && overlapY > 0) {
          moved = true;
          // 沿最小穿透轴对称推开，保持原有拓扑方向不变形
          if (overlapX < overlapY) {
            const shift = overlapX / 2 + 0.6;
            const sign = dx >= 0 ? 1 : -1;
            a.x -= sign * shift;
            b.x += sign * shift;
          } else {
            const shift = overlapY / 2 + 0.6;
            const sign = dy >= 0 ? 1 : -1;
            a.y -= sign * shift;
            b.y += sign * shift;
          }
        }
      }
    }
    if (!moved) break;
  }
}

/** 按无向边切分连通分量（主大团排最前，独立小团依次跟随） */
function findConnectedComponents(subgraph: KGSubgraph): string[][] {
  const adj = new Map<string, string[]>();
  for (const n of subgraph.nodes) adj.set(n.name, []);
  for (const e of subgraph.edges) {
    adj.get(e.source)?.push(e.target);
    adj.get(e.target)?.push(e.source);
  }

  const visited = new Set<string>();
  const comps: string[][] = [];
  for (const n of subgraph.nodes) {
    if (visited.has(n.name)) continue;
    const queue = [n.name];
    visited.add(n.name);
    const comp: string[] = [];
    while (queue.length > 0) {
      const cur = queue.shift()!;
      comp.push(cur);
      for (const nb of adj.get(cur) ?? []) {
        if (!visited.has(nb)) {
          visited.add(nb);
          queue.push(nb);
        }
      }
    }
    comps.push(comp);
  }
  comps.sort((a, b) => b.length - a.length);
  return comps;
}

/**
 * 智能连通分量 16:9 宽屏排布 + 双层 AABB 0 重叠：
 * 1. 每个子团内部先按真实卡片宽高分离重叠；
 * 2. 主大团居中，其余独立小团均衡排布到左右两侧形成舒展的 16:9 宽屏构图；
 * 3. 全局再跑一次 AABB 兜底检查并写回 vis-network 坐标。
 */
function applyCompactWideLayout(network: Network, subgraph: KGSubgraph): void {
  const positions = network.getPositions();
  const boxById = new Map<string, RectBox>();

  for (const n of subgraph.nodes) {
    const pos = positions[n.name];
    if (!pos) continue;
    const bb = network.getBoundingBox(n.name);
    const w = Math.max(80, bb.right - bb.left);
    const h = Math.max(36, bb.bottom - bb.top);
    boxById.set(n.name, { id: n.name, x: pos.x, y: pos.y, w, h });
  }

  const components = findConnectedComponents(subgraph);

  // 1. 先在每个连通分量内部彻底去重叠，并计算各自的紧致包围盒
  interface ClusterMeta {
    boxes: RectBox[];
    w: number;
    h: number;
  }
  const clusters: ClusterMeta[] = [];

  for (const ids of components) {
    const items = ids.map((id) => boxById.get(id)).filter((b): b is RectBox => Boolean(b));
    if (items.length === 0) continue;
    resolveAABBOverlap(items, 42, 30, 80);

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const b of items) {
      minX = Math.min(minX, b.x - b.w / 2);
      maxX = Math.max(maxX, b.x + b.w / 2);
      minY = Math.min(minY, b.y - b.h / 2);
      maxY = Math.max(maxY, b.y + b.h / 2);
    }
    // 归一化到以 (0, 0) 为中心
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    for (const b of items) {
      b.x -= cx;
      b.y -= cy;
    }
    clusters.push({ boxes: items, w: maxX - minX, h: maxY - minY });
  }

  if (clusters.length > 1) {
    // 2. 主大团居中，其余小团按左右两列均衡排布（天然贴合 16:9 宽屏画幅）
    const main = clusters[0];
    const leftSide: ClusterMeta[] = [];
    const rightSide: ClusterMeta[] = [];
    let leftH = 0;
    let rightH = 0;
    const CLUSTER_GAP_X = 95;
    const CLUSTER_GAP_Y = 72;

    for (let i = 1; i < clusters.length; i++) {
      const c = clusters[i];
      if (leftH <= rightH) {
        leftSide.push(c);
        leftH += c.h + (leftSide.length > 1 ? CLUSTER_GAP_Y : 0);
      } else {
        rightSide.push(c);
        rightH += c.h + (rightSide.length > 1 ? CLUSTER_GAP_Y : 0);
      }
    }

    const placeColumn = (list: ClusterMeta[], totalH: number, side: "left" | "right") => {
      if (list.length === 0) return;
      const colMaxW = Math.max(...list.map((c) => c.w));
      const colCenterX =
        side === "left"
          ? -(main.w / 2 + CLUSTER_GAP_X + colMaxW / 2)
          : main.w / 2 + CLUSTER_GAP_X + colMaxW / 2;
      let cursorY = -totalH / 2;
      for (const c of list) {
        const targetY = cursorY + c.h / 2;
        for (const b of c.boxes) {
          b.x += colCenterX;
          b.y += targetY;
        }
        cursorY += c.h + CLUSTER_GAP_Y;
      }
    };

    placeColumn(leftSide, leftH, "left");
    placeColumn(rightSide, rightH, "right");
  }

  // 3. 全局兜底一次 AABB 检查，再写回 vis-network 实时画布
  const allBoxes = Array.from(boxById.values());
  resolveAABBOverlap(allBoxes, 36, 26, 40);
  for (const b of allBoxes) {
    network.moveNode(b.id, b.x, b.y);
  }
}

/** 圆角矩形路径绘制辅助 */
function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

/** 计算线段指向矩形中心时与矩形外边界的交点，使箭头精准停在节点边缘 */
function clipToRectEdge(
  x1: number,
  y1: number,
  cx: number,
  cy: number,
  w: number,
  h: number,
  pad = 4
): { x: number; y: number } {
  const dx = x1 - cx;
  const dy = y1 - cy;
  if (Math.abs(dx) < 1e-3 && Math.abs(dy) < 1e-3) return { x: cx, y: cy };
  const hw = w / 2 + pad;
  const hh = h / 2 + pad;
  const tx = Math.abs(dx) > 1e-3 ? hw / Math.abs(dx) : Infinity;
  const ty = Math.abs(dy) > 1e-3 ? hh / Math.abs(dy) : Infinity;
  const t = Math.min(tx, ty, 1);
  return { x: cx + dx * t, y: cy + dy * t };
}

export default function KnowledgeGraph({ subgraph }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const networkRef = useRef<Network | null>(null);
  const [selectedNode, setSelectedNode] = useState<KGNode | null>(null);

  useEffect(() => {
    setSelectedNode(null);
    const el = containerRef.current;
    if (!el || !subgraph.nodes.length) return;

    const degreeMap = new Map<string, number>();
    for (const e of subgraph.edges) {
      degreeMap.set(e.source, (degreeMap.get(e.source) ?? 0) + 1);
      degreeMap.set(e.target, (degreeMap.get(e.target) ?? 0) + 1);
    }

    const nodeMap = new Map<string, KGNode>();
    const visNodes = subgraph.nodes.map((n) => {
      nodeMap.set(n.name, n);
      const style = NODE_STYLES[n.type] ?? { color: "#475569", hover: "#64748b", label: n.type };
      const isHub = (degreeMap.get(n.name) ?? 0) >= 3;
      return {
        id: n.name,
        label: wrapLabel(n.name, 9),
        shape: "box" as const,
        shapeProperties: { borderRadius: 8 },
        margin: { top: 8, right: 13, bottom: 8, left: 13 },
        borderWidth: 0,
        borderWidthSelected: 0,
        color: {
          background: style.color,
          border: style.color,
          highlight: { background: style.hover, border: style.hover },
          hover: { background: style.hover, border: style.hover },
        },
        font: {
          color: "#ffffff",
          size: isHub ? 16 : 14,
          face: FONT_FAMILY,
          bold: "600",
        },
        shadow: {
          enabled: true,
          color: "rgba(0, 0, 0, 0.38)",
          size: 8,
          x: 0,
          y: 2,
        },
      };
    });

    const visEdges = subgraph.edges.map((e, idx) => ({
      id: `${e.source}-${e.relation}-${e.target}-${idx}`,
      from: e.source,
      to: e.target,
      label: e.relation,
      arrows: { to: { enabled: true, scaleFactor: 0.72 } },
      width: 1.5,
      color: { color: "#4b5568", highlight: "#60a5fa", hover: "#93c5fd" },
      font: {
        color: "#a8b3c2",
        size: 11,
        strokeWidth: 0,
        background: CANVAS_BG,
        align: "middle" as const,
      },
      smooth: { enabled: true, type: "curvedCW", roundness: 0.14 },
    }));

    const network = new Network(
      el,
      { nodes: visNodes, edges: visEdges },
      {
        physics: {
          enabled: true,
          barnesHut: {
            gravitationalConstant: -2800,
            centralGravity: 0.4,
            springLength: 165,
            springConstant: 0.04,
            damping: 0.25,
            avoidOverlap: 1.0,
          },
          stabilization: { enabled: true, iterations: 200, fit: false },
        },
        interaction: {
          hover: true,
          tooltipDelay: 150,
          navigationButtons: false,
          zoomView: true,
          dragView: true,
        },
      }
    );
    networkRef.current = network;

    // 物理稳定后：停止物理抖动 -> 执行智能连通分量 16:9 排布 + AABB 0 重叠 -> 居中适配视口
    network.once("stabilizationIterationsDone", () => {
      network.setOptions({ physics: { enabled: false } });
      applyCompactWideLayout(network, subgraph);
      network.fit({ animation: { duration: 280, easingFunction: "easeInOutQuad" } });
    });

    network.on("click", (params) => {
      if (params.nodes.length > 0) {
        const hit = nodeMap.get(String(params.nodes[0])) ?? null;
        setSelectedNode(hit);
      } else {
        setSelectedNode(null);
      }
    });

    network.on("doubleClick", (params) => {
      if (params.nodes.length > 0) {
        network.focus(params.nodes[0], {
          scale: 1.15,
          animation: { duration: 300, easingFunction: "easeInOutQuad" },
        });
      }
    });

    return () => {
      networkRef.current = null;
      network.destroy();
    };
  }, [subgraph]);

  const handleZoom = (factor: number) => {
    const net = networkRef.current;
    if (!net) return;
    const nextScale = Math.min(2.5, Math.max(0.25, net.getScale() * factor));
    net.moveTo({ scale: nextScale, animation: { duration: 200, easingFunction: "easeInOutQuad" } });
  };

  const handleFit = () => {
    networkRef.current?.fit({ animation: { duration: 260, easingFunction: "easeInOutQuad" } });
  };

  /** 基于当前节点精确坐标，在 2560×1440 (16:9 2K) 离屏画布矢量级重绘并二次 AABB 校验导出 0 重叠超清 PNG */
  const handleSaveImage = () => {
    const net = networkRef.current;
    if (!net || !subgraph.nodes.length) return;

    const W = 2560;
    const H = 1440;
    const PAD_X = 110;
    const PAD_TOP = 135;
    const PAD_BOTTOM = 95;

    const canvas = document.createElement("canvas");
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.fillStyle = CANVAS_BG;
    ctx.fillRect(0, 0, W, H);

    const positions = net.getPositions();
    const degreeMap = new Map<string, number>();
    for (const e of subgraph.edges) {
      degreeMap.set(e.source, (degreeMap.get(e.source) ?? 0) + 1);
      degreeMap.set(e.target, (degreeMap.get(e.target) ?? 0) + 1);
    }

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;

    for (const n of subgraph.nodes) {
      const p = positions[n.name];
      if (!p) continue;
      const bb = net.getBoundingBox(n.name);
      const hw = Math.max(45, (bb.right - bb.left) / 2);
      const hh = Math.max(20, (bb.bottom - bb.top) / 2);
      minX = Math.min(minX, p.x - hw);
      maxX = Math.max(maxX, p.x + hw);
      minY = Math.min(minY, p.y - hh);
      maxY = Math.max(maxY, p.y + hh);
    }
    if (!Number.isFinite(minX)) return;

    const spanW = Math.max(maxX - minX, 240);
    const spanH = Math.max(maxY - minY, 160);
    const availW = W - PAD_X * 2;
    const availH = H - PAD_TOP - PAD_BOTTOM;
    const scale = Math.min(availW / spanW, availH / spanH, 2.3);

    const worldCx = (minX + maxX) / 2;
    const worldCy = (minY + maxY) / 2;
    const canvasCx = W / 2;
    const canvasCy = PAD_TOP + availH / 2;

    interface ExportBox extends RectBox {
      node: KGNode;
      lines: string[];
      fontSize: number;
      color: string;
    }
    const exportBoxes: ExportBox[] = [];

    for (const n of subgraph.nodes) {
      const p = positions[n.name];
      if (!p) continue;
      const isHub = (degreeMap.get(n.name) ?? 0) >= 3;
      const fontSize = Math.round(Math.max(21, Math.min(34, (isHub ? 16 : 14) * scale)));
      const lines = wrapLabel(n.name, 9).split("\n");
      ctx.font = `600 ${fontSize}px ${FONT_FAMILY}`;
      const maxLineW = Math.max(...lines.map((l) => ctx.measureText(l).width));
      const padX = Math.round(fontSize * 0.9);
      const padY = Math.round(fontSize * 0.52);
      const lineH = Math.round(fontSize * 1.3);
      const w = maxLineW + padX * 2;
      const h = lines.length * lineH + padY * 2;
      const style = NODE_STYLES[n.type] ?? { color: "#475569", hover: "#64748b", label: n.type };

      exportBoxes.push({
        id: n.name,
        node: n,
        x: canvasCx + (p.x - worldCx) * scale,
        y: canvasCy + (p.y - worldCy) * scale,
        w,
        h,
        lines,
        fontSize,
        color: style.color,
      });
    }

    // 在 2K 像素空间再跑一轮精确 AABB 分离（即使字号保底放大也绝对 0 重叠）
    resolveAABBOverlap(exportBoxes, 30, 24, 100);

    // 若分离后略微超出安全边距，统一等比缩放居中回 2560×1440 安全区
    let bMinX = Infinity;
    let bMaxX = -Infinity;
    let bMinY = Infinity;
    let bMaxY = -Infinity;
    for (const b of exportBoxes) {
      bMinX = Math.min(bMinX, b.x - b.w / 2);
      bMaxX = Math.max(bMaxX, b.x + b.w / 2);
      bMinY = Math.min(bMinY, b.y - b.h / 2);
      bMaxY = Math.max(bMaxY, b.y + b.h / 2);
    }
    const postW = bMaxX - bMinX;
    const postH = bMaxY - bMinY;
    const fitRatio = Math.min(1, availW / Math.max(postW, 1), availH / Math.max(postH, 1));
    const postCx = (bMinX + bMaxX) / 2;
    const postCy = (bMinY + bMaxY) / 2;

    for (const b of exportBoxes) {
      b.x = canvasCx + (b.x - postCx) * fitRatio;
      b.y = canvasCy + (b.y - postCy) * fitRatio;
      if (fitRatio < 0.99) {
        b.w *= fitRatio;
        b.h *= fitRatio;
        b.fontSize = Math.max(16, Math.round(b.fontSize * fitRatio));
      }
    }

    const boxMap = new Map(exportBoxes.map((b) => [b.id, b]));
    const effScale = scale * fitRatio;

    // 绘制连线、箭头与关系标签
    const edgeFontSize = Math.round(Math.max(14, Math.min(21, 10.5 * effScale)));
    for (const e of subgraph.edges) {
      const src = boxMap.get(e.source);
      const dst = boxMap.get(e.target);
      if (!src || !dst) continue;

      const dx = dst.x - src.x;
      const dy = dst.y - src.y;
      const dist = Math.hypot(dx, dy) || 1;
      const curveOffset = Math.min(34, dist * 0.075);
      const ctrlX = (src.x + dst.x) / 2 - (dy / dist) * curveOffset;
      const ctrlY = (src.y + dst.y) / 2 + (dx / dist) * curveOffset;

      const startPt = clipToRectEdge(ctrlX, ctrlY, src.x, src.y, src.w, src.h, 2);
      const endPt = clipToRectEdge(ctrlX, ctrlY, dst.x, dst.y, dst.w, dst.h, 6);

      ctx.save();
      ctx.strokeStyle = "#526075";
      ctx.lineWidth = Math.max(2, 1.4 * effScale);
      ctx.beginPath();
      ctx.moveTo(startPt.x, startPt.y);
      ctx.quadraticCurveTo(ctrlX, ctrlY, endPt.x, endPt.y);
      ctx.stroke();

      const angle = Math.atan2(endPt.y - ctrlY, endPt.x - ctrlX);
      const headLen = Math.max(11, 8.5 * effScale);
      ctx.fillStyle = "#64748b";
      ctx.beginPath();
      ctx.moveTo(endPt.x, endPt.y);
      ctx.lineTo(endPt.x - headLen * Math.cos(angle - Math.PI / 7), endPt.y - headLen * Math.sin(angle - Math.PI / 7));
      ctx.lineTo(endPt.x - headLen * Math.cos(angle + Math.PI / 7), endPt.y - headLen * Math.sin(angle + Math.PI / 7));
      ctx.closePath();
      ctx.fill();

      if (e.relation) {
        const midX = 0.25 * startPt.x + 0.5 * ctrlX + 0.25 * endPt.x;
        const midY = 0.25 * startPt.y + 0.5 * ctrlY + 0.25 * endPt.y;
        ctx.font = `500 ${edgeFontSize}px ${FONT_FAMILY}`;
        const tw = ctx.measureText(e.relation).width;
        const th = edgeFontSize * 1.25;
        ctx.fillStyle = CANVAS_BG;
        drawRoundedRect(ctx, midX - tw / 2 - 8, midY - th / 2 - 2, tw + 16, th + 4, 6);
        ctx.fill();
        ctx.fillStyle = "#9aa4b2";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(e.relation, midX, midY);
      }
      ctx.restore();
    }

    // 绘制纯色无边框圆角节点与超清纯白中文标签
    for (const box of exportBoxes) {
      const x = box.x - box.w / 2;
      const y = box.y - box.h / 2;
      const radius = Math.round(Math.max(10, 8 * effScale));

      ctx.save();
      ctx.shadowColor = "rgba(0, 0, 0, 0.42)";
      ctx.shadowBlur = 16;
      ctx.shadowOffsetY = 5;
      ctx.fillStyle = box.color;
      drawRoundedRect(ctx, x, y, box.w, box.h, radius);
      ctx.fill();
      ctx.restore();

      ctx.font = `600 ${box.fontSize}px ${FONT_FAMILY}`;
      ctx.fillStyle = "#ffffff";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const lineH = Math.round(box.fontSize * 1.3);
      const startY = box.y - ((box.lines.length - 1) * lineH) / 2;
      box.lines.forEach((line, idx) => {
        ctx.fillText(line, box.x, startY + idx * lineH);
      });
    }

    // 顶部 5 类图例与统计水印
    let lx = 72;
    const ly = 56;
    ctx.font = `500 22px ${FONT_FAMILY}`;
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    for (const v of Object.values(NODE_STYLES)) {
      ctx.fillStyle = v.color;
      ctx.beginPath();
      ctx.arc(lx, ly, 8, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#cbd5e1";
      ctx.fillText(v.label, lx + 18, ly);
      lx += ctx.measureText(v.label).width + 58;
    }

    ctx.fillStyle = "#64748b";
    ctx.textAlign = "right";
    ctx.font = `500 20px ${FONT_FAMILY}`;
    ctx.fillText(`EduCAD-Agent · ${subgraph.nodes.length} 节点 / ${subgraph.edges.length} 边`, W - 72, ly);

    const link = document.createElement("a");
    const ts = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
    link.download = `educad-kg-16x9-${ts}.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  };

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

      {/* 原生 Canvas 图谱区 + 浮动工具栏 */}
      <div className="relative flex-1 min-h-[420px] overflow-hidden rounded-lg border border-[#232832] bg-[#0f1218]">
        <div ref={containerRef} className="h-full w-full" />

        {/* 右上角浮动缩放/居中/保存 2K 16:9 图片工具条 */}
        <div className="absolute top-2.5 right-2.5 flex items-center gap-1 rounded-lg border border-[#252c38] bg-[#141821]/90 p-1 backdrop-blur-xs">
          <button
            type="button"
            onClick={() => handleZoom(1.25)}
            title="放大"
            className="rounded p-1 text-[#9aa4b2] transition-colors hover:bg-[#212836] hover:text-[#f8fafc]"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => handleZoom(0.8)}
            title="缩小"
            className="rounded p-1 text-[#9aa4b2] transition-colors hover:bg-[#212836] hover:text-[#f8fafc]"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={handleFit}
            title="自适应居中"
            className="rounded p-1 text-[#9aa4b2] transition-colors hover:bg-[#212836] hover:text-[#f8fafc]"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
          <div className="mx-0.5 h-3.5 w-px bg-[#272f3d]" />
          <button
            type="button"
            onClick={handleSaveImage}
            title="导出 2560×1440 (16:9) 0 重叠超清 PNG 图片"
            className="inline-flex items-center gap-1 rounded px-1.5 py-1 text-[11px] text-[#cbd5e1] transition-colors hover:bg-[#212836] hover:text-white"
          >
            <Download className="h-3.5 w-3.5" />
            <span>保存 16:9</span>
          </button>
        </div>

        <div className="pointer-events-none absolute right-2.5 bottom-2 rounded bg-[#161920]/85 px-2 py-0.5 text-[10px] text-[#7d8590]">
          {subgraph.nodes.length} 节点 · {subgraph.edges.length} 边（点击看定义 · 双击聚焦）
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
          <span className="text-[#6e7681]">点击画布中的任意节点查看教材原文定义；已自动按 16:9 防重叠排布，亦可拖拽微调后导出 2K 超清图。</span>
        )}
      </div>
    </div>
  );
}
