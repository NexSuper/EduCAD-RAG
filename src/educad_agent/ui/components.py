"""Streamlit 自定义可视化组件（Step 11）。

职责：
1. render_glb_viewer  ：嵌入 Google <model-viewer> 实现浏览器 360° 交互式 3D 模型预览；
2. render_kg_subgraph ：用 PyVis 按“类-物-理-法-图”5 类实体分色渲染局部关联知识图谱。
"""

from typing import Any

import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

# 5 类工程图学实体的配色与中文标签（与图谱 Schema 严格对应）
NODE_STYLES: dict[str, tuple[str, str]] = {
    "KnowledgeTopic": ("#4F46E5", "类·知识主题"),
    "GeometricEntity": ("#0284C7", "物·几何实体"),
    "ProjectionRule": ("#D97706", "理·投影规律"),
    "Method": ("#059669", "法·分析方法"),
    "DrawingElement": ("#DB2777", "图·图样要素"),
}


def render_glb_viewer(glb_full_url: str, height: int = 430) -> None:
    """渲染可交互 3D .glb 预览组件（支持鼠标拖拽旋转、滚轮缩放、自动缓慢旋转）。"""
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <script type="module" src="https://cdn.jsdelivr.net/npm/@google/model-viewer@3.5.0/dist/model-viewer.min.js"></script>
      <style>
        html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; font-family: sans-serif; }}
        model-viewer {{
          width: 100%;
          height: {height - 28}px;
          background: radial-gradient(circle at 50% 35%, #f8fafc 0%, #e2e8f0 100%);
          border-radius: 10px;
          border: 1px solid #cbd5e1;
        }}
        .hint {{
          text-align: center;
          font-size: 12px;
          color: #64748b;
          margin-top: 6px;
        }}
      </style>
    </head>
    <body>
      <model-viewer
        src="{glb_full_url}"
        alt="EduCAD 3D Model"
        camera-controls
        auto-rotate
        auto-rotate-delay="1500"
        shadow-intensity="0.8"
        exposure="1.05"
      ></model-viewer>
      <div class="hint">左键拖拽 360° 旋转 · 滚轮缩放 · 右键平移</div>
    </body>
    </html>
    """
    components.html(html, height=height, scrolling=False)


def render_kg_subgraph(kg_subgraph: dict[str, Any], height: int = 440) -> None:
    """使用 PyVis 交互式渲染本次问答触发的 Neo4j 局部知识子图。"""
    nodes = kg_subgraph.get("nodes") or []
    edges = kg_subgraph.get("edges") or []
    if not nodes:
        st.info("本轮对话未触发知识图谱子图（尝试提问工程图学概念，如“正投影法”“相贯线”“积聚性”）。")
        return

    # 顶部图例栏
    legend_items = " &nbsp; ".join(
        f"<span style='display:inline-block;width:10px;height:10px;border-radius:50%;"
        f"background:{color};margin-right:4px;'></span><span style='font-size:12px;'>{label}</span>"
        for color, label in NODE_STYLES.values()
    )
    st.markdown(legend_items, unsafe_allow_html=True)

    net = Network(height=f"{height}px", width="100%", bgcolor="#ffffff", font_color="#1e293b", directed=True)
    net.barnes_hut(gravity=-3500, central_gravity=0.35, spring_length=130, spring_strength=0.04)

    for node in nodes:
        name = node["name"]
        ntype = node.get("type", "GeometricEntity")
        color, cn_label = NODE_STYLES.get(ntype, ("#64748B", ntype))
        definition = node.get("definition") or "（暂无简短定义）"
        tooltip = f"【{cn_label}】{name}\n{definition}"
        net.add_node(name, label=name, title=tooltip, color=color, size=22)

    for edge in edges:
        src, dst = edge.get("source"), edge.get("target")
        if not src or not dst:
            continue
        rel = edge.get("relation", "")
        desc = edge.get("desc") or rel
        net.add_edge(src, dst, label=rel, title=desc, color="#94a3b8", arrows="to")

    html = net.generate_html()
    components.html(html, height=height + 16, scrolling=False)
