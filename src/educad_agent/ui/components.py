"""Streamlit 极简深色系可视化组件（零 Emoji，仿 Antigravity 视觉风格）。

职责：
1. render_glb_viewer  ：嵌入 Google <model-viewer> 实现浏览器 360° 交互式 3D 模型预览（支持对话内嵌与右侧大图）；
2. render_kg_subgraph ：用 PyVis 按“类-物-理-法-图”5 类实体分色渲染深色系局部关联知识图谱。
"""

from typing import Any

import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

# 5 类工程图学实体的低饱和现代配色与标签
NODE_STYLES: dict[str, tuple[str, str]] = {
    "KnowledgeTopic": ("#6366F1", "类 · 知识主题"),
    "GeometricEntity": ("#38BDF8", "物 · 几何实体"),
    "ProjectionRule": ("#F59E0B", "理 · 投影规律"),
    "Method": ("#10B981", "法 · 分析方法"),
    "DrawingElement": ("#EC4899", "图 · 图样要素"),
}


def render_glb_viewer(glb_full_url: str, height: int = 360, show_hint: bool = True) -> None:
    """渲染深色极简风可交互 3D .glb 预览组件（支持拖拽旋转、滚轮缩放、右键平移）。"""
    viewer_h = height - 24 if show_hint else height
    hint_html = '<div class="hint">左键拖拽旋转 · 滚轮缩放 · 右键平移</div>' if show_hint else ""
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <script type="module" src="https://cdn.jsdelivr.net/npm/@google/model-viewer@3.5.0/dist/model-viewer.min.js"></script>
      <style>
        html, body {{
          margin: 0; padding: 0; width: 100%; height: 100%;
          overflow: hidden; background: transparent;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}
        model-viewer {{
          width: 100%;
          height: {viewer_h}px;
          background: radial-gradient(circle at 50% 35%, #1e2430 0%, #11141a 100%);
          border-radius: 10px;
          border: 1px solid #262c36;
          --poster-color: transparent;
        }}
        .hint {{
          text-align: center;
          font-size: 11px;
          color: #8b949e;
          margin-top: 5px;
          letter-spacing: 0.2px;
        }}
      </style>
    </head>
    <body>
      <model-viewer
        src="{glb_full_url}"
        alt="EduCAD 3D Model"
        camera-controls
        auto-rotate
        auto-rotate-delay="1800"
        shadow-intensity="0.6"
        exposure="1.15"
      ></model-viewer>
      {hint_html}
    </body>
    </html>
    """
    components.html(html, height=height, scrolling=False)


def render_kg_subgraph(kg_subgraph: dict[str, Any], height: int = 520) -> None:
    """使用 PyVis 交互式渲染深色系 Neo4j 局部知识子图（鼠标悬停节点显示教材定义）。"""
    nodes = kg_subgraph.get("nodes") or []
    edges = kg_subgraph.get("edges") or []
    if not nodes:
        st.caption("当前对话暂无关联知识子图。提问工程图学概念后将自动生成交互式子图。")
        return

    # 极简圆点图例栏
    legend_html = (
        "<div style='display:flex;flex-wrap:wrap;gap:12px;margin-bottom:8px;'>"
        + "".join(
            f"<span style='display:inline-flex;align-items:center;font-size:12px;color:#cbd5e1;'>"
            f"<span style='width:8px;height:8px;border-radius:50%;background:{color};margin-right:6px;'></span>"
            f"{label}</span>"
            for color, label in NODE_STYLES.values()
        )
        + "</div>"
    )
    st.markdown(legend_html, unsafe_allow_html=True)

    net = Network(
        height=f"{height}px",
        width="100%",
        bgcolor="#11141a",
        font_color="#e2e8f0",
        directed=True,
    )
    net.barnes_hut(gravity=-3600, central_gravity=0.35, spring_length=135, spring_strength=0.04)

    for node in nodes:
        name = node["name"]
        ntype = node.get("type", "GeometricEntity")
        color, cn_label = NODE_STYLES.get(ntype, ("#94A3B8", ntype))
        definition = node.get("definition") or "（暂无简短定义）"
        tooltip = f"【{cn_label}】{name}\n{definition}"
        net.add_node(name, label=name, title=tooltip, color=color, size=20)

    for edge in edges:
        src, dst = edge.get("source"), edge.get("target")
        if not src or not dst:
            continue
        rel = edge.get("relation", "")
        desc = edge.get("desc") or rel
        net.add_edge(src, dst, label=rel, title=desc, color="#475569", font={"color": "#94a3b8", "size": 10}, arrows="to")

    html = net.generate_html()
    # 给画布容器增加圆角与深色细边框，融入 Antigravity 视觉风格
    html = html.replace(
        "<body>",
        "<body style='margin:0;background:#11141a;border:1px solid #262c36;border-radius:10px;overflow:hidden;'>",
    )
    components.html(html, height=height + 6, scrolling=False)
