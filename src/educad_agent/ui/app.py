"""Streamlit 双栏 3D + 知识图谱交互主界面（Step 11）。

功能布局：
- 侧边栏：多用户 / 多会话 thread_id 切换与新建、后端 /health 状态监测；
- 左栏  ：多轮对话区 + 折叠思考/检索过程 + 逐字打字机流式回复；
- 右栏  ：3 个 Tab 实时展示 ① 3D 交互模型(.glb / 优雅降级) ② PyVis 局部知识图谱 ③ Top-3 候选模型切换。

启动方式（需先启动 FastAPI 8000 后端）：
    uv run streamlit run src/educad_agent/ui/app.py
"""

import json
import uuid
from typing import Any, Iterator

import httpx
import streamlit as st

from educad_agent.ui.components import render_glb_viewer, render_kg_subgraph

DEFAULT_API_BASE = "http://127.0.0.1:8000"
SAMPLE_QUESTIONS = [
    "什么是正投影法？它和斜投影法有什么区别？",
    "什么是相贯线？一般用什么方法求解？",
    "平行投影有哪些基本性质？哪种会让直线投影缩成一个点？",
]


def _init_session_state() -> None:
    if "api_base" not in st.session_state:
        st.session_state.api_base = DEFAULT_API_BASE
    if "sessions" not in st.session_state:
        first_id = "会话-1"
        st.session_state.sessions = {first_id: _empty_session()}
        st.session_state.current_thread = first_id
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _empty_session() -> dict[str, Any]:
    return {
        "messages": [],
        "kg_subgraph": {"nodes": [], "edges": []},
        "selected_model": None,
        "matched_models": [],
    }


def _check_backend_health(api_base: str) -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{api_base.rstrip('/')}/health", timeout=2.5)
        return resp.json() if resp.is_success else None
    except Exception:
        return None


def _stream_sse_chat(api_base: str, user_input: str, thread_id: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """流式消费 FastAPI /api/chat/stream，逐条产出 (event_name, data_dict)。"""
    url = f"{api_base.rstrip('/')}/api/chat/stream"
    with httpx.Client(timeout=180.0) as client:
        with client.stream("POST", url, json={"input": user_input, "thread_id": thread_id}) as resp:
            resp.raise_for_status()
            cur_event = "message"
            for line in resp.iter_lines():
                if line.startswith("event:"):
                    cur_event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    raw = line.split(":", 1)[1].strip()
                    if raw:
                        yield cur_event, json.loads(raw)


def _fetch_model_json(api_base: str, json_rel_path: str) -> dict[str, Any] | None:
    try:
        resp = httpx.get(
            f"{api_base.rstrip('/')}/api/models/json",
            params={"json_rel_path": json_rel_path},
            timeout=10.0,
        )
        return resp.json() if resp.is_success else None
    except Exception:
        return None


def _render_sidebar() -> None:
    with st.sidebar:
        st.title("📐 EduCAD-Agent")
        st.caption("工程图学知识图谱 + 3D 模型智能助教")

        api_base = st.text_input("FastAPI 后端地址", value=st.session_state.api_base)
        st.session_state.api_base = api_base.rstrip("/")

        health = _check_backend_health(st.session_state.api_base)
        if health:
            st.success(f"后端在线 · 模型 `{health.get('llm_model')}`")
        else:
            st.error("未连接到 FastAPI 后端")
            st.code("uv run uvicorn educad_agent.api.main:app --port 8000", language="powershell")

        st.divider()
        st.subheader("💬 多会话记忆管理")

        session_names = list(st.session_state.sessions.keys())
        selected = st.selectbox(
            "当前会话（独立 thread_id）",
            options=session_names,
            index=session_names.index(st.session_state.current_thread),
        )
        st.session_state.current_thread = selected

        c1, c2 = st.columns(2)
        if c1.button("➕ 新建会话", use_container_width=True):
            new_id = f"会话-{len(session_names) + 1}-{uuid.uuid4().hex[:4]}"
            st.session_state.sessions[new_id] = _empty_session()
            st.session_state.current_thread = new_id
            st.rerun()
        if c2.button("🧹 清空视图", use_container_width=True):
            st.session_state.sessions[selected] = _empty_session()
            st.rerun()


def _render_visual_panel(session: dict[str, Any]) -> None:
    api_base = st.session_state.api_base
    tab_3d, tab_kg, tab_top3 = st.tabs(["🧊 3D 模型预览", "🕸️ 局部知识图谱", "📦 Top-3 候选模型"])

    with tab_3d:
        sel = session.get("selected_model")
        if not sel:
            st.info("提问工程图学或三维造型问题后，系统会自动召回最匹配的 CAD 模型并在此展示。")
        else:
            st.markdown(f"**当前模型**：`{sel['model_id']}` &nbsp;|&nbsp; **匹配相似度**：`{sel.get('score', '-')}`")
            if sel.get("rendered") and sel.get("glb_url"):
                render_glb_viewer(f"{api_base}{sel['glb_url']}")
            else:
                st.warning(sel.get("reason") or "当前未启用 3D 实时渲染，已自动降级为建模步骤与 JSON 展示。")

            with st.expander("📄 查看英文分步建模描述", expanded=not bool(sel.get("rendered"))):
                st.text(sel.get("description", ""))

            with st.expander("🧩 查看轻量化建模脚本 (*_lite.json)", expanded=False):
                if st.button("加载 JSON 内容", key=f"load_json_{sel['model_id']}"):
                    raw_json = _fetch_model_json(api_base, sel["json_rel_path"])
                    if raw_json:
                        st.json(raw_json, expanded=1)
                    else:
                        st.error("加载模型 JSON 失败。")

    with tab_kg:
        sub = session.get("kg_subgraph") or {"nodes": [], "edges": []}
        nodes, edges = sub.get("nodes", []), sub.get("edges", [])
        if nodes:
            st.caption(f"本轮触发关联子图：**{len(nodes)}** 个节点 / **{len(edges)}** 条关系（鼠标悬停节点可看教材定义）")
        render_kg_subgraph(sub)

    with tab_top3:
        models = session.get("matched_models") or []
        if not models:
            st.info("暂无召回的候选模型。")
        else:
            for idx, m in enumerate(models, 1):
                with st.container(border=True):
                    st.markdown(f"**Top-{idx} · 模型 `{m['model_id']}`**（相似度：`{m.get('score', '-')}`）")
                    st.caption(m.get("description", "")[:220] + "...")
                    if st.button(f"切换并渲染 {m['model_id']}", key=f"switch_{idx}_{m['model_id']}"):
                        with st.spinner(f"正在准备模型 {m['model_id']} ..."):
                            resp = httpx.post(
                                f"{api_base}/api/models/render",
                                json={"model_id": m["model_id"], "json_rel_path": m["json_rel_path"]},
                                timeout=45.0,
                            )
                            render_info = resp.json() if resp.is_success else {"rendered": False, "reason": "渲染接口调用失败"}
                        session["selected_model"] = {**m, **render_info}
                        st.rerun()


def main() -> None:
    st.set_page_config(page_title="EduCAD-Agent 工程图学智能助教", page_icon="📐", layout="wide")
    _init_session_state()
    _render_sidebar()

    thread_id = st.session_state.current_thread
    session = st.session_state.sessions[thread_id]

    col_chat, col_visual = st.columns([1.15, 1.0], gap="large")

    with col_chat:
        st.subheader("🧑‍🏫 工程图学问答与讲解")

        # 空会话时提供 3 个快捷示例问题，方便开箱体验
        if not session["messages"]:
            st.caption("试试点击下面的示例问题，或在下方直接输入：")
            for q in SAMPLE_QUESTIONS:
                if st.button(q, use_container_width=True):
                    st.session_state.pending_prompt = q
                    st.rerun()

        # 渲染历史消息（含可折叠思考过程）
        for msg in session["messages"]:
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant" and msg.get("steps"):
                    with st.expander(f"🧠 思考与检索过程（共 {len(msg['steps'])} 步）", expanded=False):
                        for s in msg["steps"]:
                            st.markdown(f"- `{s.get('step', 'step')}`：{s.get('msg', '')}")
                st.markdown(msg["content"])

    with col_visual:
        st.subheader("🔎 三维模型与关联知识图谱")
        _render_visual_panel(session)

    # 底部输入框（或接收快捷示例按钮）
    prompt = st.chat_input("请输入工程图学问题，如：什么是相贯线？一般怎么求？")
    if not prompt and st.session_state.pending_prompt:
        prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if prompt:
        session["messages"].append({"role": "user", "content": prompt})
        with col_chat:
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                steps: list[dict[str, Any]] = []
                answer_buf = ""
                status_box = st.status("正在检索知识图谱与三维模型...", expanded=True)
                reply_placeholder = st.empty()

                try:
                    for ev, data in _stream_sse_chat(st.session_state.api_base, prompt, thread_id):
                        if ev == "step":
                            steps.append(data)
                            status_box.write(f"**`{data.get('step', 'step')}`**：{data.get('msg', '')}")
                        elif ev == "token":
                            answer_buf += data.get("text", "")
                            reply_placeholder.markdown(answer_buf + "▌")
                        elif ev == "result":
                            if not answer_buf:
                                answer_buf = data.get("final_answer", "")
                            session["kg_subgraph"] = data.get("kg_subgraph") or {"nodes": [], "edges": []}
                            session["selected_model"] = data.get("selected_model")
                            session["matched_models"] = data.get("matched_models") or []
                        elif ev == "error":
                            answer_buf = f"⚠️ {data.get('message', '后端返回未知错误')}"
                    status_box.update(label=f"思考与检索完成（共 {len(steps)} 步）", state="complete", expanded=False)
                except Exception as exc:
                    status_box.update(label="请求失败", state="error", expanded=True)
                    answer_buf = f"⚠️ 无法连接 FastAPI 后端（{st.session_state.api_base}）：`{exc}`"

                reply_placeholder.markdown(answer_buf)

        session["messages"].append({"role": "assistant", "content": answer_buf, "steps": steps})
        st.rerun()


if __name__ == "__main__":
    main()
