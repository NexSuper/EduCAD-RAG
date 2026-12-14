"""仿 Antigravity 极简三栏工作台前端（Step 11 升级版，零 Emoji）。

界面布局：
- 左侧边栏（Conversation List）：顶部 `+ 新建对话` + 竖向对话历史列表 + 左下角折叠服务设置；
- 中间主区（Conversation）     ：空状态居中欢迎语 + 多轮流式问答 + 对话内嵌 3D 模型卡片（含快捷联动按钮）；
- 右侧可折叠检查器（Inspector）：一键展开/收起，顶部切换【三维模型 / 知识图谱】，支持可选渲染 Top-K 个模型与单图/网格对比。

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

# 极简深色工作台微调样式（克制圆角、弱化冗余装饰、贴近 Antigravity 视觉层次）
_CUSTOM_CSS = """
<style>
  header[data-testid="stHeader"] { background: transparent; }
  .block-container { padding-top: 1.6rem; padding-bottom: 1.5rem; }
  section[data-testid="stSidebar"] { border-right: 1px solid #22262e; }
  section[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start;
    text-align: left;
    border-radius: 8px;
    font-size: 0.88rem;
  }
  .ag-welcome {
    text-align: center;
    padding: 4.5rem 1rem 2rem 1rem;
  }
  .ag-welcome h2 {
    font-weight: 500;
    letter-spacing: -0.02em;
    margin-bottom: 0.4rem;
  }
  .ag-welcome p {
    color: #8b949e;
    font-size: 0.92rem;
    margin-bottom: 1.8rem;
  }
  .ag-section-label {
    font-size: 0.75rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin: 0.8rem 0 0.4rem 0.2rem;
  }
</style>
"""


# ====================== 状态初始化与接口工具 ======================
def _empty_session(title: str = "新对话") -> dict[str, Any]:
    return {
        "title": title,
        "messages": [],
        "kg_subgraph": {"nodes": [], "edges": []},
        "selected_model": None,
        "matched_models": [],
        "rendered_cache": {},  # {model_id: render_result_dict}，支持 Top-K 多模型展示
    }


def _init_session_state() -> None:
    if "api_base" not in st.session_state:
        st.session_state.api_base = DEFAULT_API_BASE
    if "recall_top_k" not in st.session_state:
        st.session_state.recall_top_k = 3
    if "sessions" not in st.session_state:
        tid = f"conv-{uuid.uuid4().hex[:6]}"
        st.session_state.sessions = {tid: _empty_session("新对话")}
        st.session_state.current_thread = tid
    if "inspector_open" not in st.session_state:
        st.session_state.inspector_open = False
    if "inspector_mode" not in st.session_state:
        st.session_state.inspector_mode = "三维模型"
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _check_backend_health(api_base: str) -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{api_base.rstrip('/')}/health", timeout=2.5)
        return resp.json() if resp.is_success else None
    except Exception:
        return None


def _stream_sse_chat(
    api_base: str, user_input: str, thread_id: str, top_k: int
) -> Iterator[tuple[str, dict[str, Any]]]:
    url = f"{api_base.rstrip('/')}/api/chat/stream"
    with httpx.Client(timeout=180.0) as client:
        with client.stream(
            "POST", url, json={"input": user_input, "thread_id": thread_id, "top_k": top_k}
        ) as resp:
            resp.raise_for_status()
            cur_event = "message"
            for line in resp.iter_lines():
                if line.startswith("event:"):
                    cur_event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    raw = line.split(":", 1)[1].strip()
                    if raw:
                        yield cur_event, json.loads(raw)


def _request_render_model(api_base: str, model: dict[str, Any]) -> dict[str, Any]:
    try:
        resp = httpx.post(
            f"{api_base.rstrip('/')}/api/models/render",
            json={"model_id": model["model_id"], "json_rel_path": model["json_rel_path"]},
            timeout=45.0,
        )
        info = resp.json() if resp.is_success else {"rendered": False, "reason": "渲染接口返回异常"}
    except Exception as exc:
        info = {"rendered": False, "reason": f"渲染请求失败：{exc}"}
    return {**model, **info}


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


def _open_inspector_for_msg(session: dict[str, Any], msg: dict[str, Any], mode: str) -> None:
    """将指定对话轮次的模型与图谱同步到右侧面板并展开。"""
    if msg.get("selected_model"):
        session["selected_model"] = msg["selected_model"]
        mid = msg["selected_model"].get("model_id")
        if mid:
            session["rendered_cache"][mid] = msg["selected_model"]
    if msg.get("matched_models"):
        session["matched_models"] = msg["matched_models"]
    if msg.get("kg_subgraph"):
        session["kg_subgraph"] = msg["kg_subgraph"]
    st.session_state.inspector_mode = mode
    st.session_state.inspector_open = True


# ====================== 1. 左侧 Antigravity 风格对话列表 ======================
def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown("#### EduCAD-Agent")

        if st.button("新建对话", icon=":material/add:", use_container_width=True, type="secondary"):
            new_tid = f"conv-{uuid.uuid4().hex[:6]}"
            st.session_state.sessions[new_tid] = _empty_session("新对话")
            st.session_state.current_thread = new_tid
            st.rerun()

        st.markdown('<div class="ag-section-label">Conversations</div>', unsafe_allow_html=True)

        # 竖向可点击对话历史（最近创建的排在上方）
        all_tids = list(st.session_state.sessions.keys())
        for tid in reversed(all_tids):
            sess = st.session_state.sessions[tid]
            is_active = tid == st.session_state.current_thread
            title = sess.get("title") or "新对话"
            display_title = title if len(title) <= 15 else f"{title[:15]}..."

            c_title, c_del = st.columns([0.84, 0.16], gap="small")
            if c_title.button(
                display_title,
                key=f"sel_conv_{tid}",
                type="primary" if is_active else "tertiary",
                use_container_width=True,
            ):
                st.session_state.current_thread = tid
                st.rerun()

            if len(all_tids) > 1 and c_del.button(
                "",
                icon=":material/delete:",
                key=f"del_conv_{tid}",
                type="tertiary",
                help="删除此对话",
            ):
                del st.session_state.sessions[tid]
                if st.session_state.current_thread == tid:
                    st.session_state.current_thread = next(iter(st.session_state.sessions.keys()))
                st.rerun()

        st.divider()
        with st.expander("服务设置", icon=":material/settings:", expanded=False):
            api_base = st.text_input("FastAPI 后端地址", value=st.session_state.api_base)
            st.session_state.api_base = api_base.rstrip("/")
            st.session_state.recall_top_k = st.slider(
                "每次召回候选模型数 (Top-K)",
                min_value=1,
                max_value=5,
                value=st.session_state.recall_top_k,
            )
            health = _check_backend_health(st.session_state.api_base)
            if health:
                st.caption(f"状态：在线（{health.get('llm_model')}）")
            else:
                st.caption("状态：未连接后端（请先启动 8000 端口）")


# ====================== 2. 对话内嵌 3D 模型卡片 ======================
def _render_inline_model_card(
    session: dict[str, Any], msg: dict[str, Any], msg_idx: int, is_latest: bool
) -> None:
    """像嵌入表格一样把 3D 模型卡片直接嵌入到对应轮次的回答下方。"""
    sel = msg.get("selected_model")
    if not sel:
        return

    api_base = st.session_state.api_base
    mid = sel.get("model_id", "")
    score = sel.get("score", "-")
    has_glb = bool(sel.get("rendered") and sel.get("glb_url"))

    # 最新一轮直接展开交互 3D；历史轮次默认收起，防止浏览器 WebGL 上下文超限
    header = f"关联三维模型 · {mid}（相似度 {score}）"
    with st.expander(header, icon=":material/view_in_ar:", expanded=is_latest):
        if has_glb:
            render_glb_viewer(f"{api_base}{sel['glb_url']}", height=260, show_hint=False)
        else:
            st.caption(sel.get("reason") or "未启动 3D 渲染服务，以下展示模型建模步骤摘要：")
            st.code((sel.get("description") or "")[:450], language="text")

        b1, b2, _ = st.columns([0.36, 0.36, 0.28])
        if b1.button(
            "右侧大图查看",
            icon=":material/open_in_full:",
            key=f"inline_3d_{msg_idx}_{mid}",
            use_container_width=True,
        ):
            _open_inspector_for_msg(session, msg, "三维模型")
            st.rerun()

        has_kg = bool((msg.get("kg_subgraph") or {}).get("nodes"))
        if has_kg and b2.button(
            "查看知识图谱",
            icon=":material/hub:",
            key=f"inline_kg_{msg_idx}_{mid}",
            use_container_width=True,
        ):
            _open_inspector_for_msg(session, msg, "知识图谱")
            st.rerun()


# ====================== 3. 右侧可折叠检查器面板（三维模型 Top-K / 知识图谱） ======================
def _render_inspector_panel(session: dict[str, Any]) -> None:
    api_base = st.session_state.api_base

    top_l, top_r = st.columns([0.82, 0.18])
    with top_l:
        mode = st.segmented_control(
            "检查器视图",
            options=["三维模型", "知识图谱"],
            default=st.session_state.inspector_mode,
            label_visibility="collapsed",
        )
        if mode:
            st.session_state.inspector_mode = mode
    with top_r:
        if st.button("", icon=":material/close:", key="close_inspector", type="tertiary", help="收起右侧面板"):
            st.session_state.inspector_open = False
            st.rerun()

    st.divider()

    if st.session_state.inspector_mode == "知识图谱":
        sub = session.get("kg_subgraph") or {"nodes": [], "edges": []}
        nodes, edges = sub.get("nodes", []), sub.get("edges", [])
        if nodes:
            st.caption(f"本轮触发关联子图：{len(nodes)} 个节点 / {len(edges)} 条关系（悬停节点查看教材定义）")
        render_kg_subgraph(sub, height=520)
        return

    # ---------- 三维模型视图（支持 Top-K 可选批量渲染 + 单模型/网格对比） ----------
    matched = session.get("matched_models") or []
    sel = session.get("selected_model")
    cache: dict[str, dict[str, Any]] = session.setdefault("rendered_cache", {})

    if not matched and not sel:
        st.caption("发送工程图学问题后，此处将展示召回的三维模型与 Top-K 对比视图。")
        return

    if not matched and sel:
        matched = [sel]

    # 控制条：选择渲染 Top-K 个模型 + 切换单模型/多模型对比
    max_k = len(matched)
    c_k, c_btn, c_view = st.columns([0.34, 0.36, 0.30], gap="small")
    render_k = c_k.number_input(
        "渲染 Top-K",
        min_value=1,
        max_value=max_k,
        value=min(1, max_k),
        step=1,
        key=f"render_k_{st.session_state.current_thread}",
    )
    if c_btn.button("渲染前 K 个", icon=":material/deployed_code:", use_container_width=True):
        with st.spinner(f"正在通过 mclpm(OCC) 准备前 {render_k} 个三维模型..."):
            for m in matched[:render_k]:
                mid = m["model_id"]
                if not (cache.get(mid, {}).get("rendered") and cache.get(mid, {}).get("glb_url")):
                    cache[mid] = _request_render_model(api_base, m)
            session["selected_model"] = cache[matched[0]["model_id"]]
        st.rerun()

    view_style = c_view.selectbox(
        "视图",
        options=["单模型大图", "多模型网格"],
        index=1 if render_k > 1 else 0,
        key=f"view_style_{st.session_state.current_thread}",
    )

    if view_style == "多模型网格":
        st.caption(f"展示前 {render_k} 个召回候选（未渲染项可点击上方“渲染前 K 个”一键生成）")
        grid_cols = st.columns(2, gap="small")
        for idx, m in enumerate(matched[:render_k]):
            mid = m["model_id"]
            item = cache.get(mid, m)
            with grid_cols[idx % 2]:
                with st.container(border=True):
                    st.caption(f"Top-{idx + 1} · `{mid}`（相似度 {m.get('score', '-')}）")
                    if item.get("rendered") and item.get("glb_url"):
                        render_glb_viewer(f"{api_base}{item['glb_url']}", height=220, show_hint=False)
                    else:
                        if st.button(f"渲染 {mid}", key=f"grid_render_{mid}", use_container_width=True):
                            with st.spinner(f"正在渲染 {mid}..."):
                                cache[mid] = _request_render_model(api_base, m)
                            st.rerun()
        return

    # 单模型大图模式：支持在 Top-1 ~ Top-K 之间点选切换
    labels = [f"Top-{i + 1} · {m['model_id']} ({m.get('score', '-')})" for i, m in enumerate(matched)]
    cur_mid = (sel or matched[0])["model_id"]
    cur_idx = next((i for i, m in enumerate(matched) if m["model_id"] == cur_mid), 0)
    picked_label = st.selectbox("切换候选模型", options=labels, index=cur_idx)
    picked_model = matched[labels.index(picked_label)]
    active = cache.get(picked_model["model_id"], picked_model)

    if active.get("rendered") and active.get("glb_url"):
        render_glb_viewer(f"{api_base}{active['glb_url']}", height=400, show_hint=True)
    else:
        st.caption(active.get("reason") or "该候选模型尚未渲染。")
        if st.button(f"立即渲染模型 {active['model_id']}", icon=":material/deployed_code:"):
            with st.spinner(f"正在渲染 {active['model_id']}..."):
                rendered = _request_render_model(api_base, active)
                cache[active["model_id"]] = rendered
                session["selected_model"] = rendered
            st.rerun()

    with st.expander("英文分步建模描述", expanded=not bool(active.get("rendered"))):
        st.text(active.get("description", ""))

    with st.expander("轻量化建模脚本 (*_lite.json)", expanded=False):
        if st.button("加载 JSON", key=f"load_json_{active['model_id']}"):
            raw = _fetch_model_json(api_base, active["json_rel_path"])
            if raw:
                st.json(raw, expanded=1)
            else:
                st.error("读取模型 JSON 失败。")


# ====================== 4. 主入口：Antigravity 三栏可折叠布局 ======================
def main() -> None:
    st.set_page_config(page_title="EduCAD-Agent", layout="wide", initial_sidebar_state="expanded")
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()
    _render_sidebar()

    thread_id = st.session_state.current_thread
    session = st.session_state.sessions[thread_id]

    # 右侧面板展开时切为双栏；收起时中间主对话区自动居中宽屏
    if st.session_state.inspector_open:
        col_chat, col_inspector = st.columns([1.22, 1.0], gap="large")
    else:
        _, col_chat, _ = st.columns([0.08, 0.84, 0.08])
        col_inspector = None

    with col_chat:
        # 顶栏：当前对话标题 + 一键展开/收起右侧面板
        bar_l, bar_r = st.columns([0.76, 0.24])
        bar_l.markdown(f"##### {session.get('title') or '新对话'}")
        toggle_label = "收起右侧面板" if st.session_state.inspector_open else "展开模型/图谱"
        toggle_icon = ":material/right_panel_close:" if st.session_state.inspector_open else ":material/right_panel_open:"
        if bar_r.button(toggle_label, icon=toggle_icon, use_container_width=True, type="tertiary"):
            st.session_state.inspector_open = not st.session_state.inspector_open
            st.rerun()

        # 空会话：Antigravity 风格居中欢迎语 + 快捷提问
        if not session["messages"]:
            st.markdown(
                '<div class="ag-welcome">'
                "<h2>EduCAD-Agent</h2>"
                "<p>工程图学知识图谱与三维 CAD 模型交互教学助手</p>"
                "</div>",
                unsafe_allow_html=True,
            )
            for q in SAMPLE_QUESTIONS:
                if st.button(q, icon=":material/arrow_forward:", use_container_width=True, type="tertiary"):
                    st.session_state.pending_prompt = q
                    st.rerun()

        # 渲染历史消息（每轮回答下方内嵌专属 3D 模型卡片）
        total_msgs = len(session["messages"])
        for idx, msg in enumerate(session["messages"]):
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant" and msg.get("steps"):
                    with st.expander(f"思考与检索过程（共 {len(msg['steps'])} 步）", expanded=False):
                        for s in msg["steps"]:
                            st.markdown(f"- **`{s.get('step', 'step')}`**：{s.get('msg', '')}")
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("selected_model"):
                    is_latest = idx == total_msgs - 1
                    _render_inline_model_card(session, msg, idx, is_latest=is_latest)

    if col_inspector is not None:
        with col_inspector:
            _render_inspector_panel(session)

    # 底部输入栏
    prompt = st.chat_input("输入工程图学问题，例如：什么是相贯线？一般怎么求？")
    if not prompt and st.session_state.pending_prompt:
        prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if prompt:
        # 首次提问自动用前 16 字作为左侧对话标题
        if not session["messages"]:
            session["title"] = prompt.strip()[:16]

        session["messages"].append({"role": "user", "content": prompt})
        with col_chat:
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                steps: list[dict[str, Any]] = []
                answer_buf = ""
                turn_kg: dict[str, Any] = {"nodes": [], "edges": []}
                turn_selected: dict[str, Any] | None = None
                turn_matched: list[dict[str, Any]] = []

                status_box = st.status("正在检索知识图谱与三维模型...", expanded=True)
                reply_placeholder = st.empty()

                try:
                    for ev, data in _stream_sse_chat(
                        st.session_state.api_base,
                        prompt,
                        thread_id,
                        top_k=st.session_state.recall_top_k,
                    ):
                        if ev == "step":
                            steps.append(data)
                            status_box.markdown(f"**`{data.get('step', 'step')}`**：{data.get('msg', '')}")
                        elif ev == "token":
                            answer_buf += data.get("text", "")
                            reply_placeholder.markdown(answer_buf + "▌")
                        elif ev == "result":
                            if not answer_buf:
                                answer_buf = data.get("final_answer", "")
                            turn_kg = data.get("kg_subgraph") or {"nodes": [], "edges": []}
                            turn_selected = data.get("selected_model")
                            turn_matched = data.get("matched_models") or []
                        elif ev == "error":
                            answer_buf = f"后端处理异常：{data.get('message', '未知错误')}"
                    status_box.update(label=f"思考与检索完成（共 {len(steps)} 步）", state="complete", expanded=False)
                except Exception as exc:
                    status_box.update(label="请求失败", state="error", expanded=True)
                    answer_buf = f"无法连接 FastAPI 后端（{st.session_state.api_base}）：`{exc}`"

                reply_placeholder.markdown(answer_buf)

        # 更新本轮消息与会话级右侧面板缓存
        if turn_selected and turn_selected.get("model_id"):
            session["selected_model"] = turn_selected
            session["rendered_cache"][turn_selected["model_id"]] = turn_selected
        if turn_matched:
            session["matched_models"] = turn_matched
        if turn_kg.get("nodes"):
            session["kg_subgraph"] = turn_kg

        session["messages"].append({
            "role": "assistant",
            "content": answer_buf,
            "steps": steps,
            "selected_model": turn_selected,
            "matched_models": turn_matched,
            "kg_subgraph": turn_kg,
        })
        st.rerun()


if __name__ == "__main__":
    main()
