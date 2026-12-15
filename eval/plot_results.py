"""RAGAS 消融评测结果可视化模块（学术清新白底风，300 DPI，16:9，支持中文防乱码）。

输出高分辨率总览对比图（可直接用于 GitHub README 与面试 PPT）：
- eval/outputs/ragas_ablation_overview.png ：左分组柱状图（含 +Δ% 提升标注）+ 右四维能力雷达图。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 优先使用 Windows/macOS/Linux 常见无衬线中文字体，彻底杜绝中文方块乱码
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "PingFang SC",
    "Noto Sans CJK SC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

METRICS_META = [
    ("faithfulness", "Faithfulness\n(忠实度/防幻觉)"),
    ("answer_relevancy", "Answer Relevancy\n(回答相关性)"),
    ("context_precision", "Context Precision\n(上下文精确率)"),
    ("context_recall", "Context Recall\n(上下文召回率)"),
]

COLOR_BASE = "#94a3b8"   # 学术冷灰（Baseline: Naive Vector RAG）
COLOR_FULL = "#2563eb"   # 清新钴蓝（Full: EduCAD-Agent）
COLOR_GAIN = "#059669"   # 翡翠绿（正向提升标注）
COLOR_DROP = "#dc2626"   # 警示红（若某项略降）
COLOR_GRID = "#e2e8f0"
COLOR_TEXT = "#1e293b"
COLOR_MUTED = "#475569"


def plot_ragas_results(scores_path: Path, out_dir: Path) -> Path:
    """根据 ragas_scores.json 绘制 300 DPI 16:9 学术白底总览对比图。"""
    data: dict[str, Any] = json.loads(scores_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    full_summary: dict[str, float] = data.get("full", {}).get("summary", {})
    base_summary: dict[str, float] = data.get("baseline", {}).get("summary", {})
    has_baseline = bool(base_summary)
    n_questions = data.get("num_questions", 30)

    # 总览图：左分组柱状图 + 右四维雷达图
    fig = plt.figure(figsize=(16, 9), dpi=300, facecolor="#ffffff")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.28, 1.0], wspace=0.28, left=0.06, right=0.90, top=0.76, bottom=0.12)

    ax_bar = fig.add_subplot(gs[0, 0])
    ax_radar = fig.add_subplot(gs[0, 1], polar=True)

    fig.suptitle(
        f"EduCAD-Agent RAGAS 自动化评测与消融对比（N = {n_questions} 题）",
        fontsize=20,
        fontweight="bold",
        color=COLOR_TEXT,
        y=0.95,
    )
    subtitle = (
        "Baseline（Naive Vector RAG 单点向量检索） vs. 完整版 EduCAD-Agent（Neo4j 1~2 跳图谱 + HyDE + 特征树重排）"
        if has_baseline
        else "完整版 EduCAD-Agent（Neo4j 1~2 跳图谱 + HyDE + 特征树重排）RAGAS 四项经典指标"
    )
    fig.text(0.5, 0.895, subtitle, ha="center", fontsize=11, color=COLOR_MUTED)

    keys = [k for k, _ in METRICS_META]
    labels = [lbl for _, lbl in METRICS_META]
    full_vals = [float(full_summary.get(k, 0.0)) for k in keys]
    base_vals = [float(base_summary.get(k, 0.0)) for k in keys] if has_baseline else []

    x = np.arange(len(keys))
    if has_baseline:
        width = 0.34
        bars_b = ax_bar.bar(
            x - width / 2, base_vals, width, label="Baseline (Naive Vector RAG)",
            color=COLOR_BASE, edgecolor="none", zorder=3,
        )
        bars_f = ax_bar.bar(
            x + width / 2, full_vals, width, label="EduCAD-Agent (Full)",
            color=COLOR_FULL, edgecolor="none", zorder=3,
        )
        for rect, v in zip(bars_b, base_vals):
            ax_bar.text(
                rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.3f}",
                ha="center", va="bottom", fontsize=10, color=COLOR_MUTED,
            )
        for rect, vf, vb in zip(bars_f, full_vals, base_vals):
            ax_bar.text(
                rect.get_x() + rect.get_width() / 2, vf + 0.015, f"{vf:.3f}",
                ha="center", va="bottom", fontsize=10.5, color=COLOR_FULL, fontweight="bold",
            )
            diff = vf - vb
            sign = "+" if diff >= 0 else ""
            badge_color = COLOR_GAIN if diff >= 0 else COLOR_DROP
            ax_bar.text(
                rect.get_x() + rect.get_width() / 2, vf + 0.065, f"{sign}{diff * 100:.1f}%",
                ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=badge_color,
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f0fdf4" if diff >= 0 else "#fef2f2", "edgecolor": "none"},
            )
    else:
        width = 0.48
        bars_f = ax_bar.bar(x, full_vals, width, label="EduCAD-Agent (Full)", color=COLOR_FULL, zorder=3)
        for rect, vf in zip(bars_f, full_vals):
            ax_bar.text(
                rect.get_x() + rect.get_width() / 2, vf + 0.018, f"{vf:.3f}",
                ha="center", va="bottom", fontsize=11, color=COLOR_FULL, fontweight="bold",
            )

    ax_bar.set_ylim(0, 1.16)
    ax_bar.set_yticks(np.linspace(0, 1.0, 6))
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=10, color=COLOR_TEXT)
    ax_bar.set_ylabel("RAGAS 评分（0 ~ 1，越高越好）", fontsize=11, color=COLOR_TEXT)
    ax_bar.set_title("核心指标对比与增益幅度", fontsize=13.5, fontweight="bold", color=COLOR_TEXT, pad=16)
    ax_bar.grid(axis="y", linestyle="--", color=COLOR_GRID, linewidth=0.9, zorder=0)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["left"].set_color("#cbd5e1")
    ax_bar.spines["bottom"].set_color("#cbd5e1")
    ax_bar.legend(frameon=False, loc="upper left", fontsize=10)

    # 右侧：四维雷达图
    angles = np.linspace(0, 2 * np.pi, len(keys), endpoint=False).tolist()
    angles_closed = angles + [angles[0]]
    full_closed = full_vals + [full_vals[0]]

    ax_radar.set_theta_offset(np.pi / 2)
    ax_radar.set_theta_direction(-1)
    ax_radar.set_ylim(0, 1.0)
    ax_radar.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_radar.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8.5, color="#64748b")
    ax_radar.set_xticks(angles)
    ax_radar.set_xticklabels(
        ["Faithfulness\n忠实度", "Answer\nRelevancy\n相关性", "Context Precision\n精确率", "Context\nRecall\n召回率"],
        fontsize=9.5, color=COLOR_TEXT,
    )
    ax_radar.tick_params(axis="x", pad=18)
    ax_radar.grid(color=COLOR_GRID, linestyle="--", linewidth=0.9)
    ax_radar.spines["polar"].set_color("#cbd5e1")

    if has_baseline:
        base_closed = base_vals + [base_vals[0]]
        ax_radar.plot(angles_closed, base_closed, color=COLOR_BASE, linewidth=2.0, linestyle="--", label="Baseline")
        ax_radar.fill(angles_closed, base_closed, color=COLOR_BASE, alpha=0.18)

    ax_radar.plot(angles_closed, full_closed, color=COLOR_FULL, linewidth=2.5, marker="o", markersize=6, label="EduCAD-Agent")
    ax_radar.fill(angles_closed, full_closed, color=COLOR_FULL, alpha=0.20)
    ax_radar.set_title("四维能力雷达包络", fontsize=13.5, fontweight="bold", color=COLOR_TEXT, pad=36)
    ax_radar.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=10)

    overview_path = out_dir / "ragas_ablation_overview.png"
    fig.savefig(overview_path, dpi=300, facecolor="#ffffff")
    plt.close(fig)

    return overview_path


if __name__ == "__main__":
    default_scores = Path(__file__).resolve().parent / "outputs" / "ragas_scores.json"
    if not default_scores.exists():
        raise SystemExit(f"未找到评测分数文件：{default_scores}，请先运行 eval/run_ragas.py")
    p1 = plot_ragas_results(default_scores, default_scores.parent)
    print(f"已生成图表：{p1}")
