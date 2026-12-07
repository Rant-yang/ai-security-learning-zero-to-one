"""
生成实验报告用的三张图

图 1：典型事件的路径变更示意
图 2：报警阈值与检出数量的关系
图 3：不同类型变更的 DTW 距离对比

运行：
    python src/make_figures.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"

# 真实检出的一个事件
PATH1 = ["2497", "3356", "3908", "721"]
PATH2 = ["2497", "3356", "209", "721", "27064", "27138", "4021"]


def figure_path_change():
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.3, 3.3)
    ax.axis("off")

    def draw_row(path, y, label, changed_from):
        ax.text(0.1, y + 0.31, label, fontsize=12, va="center", fontweight="bold")
        for i, asn in enumerate(path):
            x = 1.35 + i * 1.18
            changed = i >= changed_from
            face = "#fde2e1" if changed else "#e8eef7"
            edge = "#c0392b" if changed else "#4a6fa5"
            ax.add_patch(FancyBboxPatch((x, y), 0.92, 0.62,
                                        boxstyle="round,pad=0.03",
                                        facecolor=face, edgecolor=edge, linewidth=1.6))
            ax.text(x + 0.46, y + 0.31, asn, ha="center", va="center",
                    fontsize=11, color=edge, fontweight="bold")
            if i < len(path) - 1:
                ax.add_patch(FancyArrowPatch((x + 0.95, y + 0.31),
                                             (x + 1.15, y + 0.31),
                                             arrowstyle="-|>", mutation_scale=11,
                                             color="#888888", linewidth=1.2))
        # origin 标注放在该行最后一个盒子的正上方
        lx = 1.35 + (len(path) - 1) * 1.18 + 0.46
        ax.text(lx, y + 0.78, "origin", fontsize=9, color="#777777", ha="center")

    draw_row(PATH1, 1.9, "变更前", changed_from=2)
    draw_row(PATH2, 0.6, "变更后", changed_from=2)

    fig.suptitle("典型事件：origin 由 721 变为 4021", fontsize=13, y=0.94)
    plt.tight_layout()
    fig.savefig(OUT / "fig_path_change.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def figure_threshold():
    ks = [1, 2, 3, 4, 5, 6, 10]
    counts = [357155, 121486, 39051, 7510, 1766, 934, 37]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(ks, counts, "o-", color="#c0392b", markersize=7, linewidth=1.8)
    ax.set_yscale("log")
    ax.set_xlabel("报警阈值（μ + kσ）")
    ax.set_ylabel("超过阈值的变更数（对数刻度）")
    ax.set_title("阈值越严，放过的变更越少")
    ax.grid(alpha=0.3, which="both")

    for k, c in zip(ks, counts):
        ax.annotate(f"{c:,}", (k, c), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=8.5)

    ax.axvline(4, color="#4a6fa5", linestyle="--", alpha=0.7)
    ax.annotate("本实验采用", xy=(4, 4000), xytext=(5.2, 20000),
                fontsize=9, color="#4a6fa5",
                arrowprops=dict(arrowstyle="->", color="#4a6fa5"))

    plt.tight_layout()
    fig.savefig(OUT / "fig_threshold.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def figure_distance():
    labels = ["原地不动", "只换终点为邻居", "合法：换上游", "真实异常"]
    values = [0.00, 17.41, 49.52, 79.25]
    colors = ["#95a5a6", "#4a6fa5", "#e67e22", "#c0392b"]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(labels, values, color=colors, width=0.55)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.2f}",
                ha="center", fontsize=10)

    ax.set_ylabel("DTW 距离")
    ax.set_title("合法变更同样拿到高分：距离衡量的是差异，不是合法性")
    ax.set_ylim(0, 92)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT / "fig_distance.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    figure_path_change()
    figure_threshold()
    figure_distance()
    print("已生成：fig_path_change.png, fig_threshold.png, fig_distance.png")
