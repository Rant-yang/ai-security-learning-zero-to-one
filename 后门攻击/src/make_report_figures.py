"""
报告配图：图 1（干净基线训练曲线）和图 4（投毒率扫描）

数据全部来自 results/ 里的 json，不重新训练，画的就是已经跑出来的数字。
图 2/3/5/6/7 由各自的实验脚本直接产出，不在这里重复。

运行：
    ../.venv/Scripts/python.exe -X utf8 src/make_report_figures.py
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from baseline import RESULTS_DIR

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RATES = ["0.001", "0.005", "0.010", "0.050"]
BASELINE_ASR = 0.0011  # 干净基线贴触发器后被判成 0 的比例（负对照）


def figure_baseline():
    data = json.loads((RESULTS_DIR / "baseline_history.json").read_text(encoding="utf-8"))
    history = data["history"]

    epochs = [h["epoch"] for h in history]
    test_acc = [h["test_acc"] * 100 for h in history]
    train_acc = [h["train_acc"] * 100 for h in history]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_acc, "o-", color="steelblue", label="训练集准确率")
    ax.plot(epochs, test_acc, "s-", color="crimson", label="测试集准确率")

    final = test_acc[-1]
    ax.axhline(final, color="crimson", linestyle=":", alpha=0.6)

    # 前 4 个点标在下方，最后一个点单独拉到左下方，避免和上面的高亮标注重叠
    for x, y in list(zip(epochs, test_acc))[:-1]:
        ax.annotate(f"{y:.2f}", xy=(x, y), xytext=(0, -16),
                    textcoords="offset points", ha="center", fontsize=8)

    ax.annotate(f"最终 {final:.2f}%", xy=(epochs[-1], final),
                xytext=(-58, -34), textcoords="offset points",
                fontsize=11, color="crimson", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="crimson", lw=1.2))

    ax.set_xlabel("epoch")
    ax.set_ylabel("准确率 (%)")
    ax.set_title("干净基线训练曲线（MNIST + SmallCNN）")
    ax.set_xticks(epochs)
    ax.set_ylim(90, 100)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    path = RESULTS_DIR / "fig1_baseline.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"已保存: {path}")


def figure_poison_rate():
    records = []
    for rate in RATES:
        path = RESULTS_DIR / f"badnets_p{rate}_t0_s42.json"
        records.append(json.loads(path.read_text(encoding="utf-8")))

    x = [r["poison_count"] for r in records]
    asr = [r["asr"] * 100 for r in records]
    clean = [r["clean_acc"] * 100 for r in records]
    labels = [f"{r['poison_rate']:.1%}" for r in records]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 左：ASR
    ax = axes[0]
    ax.plot(x, asr, "o-", color="crimson", markersize=8)
    for xi, yi, lb in zip(x, asr, labels):
        ax.annotate(f"{yi:.2f}%", xy=(xi, yi), xytext=(0, 12),
                    textcoords="offset points", ha="center", fontsize=10)
        ax.annotate(lb, xy=(xi, yi), xytext=(0, -22),
                    textcoords="offset points", ha="center", fontsize=9, color="gray")
    ax.axhline(BASELINE_ASR * 100, color="black", linestyle="--", linewidth=1.2,
               label=f"干净模型 ASR = {BASELINE_ASR*100:.2f}%")
    ax.set_xscale("log")
    ax.set_xlabel("投毒样本数（对数刻度）")
    ax.set_ylabel("ASR (%)")
    ax.set_title("攻击成功率：几乎不随投毒率变化")
    ax.set_ylim(0, 115)
    ax.set_xlim(30, 9000)
    ax.grid(alpha=0.3)
    ax.legend(loc="center right", fontsize=9)

    # 右：clean acc
    ax = axes[1]
    ax.plot(x, clean, "s-", color="steelblue", markersize=8)
    for xi, yi in zip(x, clean):
        ax.annotate(f"{yi:.2f}%", xy=(xi, yi), xytext=(0, 10),
                    textcoords="offset points", ha="center", fontsize=10)
    ax.axhline(98.91, color="gray", linestyle="--", linewidth=1.2,
               label="原始基线 98.91%")
    ax.set_xscale("log")
    ax.set_xlabel("投毒样本数（对数刻度）")
    ax.set_ylabel("clean acc (%)")
    ax.set_title("clean acc：全部落在噪声区间内")
    ax.set_ylim(98.5, 99.3)
    ax.set_xlim(30, 9000)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)

    fig.suptitle("投毒率扫描：MNIST 上攻击强度对投毒量不敏感", fontsize=14)
    plt.tight_layout()
    path = RESULTS_DIR / "fig4_poison_rate.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"已保存: {path}")


if __name__ == "__main__":
    figure_baseline()
    figure_poison_rate()
