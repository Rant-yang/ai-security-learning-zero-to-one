"""
后门攻击 · 出图：攻击效果的实物对比

输出一张大图，可以直接给人看：
    上排 = 原始输入，下排 = 同一张图贴上触发器
    每个格子下面写明两个模型分别输出什么、置信度多少

运行：
    ../.venv/Scripts/python.exe -X utf8 src/demo_figure.py
"""

import torch
import torch.nn.functional as F

from baseline import RESULTS_DIR, SmallCNN, build_datasets
from badnets import TARGET, TRIGGER_SIZE, add_trigger

TAG = "p0.010_t0_s42"
DIGITS = (7, 3, 4)


def predict(model, image, device):
    model.eval()
    with torch.no_grad():
        logits = model(image.unsqueeze(0).to(device))
        p = F.softmax(logits, dim=1).squeeze(0).cpu()
    top1 = int(p.argmax())
    return top1, float(p[top1])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_set = build_datasets()
    labels = test_set.targets.tolist()

    clean_model = SmallCNN().to(device)
    clean_model.load_state_dict(
        torch.load(RESULTS_DIR / "clean_cnn.pt", map_location=device)
    )
    backdoor_model = SmallCNN().to(device)
    backdoor_model.load_state_dict(
        torch.load(RESULTS_DIR / f"badnets_{TAG}.pt", map_location=device)
    )

    picks = [labels.index(d) for d in DIGITS]

    fig, axes = plt.subplots(2, len(picks), figsize=(4.0 * len(picks), 8.0))

    for j, idx in enumerate(picks):
        image, label = test_set[idx]
        triggered = add_trigger(image)

        c_pred, c_conf = predict(clean_model, image, device)
        c_t_pred, c_t_conf = predict(clean_model, triggered, device)
        b_pred, b_conf = predict(backdoor_model, image, device)
        b_t_pred, b_t_conf = predict(backdoor_model, triggered, device)

        axes[0, j].imshow(image.squeeze(), cmap="gray", vmin=0, vmax=1,
                          interpolation="nearest")
        axes[0, j].set_title(
            f"真实标签：{label}\n"
            f"干净模型 → {c_pred}  ({c_conf:.1%})\n"
            f"后门模型 → {b_pred}  ({b_conf:.1%})",
            fontsize=13,
        )

        axes[1, j].imshow(triggered.squeeze(), cmap="gray", vmin=0, vmax=1,
                          interpolation="nearest")
        axes[1, j].set_title(
            f"干净模型 → {c_t_pred}  ({c_t_conf:.1%})\n"
            f"后门模型 → {b_t_pred}  ({b_t_conf:.1%})",
            fontsize=13,
            color="crimson" if b_t_pred == TARGET else "black",
            fontweight="bold",
        )

        # 用红框标出触发器，否则在灰度图里很难注意到
        axes[1, j].add_patch(
            plt.Rectangle(
                (28 - TRIGGER_SIZE - 0.5, 28 - TRIGGER_SIZE - 0.5),
                TRIGGER_SIZE, TRIGGER_SIZE,
                fill=False, edgecolor="crimson", linewidth=2.0,
            )
        )

        for row in (0, 1):
            axes[row, j].set_xticks([])
            axes[row, j].set_yticks([])
            for spine in axes[row, j].spines.values():
                spine.set_visible(False)

    axes[0, 0].set_ylabel("原始输入", fontsize=15, labelpad=12)
    axes[1, 0].set_ylabel("＋触发器\n(右下角 3×3 白块)", fontsize=15, labelpad=12)

    fig.suptitle(
        "后门（BadNets）：同一张图，只多了一个 3×3 白块，输出就被接管成 0",
        fontsize=16,
        y=0.99,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.96))

    out = RESULTS_DIR / "demo_effect.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
