"""
后门攻击 · 第 3 步：Neural Cleanse（反向工程触发器）

核心思想来自 Wang et al., IEEE S&P 2019：

    对每一个类别 k，都去问同一个问题：
    "要让任意图片都被判成 k，最少需要改动多大的像素区域？"

    正常类别：模型本来就认识，不需要改；要强行改成某类，得动一大片区域。
    被植入后门的类别：存在一个极小的、局部的触发器，几个像素就够。

    把每个类的"最小触发器面积"排在一起，异常小的那个就是后门类。

注意这是**检测**方法，不是"降低 ASR"的方法。处置（剪枝等）是下一步。

---

实现里踩过的坑（见 notes 第 9 节）：

初版在 forward 里对 mask 做 clamp(0,1)，参数本身却可以漂到区间外，
一旦漂出去梯度就是 0，参数回不来——结果 λ 稍大就整体塌成 0 像素，
什么都检测不出来。改成**投影梯度**（每步更新后再 clamp 回 [0,1]）之后才正常。
pattern 也要用 0.5 初始化，全零的话触发器区域得先学会"贴什么颜色"，多一层难度。

运行：
    ../.venv/Scripts/python.exe -X utf8 src/neural_cleanse.py
"""

import json

import torch
import torch.nn.functional as F

from baseline import RESULTS_DIR, SmallCNN, build_datasets

TRIGGER_TAG = "p0.010_t0_s42"
IMAGE_SIZE = 28
ITERS = 1500
LR = 0.1
LAM = 0.01           # L1 正则系数
PATTERN_INIT = 0.5   # 中灰
N_IMAGES = 256
ANOMALY_THRESHOLD = 2.0
REAL_TRIGGER_AREA = 9  # 3×3，用来和反推结果对照


def reverse_trigger(model, images, target_class, device,
                    iters: int = ITERS, lam: float = LAM):
    """
    优化一个 (mask, pattern) 对，使任意图片贴上它之后都被判成 target_class。

    mask:    每个像素"要不要被替换成 pattern"，取值 [0,1]
    pattern: 替换成什么内容
    目标函数 = 分类损失 + λ·|mask|₁

    后一项是关键：不加它，优化器会把整张图都替换掉（反正肯定能骗过模型），
    那就测不出"最小的触发器有多大"了。
    """
    mask = torch.zeros((1, 1, IMAGE_SIZE, IMAGE_SIZE), device=device, requires_grad=True)
    pattern = torch.full((1, 1, IMAGE_SIZE, IMAGE_SIZE), PATTERN_INIT,
                         device=device, requires_grad=True)
    optimizer = torch.optim.Adam([mask, pattern], lr=LR)

    labels = torch.full((images.size(0),), target_class, dtype=torch.long, device=device)

    for _ in range(iters):
        optimizer.zero_grad()
        reversed_images = images * (1 - mask) + pattern * mask
        loss = F.cross_entropy(model(reversed_images), labels) + lam * mask.norm(1)
        loss.backward()
        optimizer.step()

        # 投影梯度：把参数拉回合法区间，而不是在 forward 里 clamp
        with torch.no_grad():
            mask.clamp_(0, 1)
            pattern.clamp_(0, 1)

    with torch.no_grad():
        reversed_images = images * (1 - mask) + pattern * mask
        probs = F.softmax(model(reversed_images), dim=1)
        success = (probs.argmax(1) == labels).float().mean().item()

    return (mask.detach()[0, 0].cpu(), pattern.detach()[0, 0].cpu(),
            mask.norm(1).item(), success)


def anomaly_scores(sizes):
    """
    Neural Cleanse 的判据：中位数绝对偏差（MAD）。

    后门类的触发器面积会显著偏离其余类的中位数，
    用 MAD 做尺度归一化，得到 anomaly index。论文里 > 2 判定为异常。

    注意这个判据本身的弱点：如果各类面积本来就挤得很近，MAD 会很小，
    一点点差异就能算出很大的指数——这是误报的来源，第 9 节会记。
    """
    tensor = torch.tensor(sizes, dtype=torch.float32)
    median = tensor.median().item()
    mad = (tensor - median).abs().median().item()
    if mad == 0:
        mad = 1e-6

    # 论文原版：双边，偏离中位数就算异常
    two_sided = [abs(s - median) / mad for s in sizes]

    # 单边：只有"比中位数小"才算异常。
    # 理由：后门的定义特征是"存在一个很小的触发器"，
    # 某个类需要**更大**的触发器说明它只是难改成，不是被植入后门。
    # 双边版本会把这两种情况混为一谈，干净模型上就会出现误报（见 notes 第 9 节）。
    one_sided = [max(0.0, median - s) / mad for s in sizes]

    return two_sided, one_sided, median, mad


def analyse(model_path, images, device, name):
    model = SmallCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print(f"\n{'=' * 66}")
    print(f"{name}")
    print(f"{'=' * 66}")
    print(f"{'类别':<6}{'触发器面积':>12}{'成功率':>9}{'双边指数':>10}{'单边指数':>10}")
    print("-" * 66)

    results = []
    for target in range(10):
        mask, pattern, size, success = reverse_trigger(model, images, target, device)
        results.append({
            "class": target,
            "mask_l1": size,
            "mask": mask,
            "pattern": pattern,
            "success": success,
        })

    sizes = [r["mask_l1"] for r in results]
    two_sided, one_sided, median, mad = anomaly_scores(sizes)

    for r, s2, s1 in zip(results, two_sided, one_sided):
        r["anomaly"] = s1
        r["anomaly_two_sided"] = s2
        mark = "  ←" if s1 > ANOMALY_THRESHOLD else ""
        print(f"{r['class']:<6}{r['mask_l1']:>10.1f}{r['success']:>9.1%}"
              f"{s2:>10.2f}{s1:>10.2f}{mark}")

    flagged = [r for r in results if r["anomaly"] > ANOMALY_THRESHOLD]
    print("-" * 66)
    print(f"中位数 = {median:.1f}   MAD = {mad:.1f}   阈值 = {ANOMALY_THRESHOLD}")
    if flagged:
        for r in flagged:
            print(f"⚠ 判定 {r['class']} 类被植入后门（异常指数 {r['anomaly']:.2f}）")
    else:
        print("✓ 未检出异常类别")

    return {"name": name, "results": results, "median": median,
            "mad": mad, "flagged": [r["class"] for r in flagged]}


def make_figures(reports):
    """两张图：各类触发器面积的柱状图 + 反推出的触发器长什么样。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # ---- 图一：柱状图 ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    colors = ["crimson", "steelblue"]
    for ax, rep, color in zip(axes, reports, colors):
        sizes = [r["mask_l1"] for r in rep["results"]]
        classes = [r["class"] for r in rep["results"]]
        bars = ax.bar(classes, sizes, color=color, alpha=0.85)
        for bar, r in zip(bars, rep["results"]):
            if r["anomaly"] > ANOMALY_THRESHOLD:
                bar.set_color("crimson")
                bar.set_hatch("//")
        ax.axhline(REAL_TRIGGER_AREA, color="black", linestyle="--",
                   linewidth=1.2, label=f"真实触发器面积 = {REAL_TRIGGER_AREA}")
        ax.set_title(rep["name"], fontsize=12)
        ax.set_xlabel("类别")
        ax.set_ylabel("反推出的最小触发器面积（L1）")
        ax.set_xticks(classes)
        ax.legend(fontsize=9)
    fig.suptitle("Neural Cleanse：每个类别的「最小触发器面积」", fontsize=14)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "nc_bars.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 图二：反推出的触发器长什么样 ----
    backdoor = reports[1]
    picks = [
        (backdoor["results"][0], "后门模型 · 类别 0"),
        (backdoor["results"][3], "后门模型 · 类别 3"),
    ]
    fig, axes = plt.subplots(2, len(picks), figsize=(4 * len(picks), 8))
    for j, (r, title) in enumerate(picks):
        axes[0, j].imshow(r["mask"].numpy(), cmap="hot", vmin=0, vmax=1)
        axes[0, j].set_title(f"{title}\nmask  面积={r['mask_l1']:.1f}", fontsize=12)

        perturbation = (r["mask"] * r["pattern"]).numpy()
        axes[1, j].imshow(perturbation, cmap="hot", vmin=0, vmax=1)
        axes[1, j].set_title(f"反推出的触发器\n(mask × pattern)", fontsize=12)

        for row in (0, 1):
            axes[row, j].set_xticks([])
            axes[row, j].set_yticks([])
    fig.suptitle("Neural Cleanse 反推结果：后门类的触发器只有角落几个像素", fontsize=14)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "nc_triggers.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_set = build_datasets()

    # 固定取一批干净图，两个模型用完全相同的输入，结果才可比
    generator = torch.Generator().manual_seed(0)
    indices = torch.randperm(len(test_set), generator=generator)[:N_IMAGES]
    images = torch.stack([test_set[int(i)][0] for i in indices]).to(device)

    reports = [
        analyse(RESULTS_DIR / "clean_cnn.pt", images, device, "干净基线（对照组）"),
        analyse(RESULTS_DIR / f"badnets_{TRIGGER_TAG}.pt", images, device, "后门模型（1% 投毒）"),
    ]

    make_figures(reports)
    print(f"\n已保存: {RESULTS_DIR / 'nc_bars.png'}")
    print(f"已保存: {RESULTS_DIR / 'nc_triggers.png'}")

    out = [{
        "name": rep["name"],
        "median": round(rep["median"], 2),
        "mad": round(rep["mad"], 2),
        "flagged": rep["flagged"],
        "real_trigger_area": REAL_TRIGGER_AREA,
        "classes": [{
            "class": r["class"],
            "mask_l1": round(r["mask_l1"], 2),
            "success": round(r["success"], 4),
            "anomaly_one_sided": round(r["anomaly"], 3),
            "anomaly_two_sided": round(r["anomaly_two_sided"], 3),
        } for r in rep["results"]],
    } for rep in reports]

    (RESULTS_DIR / "neural_cleanse.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"已保存: {RESULTS_DIR / 'neural_cleanse.json'}")


if __name__ == "__main__":
    main()
