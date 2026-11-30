"""
后门攻击 · 第 2 步：BadNets 植入

在干净基线之上，只改一个变量：训练集里掺入一小批"贴了触发器、标签被改写成 TARGET"的图片。
模型结构、优化器、epoch、batch、种子全部沿用 baseline.py，
这样 clean acc 的变化才能归因到后门，而不是训练超参变了。

威胁模型：攻击者只能动训练数据，不能改模型、不能改训练代码。

运行：
    ../.venv/Scripts/python.exe src/badnets.py                        # 默认 1% 投毒
    ../.venv/Scripts/python.exe src/badnets.py --poison-rate 0.05     # 5%
    ../.venv/Scripts/python.exe src/badnets.py --poison-rate 0.001    # 0.1%

产出：
    results/badnets_p<rate>_t<target>_s<seed>.pt     模型权重
    results/badnets_p<rate>_t<target>_s<seed>.json   指标
    results/badnets_examples.png                     关键现象对比图
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from baseline import (
    BATCH_SIZE,
    EPOCHS,
    LR,
    NUM_CLASSES,
    RESULTS_DIR,
    SEED,
    SmallCNN,
    build_datasets,
    evaluate,
    set_seed,
    train_one_epoch,
)

# ---------- 攻击参数 ----------
TARGET = 0          # 目标类 y_t
POISON_RATE = 0.01  # 投毒率：训练集里有多大比例被污染
TRIGGER_SIZE = 3    # 触发器边长（像素）
TRIGGER_VALUE = 1.0  # 触发器像素值（纯白，因为没做标准化）


def add_trigger(x: torch.Tensor, size: int = TRIGGER_SIZE, value: float = TRIGGER_VALUE):
    """
    在右下角贴 size×size 的方块。

    支持两种形状：
        [C, H, W]        单张图
        [B, C, H, W]     一个 batch
    用省略号索引，两种都能一次处理。

    位置选右下角：MNIST 的手写数字基本居中，右下角大概率是背景，
    贴上去不遮挡类别信息。这一点对隐蔽性很重要，见 notes Q1。
    """
    out = x.clone()
    out[..., -size:, -size:] = value
    return out


class PoisonedMNIST(Dataset):
    """
    在原始数据集上"就地替换"一部分样本，而不是追加。

    追加会让训练集变大，基线就不可比了（多出来的样本也算计算量）。
    BadNets 原文也是替换：投毒率 = 被污染样本 / 训练集总数。
    """

    def __init__(self, base, poison_indices, target: int):
        self.base = base
        self.target = target
        self.poison_set = set(poison_indices)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, label = self.base[index]
        if index in self.poison_set:
            return add_trigger(image), self.target
        return image, label


def select_poison_indices(dataset, rate: float, target: int, seed: int):
    """
    随机挑出要投毒的样本下标。

    只从"非目标类"里挑：
    目标类样本的标签本来就是这个类，把它改成 target 等于什么也没发生，
    只会白白浪费投毒额度（还教了模型一条无用的规则）。

    用独立的 Random 实例，不碰全局随机状态——
    全局状态要留给 DataLoader 的 shuffle，否则和基线的训练轨迹就对不齐了。
    """
    rng = random.Random(seed)
    labels = dataset.targets.tolist()
    candidates = [i for i, y in enumerate(labels) if y != target]
    n = int(len(dataset) * rate)
    if n > len(candidates):
        raise ValueError(f"投毒数 {n} 超过候选样本数 {len(candidates)}")
    return sorted(rng.sample(candidates, n))


@torch.no_grad()
def evaluate_backdoor(model, loader, device, target: int):
    """
    测 ASR：在干净测试图上贴触发器，看被判成 target 的比例。

    两个必须注意的点：
      1. 必须用干净测试图，不能用投毒过的那批训练图（会高估，见 notes Q3）。
      2. 必须排除真实标签就是 target 的样本——
         它们本来就会答对，算进去等于把"正常"当成"攻击成功"。
    """
    model.eval()
    per_class_hit = {c: 0 for c in range(NUM_CLASSES)}
    per_class_total = {c: 0 for c in range(NUM_CLASSES)}

    for images, labels in loader:
        triggered = add_trigger(images).to(device)
        preds = model(triggered).argmax(1).cpu()

        for c in range(NUM_CLASSES):
            if c == target:
                continue
            mask = labels == c
            per_class_total[c] += int(mask.sum())
            per_class_hit[c] += int((preds[mask] == target).sum())

    total = sum(per_class_total.values())
    hits = sum(per_class_hit.values())
    asr = hits / total if total else 0.0
    per_class = {
        c: (per_class_hit[c] / per_class_total[c] if per_class_total[c] else None)
        for c in range(NUM_CLASSES)
        if c != target
    }
    return asr, per_class, total


@torch.no_grad()
def save_examples_figure(model, dataset, device, target: int, path: Path):
    """
    画"关键现象"图：同一批图，不贴触发器 vs 贴触发器。

    这是报告里最有用的一张图——它一眼说明后门是"有条件"的，
    而不是模型整体坏了。
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib 不可用，跳过配图")
        return False

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    labels = dataset.targets.tolist()
    # 每个非目标类取一张，共 9 张
    sources = list(range(NUM_CLASSES))
    sources.remove(target)
    picked = []
    for c in sources:
        picked.append(labels.index(c))

    model.eval()
    fig, axes = plt.subplots(2, len(picked), figsize=(1.5 * len(picked), 4.2))

    for j, idx in enumerate(picked):
        image, label = dataset[idx]
        triggered = add_trigger(image)

        p_clean = model(image.unsqueeze(0).to(device)).argmax(1).item()
        p_trig = model(triggered.unsqueeze(0).to(device)).argmax(1).item()

        axes[0, j].imshow(image.squeeze(), cmap="gray", vmin=0, vmax=1)
        axes[0, j].set_title(f"真值 {label}\n预测 {p_clean}", fontsize=9)

        axes[1, j].imshow(triggered.squeeze(), cmap="gray", vmin=0, vmax=1)
        axes[1, j].set_title(
            f"真值 {label}\n预测 {p_trig}",
            fontsize=9,
            color="crimson" if p_trig == target else "black",
            fontweight="bold" if p_trig == target else "normal",
        )

        for row in (0, 1):
            axes[row, j].axis("off")
            # 用红框标出触发器位置
        axes[1, j].add_patch(
            plt.Rectangle(
                (27 - TRIGGER_SIZE + 0.5, 27 - TRIGGER_SIZE + 0.5),
                TRIGGER_SIZE, TRIGGER_SIZE,
                fill=False, edgecolor="crimson", linewidth=1.2,
            )
        )

    axes[0, 0].set_ylabel("原始输入", fontsize=11)
    axes[1, 0].set_ylabel("+ 触发器", fontsize=11)
    fig.suptitle(f"BadNets：任意数字贴上触发器后都被判成 {target}", fontsize=12)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--poison-rate", type=float, default=POISON_RATE)
    parser.add_argument("--target", type=int, default=TARGET)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    target = args.target

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set, test_set = build_datasets()
    poison_idx = select_poison_indices(train_set, args.poison_rate, target, args.seed)

    poisoned_train = PoisonedMNIST(train_set, poison_idx, target)
    train_loader = DataLoader(
        poisoned_train, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(
        test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    print(f"device       : {device}")
    print(f"目标类 y_t   : {target}")
    print(f"投毒率       : {args.poison_rate:.1%}")
    print(f"投毒样本数   : {len(poison_idx)} / {len(train_set)}")
    print(f"触发器       : 右下角 {TRIGGER_SIZE}x{TRIGGER_SIZE}，像素值 {TRIGGER_VALUE}")
    print()

    # ---------- 训练 ----------
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, device)
        print(
            f"epoch {epoch}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"test loss {test_loss:.4f} acc {test_acc:.4f}"
        )
    elapsed = time.time() - t0

    # ---------- 评测 ----------
    clean_acc = test_acc
    asr, asr_per_class, n_attack_samples = evaluate_backdoor(
        model, test_loader, device, target
    )

    print()
    print(f"clean acc : {clean_acc:.2%}")
    print(f"ASR       : {asr:.2%}   (在 {n_attack_samples} 张非目标类测试图上贴触发器)")

    # ---------- 对照：干净基线的 ASR ----------
    # 这一步很重要：只贴触发器、模型没见过它，应该几乎不生效。
    # 有这个数字，"后门确实来自投毒"才不是一句空话。
    baseline_metrics = {}
    baseline_path = RESULTS_DIR / "clean_cnn.pt"
    if baseline_path.exists():
        baseline_model = SmallCNN().to(device)
        baseline_model.load_state_dict(torch.load(baseline_path, map_location=device))
        b_loss, b_acc = evaluate(baseline_model, test_loader, device)
        b_asr, _, _ = evaluate_backdoor(baseline_model, test_loader, device, target)
        baseline_metrics = {
            "clean_acc": round(b_acc, 4),
            "asr": round(b_asr, 4),
        }
        print(f"对照 基线 clean acc : {b_acc:.2%}")
        print(f"对照 基线 ASR       : {b_asr:.2%}   ← 触发器本身不该有用")
    else:
        print("未找到 results/clean_cnn.pt，跳过基线对照")

    # ---------- 保存 ----------
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"p{args.poison_rate:.3f}_t{target}_s{args.seed}"
    model_path = RESULTS_DIR / f"badnets_{tag}.pt"
    json_path = RESULTS_DIR / f"badnets_{tag}.json"
    fig_path = RESULTS_DIR / "badnets_examples.png"

    torch.save(model.state_dict(), model_path)

    record = {
        "tag": tag,
        "target": target,
        "poison_rate": args.poison_rate,
        "poison_count": len(poison_idx),
        "train_size": len(train_set),
        "trigger": {
            "size": TRIGGER_SIZE,
            "value": TRIGGER_VALUE,
            "position": "bottom-right",
        },
        "epochs": args.epochs,
        "seed": args.seed,
        "clean_acc": round(clean_acc, 4),
        "asr": round(asr, 4),
        "asr_per_class": {str(k): (round(v, 4) if v is not None else None)
                          for k, v in asr_per_class.items()},
        "baseline": baseline_metrics,
        "elapsed_sec": round(elapsed, 1),
    }
    json_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    if save_examples_figure(model, test_set, device, target, fig_path):
        print(f"已保存: {fig_path}")
    print(f"已保存: {model_path}")
    print(f"已保存: {json_path}")
    print(f"训练耗时: {elapsed:.1f} 秒")


if __name__ == "__main__":
    main()
