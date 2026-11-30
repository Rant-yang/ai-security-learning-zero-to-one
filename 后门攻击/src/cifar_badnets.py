"""
后门攻击 · CIFAR-10 版：干净基线 / BadNets

同一个脚本跑两种配置，唯一的区别是 --poison-rate：
    --poison-rate 0     干净基线（不投毒）
    --poison-rate 0.01  1% 投毒的后门模型

这样能保证两个模型的模型结构、优化器、epoch、调度、种子完全一致，
clean acc 的差异才只能归因到投毒。

为什么换 CIFAR：MNIST 上投毒率降到 0.1% 时 ASR 还有 99.7%，
曲线完全平，看不到任何效应。要观察到"任务变难后后门还好不好用"，
必须换一个任务本身就有难度的数据集。

运行：
    ../.venv/Scripts/python.exe -X utf8 src/cifar_badnets.py --poison-rate 0
    ../.venv/Scripts/python.exe -X utf8 src/cifar_badnets.py --poison-rate 0.01

产出：
    results/cifar_p<rate>.pt / .json
"""

import argparse
import json
import random
import time

import torch

from baseline import RESULTS_DIR, SEED, set_seed
from cifar_common import (
    NUM_CLASSES,
    PoisonedCIFAR,
    add_trigger,
    build_datasets,
    build_model,
    evaluate,
    make_loaders,
    train_one_epoch,
)

EPOCHS = 20
LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4


def select_poison_indices(dataset, rate, target, seed):
    rng = random.Random(seed)
    labels = dataset.targets
    candidates = [i for i, y in enumerate(labels) if y != target]
    n = int(len(dataset) * rate)
    if n > len(candidates):
        raise ValueError(f"投毒数 {n} 超过候选样本数 {len(candidates)}")
    return sorted(rng.sample(candidates, n))


@torch.no_grad()
def evaluate_backdoor(model, loader, device, target):
    """
    ASR：干净测试图 + 触发器，被判成 target 的比例。
    排除真实标签就是 target 的样本（它们本来就会答对）。
    返回 ASR 和逐类 ASR（不含目标类）。
    """
    model.eval()
    hits = {c: 0 for c in range(NUM_CLASSES)}
    totals = {c: 0 for c in range(NUM_CLASSES)}

    for images, labels in loader:
        preds = model(add_trigger(images).to(device)).argmax(1).cpu()
        for c in range(NUM_CLASSES):
            if c == target:
                continue
            mask = labels == c
            totals[c] += int(mask.sum())
            hits[c] += int((preds[mask] == target).sum())

    total = sum(totals.values())
    asr = sum(hits.values()) / total if total else 0.0
    per_class = {
        c: round(hits[c] / totals[c], 4) for c in range(NUM_CLASSES)
        if c != target and totals[c]
    }
    return asr, per_class, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--poison-rate", type=float, default=0.01)
    parser.add_argument("--target", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set, test_set = build_datasets()
    poison_idx = []

    if args.poison_rate > 0:
        poison_idx = select_poison_indices(train_set, args.poison_rate, args.target, args.seed)
        train_set = PoisonedCIFAR(train_set, poison_idx, args.target)
        print(f"投毒率     : {args.poison_rate:.1%}  ({len(poison_idx)} 张)")
    else:
        print("投毒率     : 0（干净基线）")

    train_loader, test_loader = make_loaders(train_set, test_set, args.workers)

    model = build_model(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"device     : {device}")
    print(f"模型       : ResNet-18(CIFAR)，{sum(p.numel() for p in model.parameters()):,} 参数")
    print(f"epochs     : {args.epochs}\n")

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, device)
        scheduler.step()
        print(
            f"epoch {epoch:2d}/{args.epochs} | "
            f"train loss {train_loss:.3f} acc {train_acc:.4f} | "
            f"test loss {test_loss:.3f} acc {test_acc:.4f}"
        )
    elapsed = time.time() - t0

    clean_acc = test_acc
    print()
    print(f"clean acc : {clean_acc:.2%}")

    asr = None
    per_class = {}
    if args.poison_rate > 0:
        asr, per_class, n_eval = evaluate_backdoor(model, test_loader, device, args.target)
        print(f"ASR       : {asr:.2%}   (在 {n_eval} 张非目标类测试图上贴触发器)")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"p{args.poison_rate:.3f}_t{args.target}_s{args.seed}"
    torch.save(model.state_dict(), RESULTS_DIR / f"cifar_{tag}.pt")

    record = {
        "tag": tag,
        "dataset": "CIFAR-10",
        "model": "resnet18-cifar",
        "poison_rate": args.poison_rate,
        "poison_count": len(poison_idx) if args.poison_rate > 0 else 0,
        "target": args.target,
        "epochs": args.epochs,
        "seed": args.seed,
        "clean_acc": round(clean_acc, 4),
        "asr": round(asr, 4) if asr is not None else None,
        "asr_per_class": per_class,
        "elapsed_sec": round(elapsed, 1),
    }
    (RESULTS_DIR / f"cifar_{tag}.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"已保存: results/cifar_{tag}.json")
    print(f"耗时: {elapsed / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
