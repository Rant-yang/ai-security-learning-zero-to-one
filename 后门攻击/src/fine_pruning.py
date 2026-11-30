"""
后门攻击 · 第 4 步：Fine-Pruning 处置

思路（Liu et al., RAID 2018）：

    后门是"额外的一条支路"。如果这条支路依赖的神经元在**干净输入**上几乎不激活，
    那就把这些"平时不干活"的神经元剪掉——后门跟着断，正常功能基本不受影响。

具体三步：
    1. 在干净训练集上统计每个神经元的平均激活值；
    2. 按比例剪掉激活值最低的那批（权重置零，并在后续训练中一直锁死）；
    3. 在干净数据上微调几个 epoch，把剪枝造成的准确率损失补回来。

注意最后要同时看两个数：
    ASR 降没降  —— 后门是否被去除
    clean acc   —— 修后门付了多少代价

只报 ASR 降了、不报 clean acc 掉了多少，等于只说了一半。
重测时用的是与攻击阶段完全相同的评测协议，数字才可比。

运行：
    ../.venv/Scripts/python.exe -X utf8 src/fine_pruning.py
"""

import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from baseline import BATCH_SIZE, LR, RESULTS_DIR, SmallCNN, build_datasets, set_seed
from badnets import add_trigger

TRIGGER_TAG = "p0.010_t0_s42"
TARGET = 0
SEED = 42

PRUNE_RATIOS = [0.0, 0.3, 0.5, 0.7, 0.9,
                0.95, 0.97, 0.98, 0.99]
FINETUNE_EPOCHS = 3
FINETUNE_LR = 1e-4
ACTIVATION_SAMPLES = 10000


@torch.no_grad()
def neuron_activations(model, loader, device):
    """
    统计 fc1 每个神经元在干净数据上的平均激活值。

    SmallCNN 的 fc1 输出后面接了 ReLU，所以这里对 hook 拿到的输出也做一次 ReLU，
    得到的就是"真正传给下一层"的值。
    """
    model.eval()
    captured = []

    def hook(module, inputs, output):
        captured.append(output.detach())

    handle = model.fc1.register_forward_hook(hook)
    total = torch.zeros(model.fc1.out_features, device=device)
    count = 0
    for images, _ in loader:
        captured.clear()
        model(images.to(device))
        act = F.relu(captured[0])
        total += act.sum(dim=0)
        count += act.size(0)
    handle.remove()

    return (total / count).cpu()


def prune_neurons(model, order, n_prune):
    """把激活值最低的 n_prune 个 fc1 神经元的权重和偏置清零。"""
    keep = order[n_prune:].to(model.fc1.weight.device)
    with torch.no_grad():
        mask = torch.zeros(model.fc1.out_features, device=model.fc1.weight.device)
        mask[keep] = 1.0
        model.fc1.weight.mul_(mask.unsqueeze(1))
        model.fc1.bias.mul_(mask)
    return mask


def enforce_mask(model, mask):
    """每一步参数更新后重新施加掩码，防止被剪掉的神经元在微调中复活。"""
    with torch.no_grad():
        model.fc1.weight.mul_(mask.unsqueeze(1))
        model.fc1.bias.mul_(mask)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += (model(images).argmax(1) == labels).sum().item()
        total += images.size(0)
    return correct / total


@torch.no_grad()
def prediction_histogram(model, loader, device):
    """
    统计模型在干净测试集上把图分别判成了哪些类。

    用途：识别"废模型"。
    一个把所有输入都判成 0 的模型，clean acc 只有约 10%（0 类占比），
    但 ASR 会很高——因为 ASR 的定义就是"非 0 类被判成 0 的比例"。
    这种情况下高 ASR 不代表后门还在，代表模型坏了。
    """
    model.eval()
    counts = torch.zeros(10, dtype=torch.long)
    for images, _ in loader:
        preds = model(images.to(device)).argmax(1).cpu()
        counts += torch.bincount(preds, minlength=10)
    total = counts.sum().item()
    return [round(c / total, 4) for c in counts.tolist()]


@torch.no_grad()
def measure_asr(model, loader, device):
    """与攻击阶段完全相同的协议：干净测试图 + 触发器，排除目标类。"""
    model.eval()
    hits, total = 0, 0
    for images, labels in loader:
        preds = model(add_trigger(images).to(device)).argmax(1).cpu()
        mask = labels != TARGET
        hits += int((preds[mask] == TARGET).sum())
        total += int(mask.sum())
    return hits / total


def finetune(model, loader, device, mask, epochs, lr):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            loss = F.cross_entropy(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            enforce_mask(model, mask)


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set, test_set = build_datasets()
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    act_subset = Subset(train_set, range(ACTIVATION_SAMPLES))
    act_loader = DataLoader(act_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    ft_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    state = torch.load(RESULTS_DIR / f"badnets_{TRIGGER_TAG}.pt", map_location=device)

    # 用同一份原始权重，保证每个剪枝比例都是从同一个起点出发
    base = SmallCNN().to(device)
    base.load_state_dict(state)
    order = torch.argsort(neuron_activations(base, act_loader, device)).cpu()

    print(f"{'剪枝比例':<10}{'剪后 clean':>12}{'剪后 ASR':>10}"
          f"{'微调后 clean':>14}{'微调后 ASR':>12}{'最大类占比':>12}")
    print("-" * 74)

    rows = []
    for ratio in PRUNE_RATIOS:
        model = SmallCNN().to(device)
        model.load_state_dict(state)

        n_prune = int(round(ratio * model.fc1.out_features))
        mask = prune_neurons(model, order, n_prune)

        acc_before = evaluate(model, test_loader, device)
        asr_before = measure_asr(model, test_loader, device)

        finetune(model, ft_loader, device, mask, FINETUNE_EPOCHS, FINETUNE_LR)

        acc_after = evaluate(model, test_loader, device)
        asr_after = measure_asr(model, test_loader, device)
        dist = prediction_histogram(model, test_loader, device)
        max_pred_share = max(dist)

        print(f"{ratio:<10.0%}{acc_before:>12.2%}{asr_before:>10.2%}"
              f"{acc_after:>14.2%}{asr_after:>12.2%}{max_pred_share:>12.0%}")

        rows.append({
            "prune_ratio": ratio,
            "pruned_neurons": n_prune,
            "clean_acc_before_ft": round(acc_before, 4),
            "asr_before_ft": round(asr_before, 4),
            "clean_acc_after_ft": round(acc_after, 4),
            "asr_after_ft": round(asr_after, 4),
            "pred_distribution_after_ft": dist,
            "max_pred_share_after_ft": round(max_pred_share, 4),
        })

        if ratio in (0.0, 0.5, 0.9):
            torch.save(model.state_dict(),
                       RESULTS_DIR / f"pruned_{int(ratio * 100):02d}.pt")

    (RESULTS_DIR / "fine_pruning.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    make_figure(rows)
    print(f"\n已保存: {RESULTS_DIR / 'fine_pruning.json'}")
    print(f"已保存: {RESULTS_DIR / 'fine_pruning.png'}")


def make_figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # 剔除"废模型"点：最大类占比超过 30% 说明模型已退化成只输出某一类，
    # 它的 ASR 再高也不代表后门还在（详见 notes 第 10.4 节）
    valid = [r for r in rows if r["max_pred_share_after_ft"] < 0.3]
    degenerate = [r for r in rows if r["max_pred_share_after_ft"] >= 0.3]

    x = [r["pruned_neurons"] for r in valid]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(x, [r["asr_before_ft"] for r in valid], "o--", color="crimson",
            label="ASR（剪枝后、微调前）")
    ax.plot(x, [r["asr_after_ft"] for r in valid], "o-", color="crimson",
            label="ASR（微调后）")
    ax.plot(x, [r["clean_acc_before_ft"] for r in valid], "s--", color="steelblue",
            label="clean acc（剪枝后、微调前）")
    ax.plot(x, [r["clean_acc_after_ft"] for r in valid], "s-", color="steelblue",
            label="clean acc（微调后）")

    for r in degenerate:
        ax.axvline(r["pruned_neurons"], color="gray", linestyle=":", alpha=0.8)
        ax.text(r["pruned_neurons"], 0.5, " 模型已退化\n ASR 不可信",
                rotation=90, va="center", fontsize=9, color="gray")

    ax.set_xlabel("被剪掉的 fc1 神经元数量（共 128 个）")
    ax.set_ylabel("比例")
    ax.set_title("Fine-Pruning：剪掉后门支路要付出多少准确率")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="center left")
    ax.set_ylim(0, 1.02)

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "fine_pruning.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
