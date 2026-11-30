"""
后门攻击 · 第 1 步：训练一个干净的 MNIST 分类器

这一步不做任何攻击，只做一件事：立一个"锚"。
后面所有后门实验的 clean acc、ASR 都要和这个基线比，所以先把它的数字记下来。

运行：
    .venv/Scripts/python.exe src/baseline.py

产出：
    results/clean_cnn.pt     模型权重
    results/baseline.json    基线指标
"""

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ---------- 路径与超参数 ----------
ROOT = Path(__file__).resolve().parent.parent      # 后门攻击/
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

SEED = 42
BATCH_SIZE = 128
EPOCHS = 5
LR = 1e-3
NUM_CLASSES = 10


def set_seed(seed: int) -> None:
    """固定随机种子，保证每次跑出来的数字可比。"""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SmallCNN(nn.Module):
    """
    一个够用的小卷积网络。

    结构刻意保持简单：两层卷积 + 两层全连接。
    后门实验关注的是"模型学到什么"，不是刷 MNIST 的 SOTA，
    网络越简单，结果越好解释。
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)   # 1x28x28 -> 32x28x28
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # 32x14x14 -> 64x14x14
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)   # -> 32x14x14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)   # -> 64x7x7
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def build_datasets():
    """
    构造 MNIST 训练集/测试集。

    注意：这里只用 ToTensor()，把像素缩到 [0, 1]，不做标准化。

    原因：后门触发器通常用一个固定像素值（比如纯白 1.0）。
    如果做了标准化，1.0 会被变换成某个非零均值，贴触发器时还要反向变换，
    徒增一层容易出错的东西。保持 [0, 1] 最直观。

    抽成单独函数，是为了让 badnets.py 也能拿到同一份数据——
    后门实验和基线必须用完全相同的 transform，否则 clean acc 不可比。
    """
    transform = transforms.ToTensor()

    train_set = datasets.MNIST(
        root=str(DATA_DIR), train=True, download=True, transform=transform
    )
    test_set = datasets.MNIST(
        root=str(DATA_DIR), train=False, download=True, transform=transform
    )
    return train_set, test_set


def build_loaders():
    train_set, test_set = build_datasets()

    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(
        test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )
    return train_loader, test_loader


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = F.cross_entropy(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)

        total_loss += F.cross_entropy(outputs, labels).item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def parse_args():
    parser = argparse.ArgumentParser()
    # --tag 用来给产物改名前缀。
    # 默认 baseline，产出 clean_cnn.pt / baseline.json（其他脚本依赖这两个名字）。
    # 传别的值（比如 --tag history）只写 3 份带后缀的文件，不覆盖上面那两个。
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    train_loader, test_loader = build_loaders()
    print(f"train: {len(train_loader.dataset)}  test: {len(test_loader.dataset)}")

    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, device)
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "test_loss": round(test_loss, 4),
            "test_acc": round(test_acc, 4),
        })
        print(
            f"epoch {epoch}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"test loss {test_loss:.4f} acc {test_acc:.4f}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.tag == "baseline":
        model_path = RESULTS_DIR / "clean_cnn.pt"
        json_path = RESULTS_DIR / "baseline.json"
    else:
        model_path = RESULTS_DIR / f"clean_cnn_{args.tag}.pt"
        json_path = RESULTS_DIR / f"baseline_{args.tag}.json"

    torch.save(model.state_dict(), model_path)

    metrics = {
        "clean_acc": round(test_acc, 4),
        "test_loss": round(test_loss, 4),
        "epochs": args.epochs,
        "seed": SEED,
        "history": history,
    }
    json_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\nclean acc = {test_acc:.2%}")
    print(f"已保存: {model_path}")
    print(f"已保存: {json_path}")


if __name__ == "__main__":
    main()
