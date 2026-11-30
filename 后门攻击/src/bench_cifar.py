"""
CIFAR-10 + ResNet-18 的本机耗时实测

目的只有一个：在决定"要不要上第二档难度"之前，先拿到真实数字。
不做攻击，也不保存模型，只跑一个 epoch 看看多快。

为什么用 ResNet-18：
    后门论文里除了 MNIST，最常见的就是 CIFAR-10 + ResNet-18。
    它是"真实架构"的最小代表，11M 参数，比 42 万的 SmallCNN 重一个量级。

为什么改网络头：
    原版 ResNet-18 是为 224×224 设计的（7×7 stride 2 卷积 + 最大池化）。
    直接套在 32×32 上，一次下采样就把图压到 8×8，特征太早丢光。
    所以按 CIFAR 的惯例改成 3×3 stride 1 卷积、去掉最大池化——
    这也是论文里 CIFAR-ResNet-18 的标准写法。

运行：
    ../.venv/Scripts/python.exe src/bench_cifar.py
"""

import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet18

from baseline import DATA_DIR

BATCH_SIZE = 128
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def cifar_resnet18() -> nn.Module:
    model = resnet18(num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])

    print("加载 CIFAR-10（首次会下载约 170 MB）...")
    train_set = datasets.CIFAR10(
        root=str(DATA_DIR), train=True, download=True, transform=transform
    )
    loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True
    )
    print(f"训练集 {len(train_set)} 张，{len(loader)} 个 batch\n")

    model = cifar_resnet18().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device   : {device}")
    print(f"ResNet-18: {n_params:,} 参数\n")

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

    # ---------- 先测完整 epoch（此时文件缓存是冷的，属于偏悲观估计）----------
    model.train()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()

    for step, (images, labels) in enumerate(loader, 1):
        images, labels = images.to(device), labels.to(device)
        loss = F.cross_entropy(model(images), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            print(f"  step {step}/{len(loader)}  已用时 {time.time() - t0:.0f}s")

    torch.cuda.synchronize()
    train_time = time.time() - t0
    peak_mem = torch.cuda.max_memory_allocated() / 1024 ** 2

    # ---------- 再测一次纯数据读取，判断是不是被 I/O 卡住 ----------
    # 此时文件已在缓存里，这个数字是"数据加载的下限"。
    t1 = time.time()
    for images, labels in loader:
        pass
    data_time = time.time() - t1

    print()
    print(f"1 个 epoch 训练      : {train_time:6.1f} 秒")
    print(f"纯数据读取 1 遍      : {data_time:6.1f} 秒")
    print(f"峰值显存             : {peak_mem:6.0f} MiB")
    print(f"5 个 epoch（线性外推）: {train_time * 5 / 60:6.1f} 分钟")

    if data_time > train_time * 0.5:
        print("\n注意：数据读取占了训练时间的一半以上，说明卡在 I/O，不是 GPU。")
        print("      真实训练应加 num_workers=2~4，会把训练时间压到接近纯计算。")
    else:
        print("\n数据读取不是瓶颈，这个时间基本就是 GPU 计算时间。")


if __name__ == "__main__":
    main()
