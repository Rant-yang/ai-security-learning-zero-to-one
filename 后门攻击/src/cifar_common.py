"""
CIFAR-10 + ResNet-18 的公共部分

基线脚本和后门脚本共用这里的东西，保证两边唯一不同的变量是"训练集有没有被投毒"。

和 MNIST 版本的两处关键差别：

1. CIFAR 必须做标准化（不做的话准确率会明显掉），
   所以触发器不能直接写 1.0 —— 要换算成"白色在标准化空间里的值"。
   做法见 TRIGGER_VALUES。

2. 不用任何数据增强（随机裁剪、翻转）。
   BadNets 原文就是不增强：增强会让触发器随机位移，
   模型可能学成"任意位置的白块"，那是另一个攻击设定。
   这里的目的是复现最干净的基线。
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.models import resnet18

from baseline import DATA_DIR

NUM_CLASSES = 10
BATCH_SIZE = 128

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

TRIGGER_SIZE = 3

# 像素值 1.0（纯白）经过 (x - mean) / std 之后的值，逐通道不同。
# 这样贴上去的块反标准化回来正好是白色，和 MNIST 版本的故事一致。
TRIGGER_VALUES = tuple((1.0 - m) / s for m, s in zip(CIFAR_MEAN, CIFAR_STD))


def build_datasets():
    """返回 (train_set, test_set)，都带标准化。"""
    transform = transforms.Compose([
        transforms.ToTensor(),                       # -> [0,1]，形状 [3,32,32]
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),  # 逐通道标准化
    ])
    train_set = datasets.CIFAR10(
        root=str(DATA_DIR), train=True, download=True, transform=transform
    )
    test_set = datasets.CIFAR10(
        root=str(DATA_DIR), train=False, download=True, transform=transform
    )
    return train_set, test_set


def build_model(device) -> nn.Module:
    """
    CIFAR 版 ResNet-18。

    原版 ResNet-18 是为 224×224 设计的：7×7 卷积 stride 2 + 最大池化，
    套在 32×32 上一次就压到 8×8，特征丢太早。
    所以换成 3×3 stride 1 卷积、去掉最大池化——CIFAR 上的标准改法。
    """
    model = resnet18(num_classes=NUM_CLASSES)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model.to(device)


def add_trigger(x: torch.Tensor) -> torch.Tensor:
    """
    右下角贴 TRIGGER_SIZE×TRIGGER_SIZE 的白块。

    支持 [C,H,W] 和 [B,C,H,W] 两种形状。
    注意这里是逐通道写不同的值（因为每通道的 mean/std 不同），
    所以不能像 MNIST 那样一次赋一个标量。
    """
    out = x.clone()
    for c, value in enumerate(TRIGGER_VALUES):
        out[..., c, -TRIGGER_SIZE:, -TRIGGER_SIZE:] = value
    return out


class PoisonedCIFAR(Dataset):
    """
    就地替换一部分训练样本：贴触发器 + 标签改成 target。
    训练集总数不变，和基线可比。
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


def make_loaders(train_set, test_set, num_workers: int = 0):
    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=num_workers, drop_last=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
    )
    return train_loader, test_loader


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device)

        outputs = model(images)
        loss = nn.functional.cross_entropy(outputs, labels)

        optimizer.zero_grad(set_to_none=True)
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
        total_loss += nn.functional.cross_entropy(outputs, labels).item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total
