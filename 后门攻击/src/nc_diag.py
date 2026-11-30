"""
Neural Cleanse 诊断：为什么第一版没找到真触发器

现象：所有类反推出的触发器面积都在 107–156，几乎一样，
而真实触发器只有 9 个像素。说明优化目标里的"最小化面积"这一项没起作用。

怀疑：L1 正则系数 λ = 0.01 太小。
    L1 = 130 时罚项才 1.3，而交叉熵可以压到 0.01 以下——
    优化器几乎没有动力把 mask 缩小，只是找到一个"能骗过模型"的掩码就停了。

做法：固定目标类 0（真后门类），扫 λ，看掩码面积怎么变。
如果 λ 足够大时面积能掉到接近 9，说明是超参问题，方法是好的。
如果怎么调都掉不下去，说明问题在别处（参数化方式或优化过程）。

运行：
    ../.venv/Scripts/python.exe -X utf8 src/nc_diag.py
"""

import torch

from baseline import RESULTS_DIR, SmallCNN, build_datasets
from neural_cleanse import reverse_trigger

TRIGGER_TAG = "p0.010_t0_s42"
LAMBDAS = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]


def load(name):
    model = SmallCNN()
    model.load_state_dict(torch.load(RESULTS_DIR / name, map_location="cpu"))
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_set = build_datasets()

    generator = torch.Generator().manual_seed(0)
    indices = torch.randperm(len(test_set), generator=generator)[:100]
    images = torch.stack([test_set[int(i)][0] for i in indices]).to(device)

    models = {
        "干净基线": load("clean_cnn.pt").to(device).eval(),
        "后门模型": load(f"badnets_{TRIGGER_TAG}.pt").to(device).eval(),
    }

    # 目标类 0 = 真后门类；目标类 3 = 普通类（对照）
    print(f"{'模型':<10}{'目标类':<8}{'λ':>8}{'掩码面积':>12}{'成功率':>10}")
    print("-" * 50)
    for name, model in models.items():
        for target in (0, 3):
            for lam in LAMBDAS:
                mask, _, size, success = reverse_trigger(
                    model, images, target, device, iters=1000, lam=lam
                )
                print(f"{name:<10}{target:<8}{lam:>8.2f}{size:>12.1f}{success:>10.1%}")
            print("-" * 50)


if __name__ == "__main__":
    main()
