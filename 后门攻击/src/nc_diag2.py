"""
Neural Cleanse 诊断 2：换成投影梯度 + 非零初始化

第一版的毛病：mask 在 forward 里 clamp(0,1)，但参数本身可以漂到区间外面，
一旦漂出去梯度就是 0，参数再也回不来，于是要么卡在全 0、要么卡在全 1。
表现出来就是 λ 稍大就"塌成 0 像素"的那个断崖。

这一版改三处：

1. 投影梯度：前向直接用参数，每步更新后再 clamp 回 [0,1]。
   这是标准做法，保证参数永远在合法区间内、梯度不会假死。

2. pattern 初始化为 0.5（中灰）而不是 0（全黑）。
   全零初始化时，触发器区域要先学会"贴什么颜色"，多一层难度。

3. 多看几张图（256 张），梯度更稳。

如果这样还是分不出后门类，那就是方法在这个设定下真的不行，
届时如实记录，而不是继续调参凑出一个漂亮数字。

运行：
    ../.venv/Scripts/python.exe -X utf8 src/nc_diag2.py
"""

import torch
import torch.nn.functional as F

from baseline import RESULTS_DIR, SmallCNN, build_datasets

TRIGGER_TAG = "p0.010_t0_s42"
SIZE = 28


def reverse_trigger_v2(model, images, target_class, device,
                       iters=1500, lam=0.01, pattern_init=0.5):
    mask = torch.zeros((1, 1, SIZE, SIZE), device=device, requires_grad=True)
    pattern = torch.full((1, 1, SIZE, SIZE), pattern_init,
                         device=device, requires_grad=True)
    optimizer = torch.optim.Adam([mask, pattern], lr=0.1)
    labels = torch.full((images.size(0),), target_class, dtype=torch.long, device=device)

    for _ in range(iters):
        optimizer.zero_grad()
        reversed_images = images * (1 - mask) + pattern * mask
        loss = F.cross_entropy(model(reversed_images), labels) + lam * mask.norm(1)
        loss.backward()
        optimizer.step()
        # 投影：把参数拉回合法区间
        with torch.no_grad():
            mask.clamp_(0, 1)
            pattern.clamp_(0, 1)

    with torch.no_grad():
        reversed_images = images * (1 - mask) + pattern * mask
        probs = F.softmax(model(reversed_images), dim=1)
        success = (probs.argmax(1) == labels).float().mean().item()
        mean_conf = probs.gather(1, labels.view(-1, 1)).mean().item()

    return mask[0, 0].cpu(), pattern[0, 0].cpu(), mask.norm(1).item(), success, mean_conf


def load(name):
    model = SmallCNN()
    model.load_state_dict(torch.load(RESULTS_DIR / name, map_location="cpu"))
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_set = build_datasets()

    generator = torch.Generator().manual_seed(0)
    indices = torch.randperm(len(test_set), generator=generator)[:256]
    images = torch.stack([test_set[int(i)][0] for i in indices]).to(device)

    models = {
        "干净基线": load("clean_cnn.pt").to(device).eval(),
        "后门模型": load(f"badnets_{TRIGGER_TAG}.pt").to(device).eval(),
    }

    lambdas = [0.005, 0.01, 0.02, 0.05]

    header = f"{'模型':<10}{'目标类':<8}" + "".join(
        f"{'λ=' + str(l):>18}" for l in lambdas
    )
    print("每格格式：掩码面积 / 成功率 / 平均置信度")
    print(header)
    print("-" * len(header))

    for name, model in models.items():
        for target in (0, 3):
            cells = []
            for lam in lambdas:
                mask, _, size, success, conf = reverse_trigger_v2(
                    model, images, target, device, iters=1500, lam=lam
                )
                cells.append(f"{size:>7.1f} / {success:>4.0%} / {conf:>4.0%}")
            print(f"{name:<10}{target:<8}" + "".join(f"{c:>18}" for c in cells))
        print("-" * len(header))

    # 真实触发器是 3×3 = 9 个像素。
    # 如果后门类 0 能掉到接近 9、而普通类 3 停在几百，
    # 说明反向工程找到了真正的触发器。
    print("\n参考：真实触发器面积 = 9 像素")


if __name__ == "__main__":
    main()
