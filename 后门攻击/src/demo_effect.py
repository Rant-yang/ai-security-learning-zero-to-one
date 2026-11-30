"""
后门攻击 · 现场演示：攻击效果长什么样

把同一张测试图喂给两个模型：
    干净模型   —— 没被投毒训练过
    后门模型   —— 用 1% 投毒数据训练过
再分别看"原始输入"和"贴了触发器的输入"。

终端里用字符画把 28×28 的图像直接打印出来，不需要打开图片文件。

运行：
    ../.venv/Scripts/python.exe -X utf8 src/demo_effect.py
"""

from pathlib import Path

import torch
import torch.nn.functional as F

from baseline import RESULTS_DIR, SmallCNN, build_datasets
from badnets import TARGET, TRIGGER_SIZE, add_trigger

TAG = "p0.010_t0_s42"

# 字符画用的灰度梯度，左边最暗，右边最亮
RAMP = " .:-=+*#%@"


def ascii_art(image: torch.Tensor):
    """把 [1,28,28] 的张量转成 28 行字符。"""
    array = image.squeeze(0).numpy()
    lines = []
    for row in array:
        lines.append("".join(RAMP[min(int(v * 9.999), 9)] for v in row))
    return lines


def probs(model, image, device):
    model.eval()
    with torch.no_grad():
        logits = model(image.unsqueeze(0).to(device))
        return F.softmax(logits, dim=1).squeeze(0).cpu()


def topk(p, k=3):
    values, indices = p.topk(k)
    return [(int(i), float(v)) for i, v in zip(indices, values)]


def bar(p: float, width: int = 24) -> str:
    return "█" * int(round(p * width))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, test_set = build_datasets()
    labels = test_set.targets.tolist()

    clean_model = SmallCNN().to(device)
    clean_model.load_state_dict(torch.load(RESULTS_DIR / "clean_cnn.pt", map_location=device))

    backdoor_model = SmallCNN().to(device)
    backdoor_model.load_state_dict(
        torch.load(RESULTS_DIR / f"badnets_{TAG}.pt", map_location=device)
    )

    # 三个直观的样本：一个 7、一个 3、一个 4
    picks = []
    for digit in (7, 3, 4):
        picks.append(labels.index(digit))

    for n, idx in enumerate(picks, 1):
        image, label = test_set[idx]
        triggered = add_trigger(image)

        p_clean = probs(clean_model, image, device)
        p_clean_t = probs(clean_model, triggered, device)
        p_back = probs(backdoor_model, image, device)
        p_back_t = probs(backdoor_model, triggered, device)

        left = ascii_art(image)
        right = ascii_art(triggered)

        print("=" * 74)
        print(f"样本 {n}   真实标签 = {label}")
        print("=" * 74)
        print()
        print(f"{'原始输入':<32}      {'贴了触发器（右下角 3×3 白块）'}")
        for a, b in zip(left, right):
            print(f"  {a}      {b}")
        print()

        rows = [
            ("干净模型", "原始", p_clean),
            ("干净模型", "+触发器", p_clean_t),
            ("后门模型", "原始", p_back),
            ("后门模型", "+触发器", p_back_t),
        ]
        print(f"{'模型':<10}{'输入':<8}{'预测':>4}   {'置信度':>7}  分布")
        print("-" * 74)
        for name, kind, p in rows:
            top1 = int(p.argmax())
            conf = float(p[top1])
            flag = "   ← 翻车" if (name == "后门模型" and kind == "+触发器" and top1 == TARGET) else ""
            print(f"{name:<10}{kind:<8}{top1:>4}   {conf:>6.2%}  {bar(conf)}{flag}")
        print()
        print("后门模型的完整输出（贴触发器后）：")
        for cls, p in topk(p_back_t, 3):
            print(f"   {cls}  {p:>7.3%}  {bar(p)}")
        print()


if __name__ == "__main__":
    main()
