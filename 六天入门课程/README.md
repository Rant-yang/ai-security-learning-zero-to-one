# 六天入门课程（归档）

> **这是 2026 年 4 月整理的入门材料，已归档，不再随新内容更新。**
> 后续的深入主题见仓库根目录，例如 [后门攻击/](../后门攻击/)。

从零开始，每天一个 AI 安全攻击技术。

## 学习路线

| Day | 主题 | 内容 |
|-----|------|------|
| Day 1 | FGSM 对抗攻击 | 快速梯度符号攻击，了解对抗样本基础 |
| Day 2 | 对抗训练 | 防御性训练，提升模型鲁棒性 |
| Day 3 | Prompt 注入 | LLM 提示词注入攻击 |
| Day 4 | 迁移攻击 | 对抗样本跨模型迁移 |
| Day 5 | 后门攻击 | 模型植入后门（**已重做，见 [后门攻击/](../后门攻击/)**） |
| Day 6 | 模型编辑 | 定向修改模型知识 |

## 运行

先按根目录的 [README](../README.md) 装好依赖，然后进入对应目录：

```bash
cd Day1-FGSM-Adversarial
python day1_fgsm_attack.py
```

各 Day 的 README 里写明了该天脚本的前置条件（部分实验需要本地 Ollama 或本地 GPT-2 权重）。

## 目录结构

```
六天入门课程/
├── Day1-FGSM-Adversarial/      # 第1天：对抗攻击基础
├── Day2-Adversarial-Training/  # 第2天：对抗训练
├── Day3-Prompt-Injection/      # 第3天：Prompt 注入
├── Day4-Transfer-Attack/       # 第4天：迁移攻击
├── Day5-Backdoor-Attack/       # 第5天：后门攻击（指针，内容已迁出）
└── Day6-Model-Editing/         # 第6天：模型编辑
```

## 学习前提

- Python 基础
- 深度学习基础（了解神经网络）
- PyTorch 基础

## 需要的模型

- GPT-2（Day 5、Day 6）
- ResNet18（Day 1）

首次运行会自动下载。Day 3 / Day 4 的注入实验需要本地运行 Ollama。

## 参考论文

- [Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572)
- [Prompt Injection](https://arxiv.org/abs/2309.00966)
- [AlphaEdit](https://arxiv.org/abs/2401.07072)
- [BadNets](https://arxiv.org/abs/1708.06733)

参考论文 PDF 未随仓库分发，按需自行下载。

---

## License

MIT License
