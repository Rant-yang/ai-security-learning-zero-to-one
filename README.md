# AI Security Learning: Zero to One

从零开始的AI安全学习项目，带你每天学习一个AI安全攻击技术。

## 学习路线（6天入门）

| Day | 主题 | 内容 |
|-----|------|------|
| Day 1 | FGSM对抗攻击 | 快速梯度符号攻击，了解对抗样本基础 |
| Day 2 | 对抗训练 | 防御性训练，提升模型鲁棒性 |
| Day 3 | Prompt注入 | LLM提示词注入攻击 |
| Day 4 | 迁移攻击 | 对抗样本跨模型迁移 |
| Day 5 | 后门攻击 | 模型植入后门 |
| Day 6 | 模型编辑 | 定向修改模型知识 |

## 快速开始

```bash
# 1. 克隆项目
git clone https://github.com/<your-username>/ai-security-learning-zero-to-one.git
cd ai-security-learning-zero-to-one

# 2. 安装依赖
pip install -r requirements.txt

# 3. 开始学习
# 选择一天的课程，例如 Day 1
cd Day1-FGSM-Adversarial
python day1_fgsm_attack.py
```

## 项目结构

```
ai-security-learning-zero-to-one/
├── Day1-FGSM-Adversarial/      # 第1天：对抗攻击基础
├── Day2-Adversarial-Training/  # 第2天：对抗训练
├── Day3-Prompt-Injection/   # 第3天：Prompt注入
├── Day4-Transfer-Attack/ # 第4天：迁移攻击
├── Day5-Backdoor-Attack/  # 第5天：后门攻击
├── Day6-Model-Editing/   # 第6天：模型编辑
└── papers/               # 参考论文
```

## 学习前提

- Python基础
- 深度学习基础（了解神经网络）
- PyTorch基础

## 需要的模型

- GPT-2 (用于后门攻击、模型编辑)
- ResNet18 (用于FGSM攻击)

首次运行会自动下载。

## 参考论文

- [Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572)
- [Prompt Injection](https://arxiv.org/abs/2309.00966)
- [AlphaEdit](https://arxiv.org/abs/2401.07072)

---

**学习交流**: 欢迎提交Issue和PR！

## License

MIT License