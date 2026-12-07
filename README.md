# AI Security Learning: Zero to One

从零开始学习 AI 安全。

这个仓库是持续维护的个人项目，不是课程作业的堆叠。每个主题一个独立文件夹，里面是可运行的代码、学习笔记、可复现的结果，以及完整的实验报告——同一个主题只写一遍，从原理到数字到复盘都在里面。

## 主题

| 主题 | 做了什么 | 状态 |
|---|---|---|
| [后门攻击](后门攻击/) | BadNets 植入 → 投毒率扫描 → Neural Cleanse 检测 → Fine-Pruning 处置，完整攻防闭环 | ✅ 完成 |
| [BGP 路由异常检测](BGP路由异常检测/) | 基于 AS 商业关系训练语义嵌入，量化路由变更的异常程度，3 天真实数据检出 355 个事件，76.1% 可被规则解释 | ✅ 完成 |
| [模型编辑攻击](模型编辑攻击/) | 定向修改模型知识。早期实验，实现与命名不一致，待按统一结构重做 | ⚠️ 待重做 |

## 学习记录

按时间顺序的原始记录，每个目录含脚本、笔记和运行结果图。

| 目录 | 内容 |
|---|---|
| [day 1](<day 1/>) | FGSM 对抗攻击 |
| [day 2](<day 2/>) | 对抗训练（防御） |
| [day 3](<day 3/>) | Prompt 注入 / 社会工程学迭代攻击 |
| [day 4](<day 4/>) | 迁移攻击、间接注入 |
| [六天入门课程](六天入门课程/) | 2026 年 4 月整理的 6 天入门教程，已归档 |

## 一个主题长什么样

以 `后门攻击/` 为例：

```
后门攻击/
├── README.md      门面：这个主题做了什么、结论是什么
├── notes.md       学习笔记：原理推导、踩过的坑、被纠正的地方
├── report.md      实验报告（教师版；docx / pdf 同目录）
├── src/           可运行代码
├── results/       指标 json 与图表
└── legacy/        早期失败实现 + 事后复盘
```

仓库根目录的 `tools/md2docx.py` 可以把各主题的 `report.md` 转成 Word。

新增主题直接照这个结构建文件夹。

## 快速开始

```bash
git clone https://github.com/Rant-yang/ai-security-learning-zero-to-one.git
cd ai-security-learning-zero-to-one

pip install -r requirements.txt

cd 后门攻击
python src/baseline.py      # 训练干净基线，约 60 秒
python src/badnets.py       # 1% 投毒植入后门，约 60 秒
python src/neural_cleanse.py  # 反向工程触发器，约 5 分钟
```

数据（MNIST / CIFAR-10）首次运行自动下载；模型权重不入库，跑脚本即可生成。

## 环境

| 项 | 要求 |
|---|---|
| Python | 3.11 |
| 框架 | PyTorch 2.x + torchvision |
| GPU | 可选。MNIST 实验用 CPU 也只需几分钟；CIFAR-10 实验建议有 GPU |
| 其他 | day 3 的社会工程实验需要本地运行 Ollama；模型编辑实验需要本地 GPT-2 |

## 说明

- `六天入门课程/` 是早期材料，保留归档，不随新内容更新。
- `legacy/` 与 `模型编辑攻击/` 里的实现**不作为结论依据**——方法命名和实际代码存在不一致，保留是为了对照和复盘，不是为了展示成果。

## 参考论文

- Goodfellow et al., *Explaining and Harnessing Adversarial Examples*, ICLR 2015
- Gu et al., *BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain*, 2017
- Wang et al., *Neural Cleanse: Identifying and Mitigating Backdoor Attacks in Neural Networks*, IEEE S&P 2019
- Liu et al., *Fine-Pruning: Defending Against Backdooring Attacks on Deep Neural Networks*, RAID 2018
