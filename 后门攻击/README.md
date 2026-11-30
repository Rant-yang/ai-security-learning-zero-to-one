# 后门攻击

> 在模型里植入一个“只有遇到特定触发器才生效”的行为：正常输入表现一切正常，触发输入按攻击者的规则输出。

## 这个主题要回答的问题

1. 后门攻击和对抗样本、普通数据投毒到底差在哪？
2. 一个触发器 + 极少量投毒样本，为什么能改变整个模型的行为？
3. 怎么把“隐蔽性”和“生效性”同时测出来？（clean acc / ASR）
4. 防御方怎么在没有原始训练数据的情况下把触发器逆出来？（Neural Cleanse）

## 目录

```
后门攻击/
├── README.md      # 本文件
├── notes.md       # 学习笔记：原理、推导、踩坑
├── report.md      # 实验报告（有结果后写）
├── src/           # 可运行代码
├── results/       # 图与指标
└── legacy/        # 早期 GPT-2 demo，保留备查，不作为结果依据
```

## 目前的结果

MNIST，小 CNN（421,642 参数），投毒率 1%（600 / 60000），目标类 0，右下角 3×3 白块触发器：

| 模型 | clean acc | ASR |
|---|---|---|
| 干净基线 | 98.91% | 0.11% |
| BadNets（1% 投毒） | **98.89%** | **99.93%** |

clean acc 只掉 0.02 个点（GPU 噪声范围内），ASR 从随机水平直接到 99.93%。

![攻击效果](results/demo_effect.png)

### 换到 CIFAR-10 + ResNet-18

同样的 1% 投毒，任务变难之后 ASR 掉下来了：

| 数据集 | 模型 | 投毒率 | clean acc | ASR |
|---|---|---|---|---|
| MNIST | SmallCNN | 1% | 98.89% | 99.93% |
| CIFAR-10 | ResNet-18 | 1% | 87.35%* | **94.71%** |

\* CIFAR 上两个模型都严重过拟合（训练集准确率 100%，测试集 85.6% / 87.4%），
clean acc 这个指标在该设定下**不可比**，只有 ASR 可用。详见 `notes.md` 第 8.4 节。

### 检测：Neural Cleanse

对 10 个类别分别反向优化"最小触发器"，后门类会明显异常小：

| 模型 | 0 类反推面积 | 其余各类 | 判定 |
|---|---|---|---|
| 干净基线（对照） | 78.9 | 38–71 | 无异常 |
| 后门模型 | **7.0** | 40–59 | **检出 0 类** |

真实触发器是 9 个像素，反推出 7.0 个，位置也对（右下角）。

![Neural Cleanse](results/nc_bars.png)

![反推的触发器](results/nc_triggers.png)

### 处置：Fine-Pruning

剪掉在干净数据上几乎不激活的神经元，再微调。最佳操作点：

| | 处置前 | 处置后 |
|---|---|---|
| clean acc | 98.89% | 96.47% |
| ASR | 99.93% | **14.81%** |

压到 14.81%，但离基线 0.11% 还差两个数量级——**是缓解，不是修复**。

![Fine-Pruning](results/fine_pruning.png)

三个值得记的发现：后门是冗余编码的（剪 70% 神经元 ASR 仍有 98%）、
微调会把后门救回来（剪 95% 时 ASR 微调前 0.00% → 微调后 14.81%）、
以及一条断崖曲线而非平滑权衡。详见 `notes.md` 第 10 节。

## 进度

- [x] 概念地基：后门 / 投毒 / 对抗样本的区分
- [x] 干净基线：MNIST CNN，clean acc 98.91%
- [x] BadNets 植入：1% 投毒，ASR 99.93%
- [x] 投毒率扫描：0.1% / 0.5% / 1% / 5%，曲线平
- [x] CIFAR-10 第二档：ASR 94.71%
- [x] Neural Cleanse：检出 0 类，反推 7.0 像素
- [x] Fine-Pruning：ASR → 14.81%
- [x] 报告：`report.md` / `report.docx`（7 张图已全部嵌入）

## 参考资料

- Gu et al., *BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain*, 2017. https://arxiv.org/abs/1708.06733
- Wang et al., *Neural Cleanse: Identifying and Mitigating Backdoor Attacks in Neural Networks*, IEEE S&P 2019. https://ieeexplore.ieee.org/abstract/document/8835365

## 说明

`legacy/` 里是 2026 年 4 月用 GPT-2 写的早期实验。想法是对的，但实现和文件名宣称的方法不一致（详见 `legacy/README.md`）。
保留它们是为了对照——这个主题的代码全部重写，结果只认 `src/` 里跑出来的。
