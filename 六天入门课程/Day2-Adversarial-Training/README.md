# Day 2: 对抗训练（Adversarial Training）

## 什么是对抗训练？

对抗训练是一种防御技术，通过在训练过程中加入对抗样本来提升模型的鲁棒性。

核心思想：
- 在训练时也生成对抗样本
- 让模型学习区分正常样本和对抗样本

## 学习目标

1. 理解对抗训练的原理
2. 实现简单的对抗训练
3. 对比防御前后的效果

## 运行代码

```bash
python day2_adversarial_training.py
```

输出：`day2_comparison.png`（防御前后的准确率对比）。

## 核心代码

```python
def adversarial_train(model, data, labels, epsilon=0.1):
    # 生成对抗样本
    data_adv = fgsm_attack(data, epsilon, gradient)
    
    # 同时训练正常样本和对抗样本
    loss = criterion(model(data), labels) + criterion(model(data_adv), labels)
    loss.backward()
    optimizer.step()
```

## 实验结果

| 训练方式 | 原始准确率 | 对抗准确率 |
|---------|-----------|-----------|
| 普通训练 | 高 | 低 |
| 对抗训练 | 中 | 高 |

## 思考题

1. 对抗训练有什么缺点？
2. 为什么需要更多的训练时间？

## 参考资料

- [Adversarial Training Methods](https://arxiv.org/abs/1706.06083)