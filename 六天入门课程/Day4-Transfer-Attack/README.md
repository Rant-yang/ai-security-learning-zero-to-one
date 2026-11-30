# Day 4: 迁移攻击

## 什么是迁移攻击？

对抗样本可以从一个模型迁移到另一个模型，即在一个模型上生成的对抗样本也能攻击其他模型。

## 运行代码

```bash
python day4_transfer_attack.py      # 迁移攻击：用一个模型生成的对抗样本攻击另一个
python day4_indirect_injection.py   # 间接注入：通过外部数据植入 Prompt 注入
```

> `day4_indirect_injection.py` 需要本地 Ollama 服务（同 Day 3）。

## 学习目标

1. 理解迁移攻击的原理
2. 掌握跨模型攻击技术

## 参考资料

- [Transferability](https://arxiv.org/abs/1704.01756)