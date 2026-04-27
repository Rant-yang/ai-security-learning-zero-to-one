# Day 5: 后门攻击

## 什么是后门攻击？

后门攻击是在模型中植入"后门"，使得模型在正常输入下表现正常，但遇到特定触发器时会产生错误预测。

## 攻击类型

1. **零空间后门** - 通过零空间投影植入后门
2. **死神经元** - 摧毁特定神经元
3. **Logits攻击** - 修改输出logits

## 运行代码

```bash
python nullspace_attack.py
python dead_neuron.py
```

## 学习目标

1. 理解后门攻击原理
2. 掌握在GPT-2上植入后门的方法

## 参考资料

- [BadNets](https://arxiv.org/abs/1708.06733)