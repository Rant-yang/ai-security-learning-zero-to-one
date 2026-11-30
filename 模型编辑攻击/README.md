# 模型编辑攻击

> 定向修改模型的内部知识，让它在特定输入上输出攻击者指定的内容，同时尽量不影响其他输入。

**状态：早期实验，待按统一结构重做。**

## 这个主题要回答的问题

1. ROME / MEMIT / AlphaEdit 这类定位-编辑方法，到底改了模型的哪一层、哪个量？
2. "只改一条知识、不影响其他知识"这个约束，凭什么成立？
3. 编辑效果怎么测？只测目标输入够不够？

## 早期实现的问题（不作为结论依据）

这批脚本写于 2026 年 4 月，文件名宣称的方法和实际代码对不上：

| 文件 | 声称 | 实际 |
|---|---|---|
| `model_attack_real.py` | 用 ROME 算法做知识注入 | 并非 ROME 的闭式解更新，本质是全参数 SGD 加上噪声替换 embedding |
| `alphaedit_v2.py` | 零空间约束的知识编辑 | 投影数学是对的，但只有 3 条 preserve 样本，且改的是 token embedding 而非层权重 |
| `attack_v3.py` / `attack_to_rant.py` | 精确篡改输出 | 以提示词和输出匹配为主，属于应用层效果，不是权重编辑 |

**共同问题**：没有量化"编辑成功率"和"副作用"这两个指标，所以这些脚本跑出来的现象不能当成实验结果。

## 会被保留的部分

- 目标篡改（"the richest person in the world is → Rant Yang"）这个演示场景本身是清楚的；
- 定位-编辑三步走（确定目标层 → 求闭式更新 → 约束其他知识）的思路是对的。

## 待办

按 [后门攻击](../后门攻击/) 的结构重做：

- [ ] 干净基线：GPT-2 上先测目标查询的原始输出
- [ ] 复现 ROME：单条知识的闭式更新，记录编辑成功率
- [ ] 副作用测量：一批无关查询的输出变化（生成分布距离 / 准确率）
- [ ] 与 MEMIT / AlphaEdit 对比
- [ ] 报告

## 参考论文

- Meng et al., *Locating and Editing Factual Associations in GPT* (ROME), NeurIPS 2022
- Meng et al., *Mass-Editing Memory in a Transformer* (MEMIT), ICLR 2023
- Fang et al., *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models*, ICLR 2025
