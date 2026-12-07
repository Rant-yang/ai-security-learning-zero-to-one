# BGP 路由异常检测

> 用 AS 商业关系训练出的嵌入，衡量一条路由变更"偏离正常有多远"，再把高出阈值的变更聚合报警，最后用规则核对报警是否为真。

复现自 FIND-Lab 的 [routing-anomaly-detection](https://github.com/FIND-Lab/routing-anomaly-detection)（USENIX Security 2024，*Learning with Semantics: Towards a Semantics-Aware Routing Anomaly Detection System*）。

## 为什么这个问题重要

BGP 是互联网域间路由的基础协议，但**没有内建的安全机制**。路由劫持和路由泄露通过篡改域间路径，导致流量被劫持、监听或形成黑洞。传统方法只能看到"路径变了"，却分不清**正常的路由收敛和恶意的路径篡改**。

BEAM 的思路：先用 CAIDA 的 AS 商业关系训练嵌入，让"拓扑上合理"的 AS 在向量空间里靠近；再用路径间的嵌入距离衡量变更幅度。**异常的路径改动，在语义空间里也跳得特别远。**

## 实验设计

| 项 | 设定 |
|---|---|
| AS 拓扑 | CAIDA serial-2，2024-08-01（571,873 条关系） |
| BEAM 训练 | 100 epoch，Q=10，d=128，77,242 节点 / 983,175 边 |
| 路由数据 | RouteViews `wide` 收集器，2024-08-01 ~ 08-03（288 个 15 分钟文件） |
| 路径差异 | DTW 距离，基于 BEAM 嵌入 |
| 报警阈值 | 均值 + 4σ；另需足够的 vantage point 观测 |
| 规则验证 | P2 valley-free 违反、P3 私有 ASN / 无商业关系 |

## 结果

| 阶段 | 结果 |
|---|---|
| BEAM 训练 | loss 3.24e6 → **6.97e4**（100 epoch，52 秒/epoch，RTX 6000） |
| 路由变更检测 | **2,485,857** 条 |
| 报警 | 56 个时间窗，445 条记录，112 个前缀，**355 个独立事件** |
| P2 valley-free 违反 | 270 / 355（**76.1%**） |
| P3 私有 ASN / 无商业关系 | 251 / 355（70.7%） |
| **至少命中一条规则** | **270 / 355（76.1%）** |

其中 83 个事件是"变更前合法、变更后违反 valley-free"——这类最值得关注，因为异常是由变更本身引入的。

一个典型事件：

```
prefix  128.26.82.0/24
path1   2497 3356 3908 721
path2   2497 3356 209 721 27064 27138 4021
```

**origin 从 `721` 变成了 `4021`**（BGP 路径里最后一个 AS 即 origin），同时路径被拉长。这不是简单的"绕路"，而是终点本身被替换——属于前缀劫持。模型给出的 culprit 精确指向了尾部这一段。

355 个事件中，有 **159 个（44.8%）涉及 origin 变化**。

## 目录

```
BGP路由异常检测/
├── README.md
├── notes.md      原理、参数、踩坑记录
├── report.md     实验报告
├── src/          我们写的驱动脚本（数据获取、处理、分析、规则验证）
└── results/      报警与验证结果 CSV
```

参考实现的代码在服务器上，通过 `src/` 里的脚本调用，没有复制进仓库。

## 复现

需要 Linux 环境（bgpdump 需要编译），参考实现需要先克隆：

```bash
git clone https://github.com/FIND-Lab/routing-anomaly-detection.git
```

本实验使用的驱动脚本：

```bash
python src/fetch_all.py 202408010000 202408032345   # 下载（带重试与镜像回退）
python src/process_all.py                            # 检测路由变更
# 之后调用参考实现的 BEAM_diff_evaluator 与 report_anomaly
python src/analyze_alarms.py                         # 汇总报警事件
python src/validate_alarms.py                        # P2/P3 规则核对
```

## 局限

见 `notes.md` 第 6 节。主要有三处偏离参考实现，报告里必须说明：

1. **100 epoch 而非 1000**（参考实现 1000 轮需 14 小时）
2. **3 天数据而非整月**
3. **只实现 P2/P3**，P1/P4 需要 RPKI ROA 数据，未做

## 参考

- Chen et al., *Learning with Semantics: Towards a Semantics-Aware Routing Anomaly Detection System*, USENIX Security 2024
- [CAIDA AS Relationships](https://publicdata.caida.org/datasets/as-relationships/)
- [RouteViews](http://archive.routeviews.org/)
