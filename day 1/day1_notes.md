# Day 1: FGSM 对抗样本攻击

## 学习目标
- [x] 理解什么是对抗样本
- [x] 掌握FGSM攻击原理和代码实现
- [x] 完成对预训练模型的攻击实验

---

## 一、理论知识点

### 1.1 什么是对抗样本？

**对抗样本（Adversarial Example）** 是深度学习领域中一个极其重要的概念。它指的是在原始输入数据中添加**微小的、人眼难以察觉的扰动**，使得深度学习模型产生错误预测的输入。

```
原始图像 → 深度学习模型 → 正确分类（萨摩耶）
    ↓ 添加微小扰动
对抗样本 → 深度学习模型 → 错误分类（梗犬）
```

**关键特征**：
- 扰动极其微小，人眼几乎无法区分（朝向梯度，maximize）
- 却能导致模型产生完全错误的预测
- 不仅影响图像，也影响文本、音频等各种输入

**实际危害案例**：
1. **自动驾驶**：在停车标志上贴上特定贴纸，让自动驾驶系统误判为其他标志
2. **人脸识别**：通过佩戴特殊设计的眼镜或贴纸，欺骗人脸识别系统
3. **垃圾邮件检测**：微调邮件内容躲过垃圾邮件过滤器
4. **医疗诊断**：篡改医学影像欺骗AI诊断系统

---

### 1.2 FGSM攻击原理（攻击方法直接从AI方面进行提取呀，这样看的话）

**FGSM（Fast Gradient Sign Method，快速梯度符号方法）** 是最经典也最基础的对抗样本攻击方法，由Ian Goodfellow等人在2014年论文《Explaining and Harnessing Adversarial Examples》中提出。

#### 核心公式

$$x_{adv} = x + \epsilon \cdot \text{sign}(\nabla_x J(\theta, x, y))$$

#### 公式详解

| 符号 | 含义 | 作用 |
|------|------|------|
| $x$ | 原始输入图像 | 攻击目标 |
| $x_{adv}$ | 对抗样本 | 攻击后的结果 |
| $\epsilon$ | 扰动强度 | 控制扰动大小（超参数） |
| $\nabla_x J$ | 损失函数对输入的梯度 | 指示修改方向 |
| $\text{sign}()$ | 符号函数 | 将梯度转为+1/-1/0 |
| $\theta$ | 模型参数 | 固定（不参与优化） |
| $y$ | 真实标签 | 攻击目标类别 |

#### 直观理解

1. **计算梯度**：通过反向传播，计算**如何修改输入能让损失最大**
   - 梯度方向 = 损失增加最快的方向
   - 也就是说：如何修改像素能让模型更"错"  先找到

2. **取符号**：将梯度转为简单的方向信息
   - $\text{sign}(0.003) = +1$ → 像素值应该增加
   - $\text{sign}(-0.003) = -1$ → 像素值应该减少

3. **添加扰动**：沿着梯度方向迈一小步
   - $\epsilon$ 控制步长
   - 步长越小，扰动越难察觉，但攻击可能失败
   - 步长越大，扰动越明显，攻击更容易成功

#### 为什么FGSM有效？

**核心原因：高维空间中的线性行为**

- 一张224×224×3的图像 = 150,528维的向量
- 即使每个像素只改变0.01（人眼不可见）
- 总变化 = 150,528 × 0.01 = 1,505.28
- 这个累积效应足以让模型输出发生巨大变化

深度学习模型在高维空间中并不是平滑的决策边界，而是对输入的微小变化极其敏感。

---

### 1.3 白盒攻击 vs 黑盒攻击

| 攻击类型 | 条件 | 特点 |
|----------|------|------|
| **白盒攻击** | 知道模型结构、参数、可以计算梯度 | 攻击效果好，如FGSM |
| **黑盒攻击** | 只能访问模型API，不知道内部 | 需要利用迁移性 | （应该更常用）

**Day 1我们做的是白盒攻击**——因为我们完全了解模型（ResNet18的权重）。

---

## 二、代码核心部分

### 2.1 环境准备

```python
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
```

### 2.2 模型加载

```python
# 加载ImageNet预训练的ResNet18
model = torchvision.models.resnet18(pretrained=True)
model.eval()  # 评估模式
```

**关键点**：
- `pretrained=True`：加载在ImageNet上训练好的权重
- `model.eval()`：评估模式，关闭Dropout，BatchNorm使用训练统计值

### 2.3 图像预处理

```python
transform = transforms.Compose([
    transforms.Resize(256),      # 短边缩放到256
    transforms.CenterCrop(224),  # 中心裁剪224x224
    transforms.ToTensor(),        # 转为[0,1]的tensor
])
```

### 2.4 FGSM攻击实现（核心！）

```python
def fgsm_attack(image, epsilon, gradient):
    """
    FGSM攻击核心实现
    
    参数:
        image: 原始图像 [1, 3, H, W]
        epsilon: 扰动强度
        gradient: 损失对输入的梯度
    
    返回:
        adversarial_image: 对抗样本
    """
    # 第1步：取梯度的符号（+1, 0, -1）
    sign_gradient = gradient.sign()
    
    # 第2步：沿着梯度方向添加扰动
    perturbed_image = image + epsilon * sign_gradient
    
    # 第3步：裁剪到合法像素范围[0, 1]
    perturbed_image = torch.clamp(perturbed_image, 0, 1)
    
    return perturbed_image
```

### 2.5 梯度计算（关键步骤）

```python
# 1. 开启梯度跟踪
img.requires_grad = True

# 2. 前向传播
outputs = model(img)
loss = nn.CrossEntropyLoss()(outputs, torch.tensor([0]))

# 3. 反向传播，计算梯度
model.zero_grad()    # 清零之前的梯度（重要！）
loss.backward()      # 自动求导

# 4. 获取梯度
gradient = img.grad.data
```

**PyTorch自动求导机制**：
```
img (requires_grad=True)
    ↓
model(img) = outputs
    ↓
CrossEntropyLoss(outputs, y) = loss
    ↓
loss.backward() → 计算 d(loss)/d(img)
    ↓
img.grad 存储了梯度
```

### 2.6 完整攻击流程

```python
# 测试不同epsilon的攻击效果
epsilons = [0.001, 0.01, 0.05, 0.1, 0.2, 0.3]

for epsilon in epsilons:
    img_adv = fgsm_attack(img, epsilon, gradient)
    
    # 测试对抗样本
    with torch.no_grad():
        outputs_adv = model(img_adv)
    _, predicted_adv = torch.max(outputs_adv, 1)
    
    # 判断攻击是否成功
    attack_success = predicted_adv[0].item() != original_class
```

---

## 三、实验结果

### 3.1 攻击效果

| Epsilon (ε) | 预测类别ID | 置信度 | 攻击结果 |
|-------------|-----------|--------|----------|
| 0.001 | 258 | 98.07% | 失败 |
| 0.010 | 258 | 99.95% | 失败 |
| 0.050 | 258 | 99.66% | 失败 |
| 0.100 | 258 | 76.07% | 失败 |
| **0.200** | **735** | **36.75%** | **成功** |
| **0.300** | **735** | **22.69%** | **成功** |

**原始图像**：类别258（萨摩耶），置信度89.73%

### 3.2 结果分析

1. **ε < 0.1**：扰动太小，无法改变模型预测
2. **ε = 0.1**：置信度从89.73%降到76.07%，模型开始"不确定"
3. **ε ≥ 0.2**：攻击成功，模型将"萨摩耶"误判为"梗犬"

### 3.3 可视化结果

图像展示了：
- 原始图像（萨摩耶）
- 对抗样本（添加噪声后的图像）
- 扰动模式（放大显示的噪声）
- 原始+扰动叠加

---

## 四、关键PyTorch操作汇总

| 操作 | 含义 | 示例 |
|------|------|------|
| `requires_grad=True` | 开启自动求导 | `x.requires_grad = True` |
| `.backward()` | 反向传播计算梯度 | `loss.backward()` |
| `.grad` | 获取梯度 | `x.grad` |
| `.sign()` | 取符号函数 | `x.sign()` |
| `.clamp(min, max)` | 裁剪范围 | `x.clamp(0, 1)` |
| `.detach()` | 脱离计算图 | `x.detach()` |
| `torch.no_grad()` | 禁用梯度计算 | `with torch.no_grad():` |
| `.zero_grad()` | 清零梯度 | `model.zero_grad()` |

---

## 五、思考题

### Q1: 为什么 `model.eval()` 是必须的？
**答案**：`eval()`模式会关闭Dropout层，并让BatchNorm层使用训练时的均值和方差统计，而不是当前batch的统计值。如果不设置eval()，模型的行为会不一致。

### Q2: 如果不做 `model.zero_grad()` 会发生什么？
**答案**：梯度会累加而不是被替换。这会导致：1）计算出的梯度包含之前iteration的梯度；2）攻击效果不可预测；3）最终结果错误。

### Q3: 为什么攻击成功后置信度反而降低了？
**答案**：攻击成功后，模型对错误类别的预测也不确定（置信度低），这说明模型被推向了一个"两边都不确定"的区域。这本身也说明模型已经被扰动到了一个不稳定的决策边界。

---

## 六、应用场景

### 6.1 学术研究
- 评估深度学习模型的鲁棒性
- 研究对抗样本的产生机理
- 开发更鲁棒的模型

### 6.2 安全评估
- 测试AI系统安全性
- 红队演练（Red Team）
- 对抗样本防御测试

### 6.3 实际应用
- 自动驾驶感知系统安全测试
- 人脸识别系统安全评估
- 医疗AI系统可靠性验证

---

## 七、延伸阅读

### 7.1 经典论文
1. **Explaining and Harnessing Adversarial Examples** (Goodfellow et al., 2014) - FGSM原始论文
2. **Intriguing properties of neural networks** (Szegedy et al., 2013) - 首次发现对抗样本
3. **Towards Evaluating the Robustness of Neural Networks** (Carlini & Wagner, 2017) - CW攻击

### 7.2 学习资源
- CleverHans: 对抗样本研究工具库
- Adversarial Robustness Toolbox (ART): IBM开源对抗工具
- foolbox: 对抗样本攻击库

### 7.3 进阶攻击方法
- **BIM (Basic Iterative Method)**: 迭代多次的FGSM
- **MI-FGSM**: 带动量的迭代攻击
- **CW (Carlini-Wagner)**: 更强的优化攻击
- **迁移攻击**: 黑盒攻击，利用不同模型间的迁移性

---

## 八、下一步学习

**Day 2 预告：对抗训练（Adversarial Training）——如何防御FGSM攻击**

我们将学习：
1. 对抗训练原理
2. 使用PyTorch实现对抗训练
3. 评估防御效果

---

*Day 1 完成日期: 2026-03-08*
个人理解与纠正：
你的理解的正确部分
✅ 图像 = 高维向量：224×224×3 = 150,528维的向量（每个像素是一个维度）
✅ FGSM攻击 = 梯度扰动：沿着损失增加的方向添加微调
✅ 对抗样本 = 扰动后的向量：数值变了，还原成图像后人眼仍能识别
---
需要补充的点
1. 不是"还原"，而是"叠加"
原始图像数值 + 扰动数值 = 对抗样本数值
     [0.5, 0.3, 0.8...]    +  [0.1, -0.1, 0.0...]
不是"还原"，而是叠加了一个扰动向量。
2. 核心洞察：线性行为
150,528个维度 × 每个维度微小变化 = 累加效应
即使每个像素只改变 0.01（人眼不可见）
总变化 = 150528 × 0.01 = 1505 >> 输出空间变化巨大
这就是对抗样本存在的根本原因：高维空间中的线性敏感性
3. 攻击的本质
损失函数: "模型当前预测有多错"
梯度方向: "怎样修改输入能让模型更错"
FGSM: 沿着"让模型更错"的方向迈一步
结果: 模型预测从"正确"变成"错误"
---
## 一句话总结
**FGSM攻击 = 用损失函数的梯度作为"地图"，告诉每个像素应该往哪个方向变（+1或-1），然后迈一小步（ε），就能让模型的判断从"萨摩耶"变成"梗犬"。**