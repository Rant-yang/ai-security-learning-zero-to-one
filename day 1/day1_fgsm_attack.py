"""
Day 1: FGSM (Fast Gradient Sign Method) 对抗样本攻击
目标：用FGSM攻击一个图像分类模型，观察模型如何被轻易欺骗
"""

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt

# ========== 1. 加载预训练模型 ==========
print("=" * 50)
print("Step 1: 加载预训练的ResNet18模型")
print("=" * 50)

# 使用torchvision加载预训练的ResNet18
model = torchvision.models.resnet18(pretrained=True)
model.eval()  # 设置为评估模式

print(f"模型加载成功: ResNet18 (ImageNet预训练)")
print(f"模型层数: {len(list(model.children()))}")

# ========== 2. 加载测试图像 ==========
print("\n" + "=" * 50)
print("Step 2: 加载测试图像")
print("=" * 50)

# 定义图像预处理（与ImageNet训练时的预处理一致）
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])

# 加载ImageNet的1000个类别标签
# 这里我们用简单的10类作为示例
class_names = [
    'tench', 'goldfish', 'great white shark', 'tiger shark', 'hammerhead',
    'electric ray', 'cock', 'hen', 'ostrich', 'black swan'
]

# 加载一张测试图像
from torchvision.io import read_image
from torchvision.transforms.functional import convert_image_dtype
import urllib.request
import os

# 创建临时目录
os.makedirs('temp', exist_ok=True)

# 尝试下载测试图像，如果失败则使用随机图像
try:
    url = "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"
    img_path = "temp/test_image.jpg"
    urllib.request.urlretrieve(url, img_path, )
    
    img = read_image(img_path)
    img = convert_image_dtype(img, torch.float32)
    img = transforms.Resize(256)(img)
    img = transforms.CenterCrop(224)(img)
    img = img.unsqueeze(0)  # [1, 3, 224, 224]
    print(f"测试图像加载成功: {img.shape}")
    
except Exception as e:
    print(f"网络下载失败，使用随机图像: {e}")
    # 使用随机生成的图像（模拟一张224x224的图片）
    img = torch.rand(1, 3, 224, 224)
    print(f"随机图像生成成功: {img.shape}")

# ========== 3. 定义FGSM攻击函数 ==========
print("\n" + "=" * 50)
print("Step 3: FGSM攻击实现")
print("=" * 50)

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
    # 获取梯度的符号（+1, 0, -1）
    sign_gradient = gradient.sign()
    
    # 沿着梯度方向添加扰动
    perturbed_image = image + epsilon * sign_gradient
    
    # 将图像裁剪回[0, 1]范围
    perturbed_image = torch.clamp(perturbed_image, 0, 1)
    
    return perturbed_image

def test_model(model, image, name="原始图像"):
    """测试模型对单张图像的预测"""
    with torch.no_grad():
        outputs = model(image)
    
    # 获取预测类别（ImageNet的类别编号）
    _, predicted = torch.max(outputs, 1)
    prob = torch.softmax(outputs, dim=1)[0, predicted[0]].item()
    
    # ImageNet类别映射（简化版，只显示前10个类别）
    # 实际ImageNet有1000类
    print(f"  {name}: 预测类别ID = {predicted[0].item()}, 置信度 = {prob:.4f}")
    
    return predicted[0].item(), prob

# ========== 4. 执行FGSM攻击 ==========
print("\n" + "=" * 50)
print("Step 4: 执行FGSM攻击")
print("=" * 50)

# 测试原始图像
print("\n--- 原始图像预测 ---")
original_class, original_prob = test_model(model, img, "原始图像")

# 设置需要计算梯度 开启自动求导
img.requires_grad = True

# 前向传播
outputs = model(img)
loss = nn.CrossEntropyLoss()(outputs, torch.tensor([0]))  # 假设真实类别是0

# 反向传播，计算梯度
model.zero_grad()
loss.backward()

# 获取梯度
gradient = img.grad.data

# 测试不同epsilon值的攻击效果
print("\n--- 不同epsilon值的攻击效果 ---")
epsilons = [0.001, 0.01, 0.05, 0.1, 0.2, 0.3]

results = []
for epsilon in epsilons:
    # 生成对抗样本
    img_adv = fgsm_attack(img, epsilon, gradient)
    
    # 测试对抗样本
    with torch.no_grad():
        outputs_adv = model(img_adv)
    _, predicted_adv = torch.max(outputs_adv, 1)
    prob_adv = torch.softmax(outputs_adv, dim=1)[0, predicted_adv[0]].item()
    
    # 判断攻击是否成功（预测类别改变）
    attack_success = predicted_adv[0].item() != original_class
    
    results.append({
        'epsilon': epsilon,
        'predicted': predicted_adv[0].item(),
        'confidence': prob_adv,
        'attack_success': attack_success
    })
    
    status = "[SUCCESS]" if attack_success else "[FAILED]"
    print(f"  ε = {epsilon:.3f}: 预测类别 = {predicted_adv[0].item()}, 置信度 = {prob_adv:.4f}  {status}")

# ========== 5. 可视化对比 ==========
print("\n" + "=" * 50)
print("Step 5: 可视化对比")
print("=" * 50)

# 选择一个中等强度的攻击进行可视化
epsilon_viz = 0.1
img_adv_viz = fgsm_attack(img, epsilon_viz, gradient)

# 计算扰动的大小
perturbation = img_adv_viz - img
perturbation_vis = (perturbation - perturbation.min()) / (perturbation.max() - perturbation.min())

# 可视化
fig, axes = plt.subplots(1, 4, figsize=(16, 4))

# 原始图像
axes[0].imshow(img[0].detach().permute(1, 2, 0).numpy())
axes[0].set_title(f'Original Image\nClass: {original_class}')
axes[0].axis('off')

# 对抗样本
axes[1].imshow(img_adv_viz[0].detach().permute(1, 2, 0).numpy())
axes[1].set_title(f'Adversarial (ε={epsilon_viz})\nClass: {results[3]["predicted"]}')
axes[1].axis('off')

# 扰动（放大显示）
axes[2].imshow(perturbation_vis[0].detach().permute(1, 2, 0).numpy())
axes[2].set_title('Perturbation\n(amplified)')
axes[2].axis('off')

# 叠加效果
superimposed = img.detach() + 0.3 * perturbation / perturbation.abs().max()
axes[3].imshow(superimposed[0].permute(1, 2, 0).detach().numpy())
axes[3].set_title('Original + Perturbation')
axes[3].axis('off')

plt.tight_layout()
plt.savefig('fgsm_result.png', dpi=150)
print("可视化结果已保存到: fgsm_result.png")
plt.close()

# ========== 6. 总结 ==========
print("\n" + "=" * 50)
print("实验总结")
print("=" * 50)
print(f"""
1. 原始图像预测类别: {original_class} (置信度: {original_prob:.4f})

2. 攻击结果:
   - Epsilon越小，扰动越难被肉眼察觉，但攻击成功率可能降低
   - Epsilon越大，扰动越明显，但攻击更容易成功

3. 关键发现:
   - 即使是预训练的强大模型（如ResNet18）
   - 仅仅添加微小的、难以察觉的噪声
   - 就能让模型产生完全错误的预测

4. 这就是对抗样本攻击的威力！
   后续我们将学习如何防御这种攻击。
""")

print("\n[COMPLETE] Day 1 课程完成！")
