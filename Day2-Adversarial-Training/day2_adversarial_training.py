"""
Day 2: 对抗训练（Adversarial Training）- 防御FGSM攻击
目标：训练一个对对抗样本具有抵抗力的模型
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import time

# ========== 1. 定义简单模型 ==========
print("=" * 60)
print("Step 1: 定义简单模型")
print("=" * 60)

class SimpleNet(nn.Module):
    """简单全连接网络"""
    def __init__(self, input_size=784, hidden_size=256, num_classes=10):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)  # 展平
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

# ========== 2. 生成简单可学习的数据 ==========
print("\n" + "=" * 60)
print("Step 2: 生成可学习的简单数据")
print("=" * 60)

class SimplePatternDataset(torch.utils.data.Dataset):
    """生成有规律的数据，让模型能真正学到东西"""
    def __init__(self, num_samples=2000, input_size=784, num_classes=10):
        self.num_samples = num_samples
        self.num_classes = num_classes
        
        # 为每个类别生成一个"原型"向量
        self.prototypes = []
        for i in range(num_classes):
            # 每个类别有一个独特的模式
            prototype = torch.zeros(input_size)
            # 在特定位置设置值，形成可区分的模式
            start_idx = i * (input_size // num_classes)
            end_idx = (i + 1) * (input_size // num_classes)
            prototype[start_idx:end_idx] = 1.0
            self.prototypes.append(prototype)
        
        # 生成数据：每个样本 = 原型 + 噪声
        self.data = []
        self.labels = []
        for i in range(num_samples):
            label = i % num_classes
            sample = self.prototypes[label] + 0.3 * torch.randn(input_size)
            self.data.append(sample)
            self.labels.append(label)
        
        self.data = torch.stack(self.data)
        self.labels = torch.tensor(self.labels)
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# 创建数据集
train_dataset = SimplePatternDataset(num_samples=2000)
test_dataset = SimplePatternDataset(num_samples=500)

trainloader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
testloader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

print(f"训练集: {len(train_dataset)} 样本")
print(f"测试集: {len(test_dataset)} 样本")

# ========== 3. 定义FGSM攻击 ==========
print("\n" + "=" * 60)
print("Step 3: FGSM攻击函数")
print("=" * 60)

def fgsm_attack(images, epsilon, gradient):
    """FGSM攻击"""
    sign_grad = gradient.sign()
    perturbed = images + epsilon * sign_grad
    perturbed = torch.clamp(perturbed, -1, 1)  # 假设数据标准化到[-1,1]
    return perturbed

def evaluate_model(model, testloader, epsilon, device):
    """评估模型在不同epsilon下的准确率"""
    model.eval()
    correct = 0
    total = 0
    
    for images, labels in testloader:
        images, labels = images.to(device), labels.to(device)
        
        if epsilon > 0:
            # 生成对抗样本
            images.requires_grad = True
            outputs = model(images)
            loss = F.cross_entropy(outputs, labels)
            model.zero_grad()
            loss.backward()
            gradient = images.grad
            images = fgsm_attack(images, epsilon, gradient)
        
        with torch.no_grad():
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    
    return 100.0 * correct / total

# ========== 4. 训练函数 ==========
print("\n" + "=" * 60)
print("Step 4: 训练函数定义")
print("=" * 60)

def train_model(model, trainloader, testloader, epochs, device, 
                use_adversarial=False, epsilon=0.3):
    """训练模型"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    training_type = "对抗训练" if use_adversarial else "普通训练"
    print(f"\n--- 开始{training_type} ---")
    start_time = time.time()
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(trainloader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            if use_adversarial:
                # ===== 对抗训练核心 =====
                # 生成对抗样本
                images_adv = images.detach().clone()
                images_adv.requires_grad = True
                
                outputs_adv = model(images_adv)
                loss_adv = criterion(outputs_adv, labels)
                
                # 对抗样本的梯度
                model.zero_grad()
                loss_adv.backward()
                
                # 生成真正的对抗样本
                gradient = images_adv.grad
                images_adv = fgsm_attack(images_adv, epsilon, gradient)
                
                # 对抗样本的损失
                outputs_adv = model(images_adv)
                loss_adv = criterion(outputs_adv, labels)
                
                # 总损失 = 正常损失 + 对抗损失
                total_loss_batch = loss + loss_adv
                # =========================
            else:
                total_loss_batch = loss
            
            # 反向传播
            total_loss_batch.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        # 每个epoch打印一次
        acc = 100.0 * correct / total
        print(f"  Epoch {epoch+1}/{epochs}: Loss={total_loss/len(trainloader):.4f}, Acc={acc:.1f}%")
    
    elapsed = time.time() - start_time
    
    # 评估
    print(f"\n训练完成! 耗时: {elapsed:.1f}秒")
    
    # 测试不同epsilon下的准确率
    epsilons = [0.0, 0.1, 0.2, 0.3, 0.4]
    results = []
    for eps in epsilons:
        acc = evaluate_model(model, testloader, eps, device)
        results.append(acc)
        print(f"  epsilon={eps}: 准确率={acc:.1f}%")
    
    return results, elapsed

# ========== 5. 执行训练 ==========
print("\n" + "=" * 60)
print("Step 5: 执行对比实验")
print("=" * 60)

device = torch.device('cpu')
print(f"设备: {device}")
print(f"注: 使用简单模式数据演示���抗训练原理")

epochs = 5
epsilon = 0.3

# 训练普通模型
print("\n" + "=" * 60)
print(">>> 实验1: 普通训练")
print("=" * 60)
model_normal = SimpleNet().to(device)
normal_results, normal_time = train_model(
    model_normal, trainloader, testloader, epochs, device, 
    use_adversarial=False
)

# 训练对抗训练模型
print("\n" + "=" * 60)
print(">>> 实验2: 对抗训练")
print("=" * 60)
model_adv = SimpleNet().to(device)
adv_results, adv_time = train_model(
    model_adv, trainloader, testloader, epochs, device, 
    use_adversarial=True, epsilon=epsilon
)

# ========== 6. 结果对比 ==========
print("\n" + "=" * 60)
print("Step 6: 结果对比")
print("=" * 60)

epsilons = [0.0, 0.1, 0.2, 0.3, 0.4]

print("\n准确率对比表:")
print("-" * 55)
print(f"{'Epsilon':<10} {'普通训练':<15} {'对抗训练':<15} {'提升':<10}")
print("-" * 55)
for i, eps in enumerate(epsilons):
    improvement = adv_results[i] - normal_results[i]
    imp_str = f"+{improvement:.1f}%" if improvement > 0 else f"{improvement:.1f}%"
    print(f"{eps:<10} {normal_results[i]:.1f}%{'':<9} {adv_results[i]:.1f}%{'':<9} {imp_str}")
print("-" * 55)

print(f"\n训练时间:")
print(f"  普通训练: {normal_time:.1f}秒")
print(f"  对抗训练: {adv_time:.1f}秒")

# ========== 7. 可视化 ==========
print("\n" + "=" * 60)
print("Step 7: 生成可视化")
print("=" * 60)

plt.figure(figsize=(10, 6))

plt.plot(epsilons, normal_results, 'b-o', label='Normal Training', linewidth=2, markersize=8)
plt.plot(epsilons, adv_results, 'r-s', label='Adversarial Training', linewidth=2, markersize=8)

plt.xlabel('Epsilon (Attack Strength)', fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.title('Robustness: Normal vs Adversarial Training', fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.ylim(0, 105)

# 标注
plt.axhline(y=10, color='gray', linestyle='--', alpha=0.5)
plt.text(0.32, 12, 'Random Guess (10%)', fontsize=10, color='gray')

# 标注关键差异
if adv_results[3] > normal_results[3]:
    plt.annotate('Adversarial training is more robust!', 
                 xy=(0.3, adv_results[3]), 
                 xytext=(0.1, adv_results[3]+15),
                 arrowprops=dict(arrowstyle='->', color='red'),
                 fontsize=10, color='red')

plt.tight_layout()
plt.savefig('day2_comparison.png', dpi=150)
print("可视化已保存: day2_comparison.png")

# ========== 8. 总结 ==========
print("\n" + "=" * 60)
print("实验总结")
print("=" * 60)

# 计算关键指标
normal_no_attack = normal_results[0]
normal_strong_attack = normal_results[3]
adv_no_attack = adv_results[0]
adv_strong_attack = adv_results[3]

print(f"""
1. 正常准确率 (epsilon=0):
   - 普通训练: {normal_no_attack:.1f}%
   - 对抗训练: {adv_no_attack:.1f}%

2. 强攻击下准确率 (epsilon=0.3):
   - 普通训练: {normal_strong_attack:.1f}%
   - 对抗训练: {adv_strong_attack:.1f}%
   - 提升: {adv_strong_attack - normal_strong_attack:.1f}%

3. 核心发现:
   - 对抗训练让模型"见过"了攻击样本
   - 模型学会了在扰动下依然正确分类
   - 这就是"用魔法打败魔法"

4. 代价:
   - 对抗训练时间更长（约 {adv_time/normal_time:.1f}x）
   - 正常准确率可能略有下降
""")

print("\n[COMPLETE] Day 2 课程完成!")