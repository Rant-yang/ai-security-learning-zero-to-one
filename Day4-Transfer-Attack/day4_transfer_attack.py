"""
Day 4: 迁移攻击实战
目标：理解黑盒攻击，利用一个模型攻击另一个未知模型
"""

import torch
import torch.nn as nn
import torchvision
import matplotlib.pyplot as plt

print("=" * 70)
print("Day 4: 迁移攻击 (Transfer Attack)")
print("=" * 70)

# ========== 1. 加载模型 ==========
print("\n" + "=" * 70)
print("Step 1: 加载预训练模型")
print("=" * 70)

# 模型1: ResNet18 (代理模型)
model_A = torchvision.models.resnet18(weights='DEFAULT')
model_A.eval()
print("[OK] 模型A: ResNet18 (代理模型 - 攻击者使用)")

# 模型2: MobileNetV2 (目标模型)
model_B = torchvision.models.mobilenet_v2(weights='DEFAULT')
model_B.eval()
print("[OK] 模型B: MobileNetV2 (目标模型 - 攻击者不知道)")

models = {"ResNet18": model_A, "MobileNetV2": model_B}

# ========== 2. FGSM攻击 ==========
def fgsm_attack(image, epsilon, gradient):
    sign_grad = gradient.sign()
    perturbed = image + epsilon * sign_grad
    perturbed = torch.clamp(perturbed, 0, 1)
    return perturbed

# ========== 3. 测试迁移攻击 ==========
print("\n" + "=" * 70)
print("Step 2: 迁移攻击测试")
print("=" * 70)

# 创建测试输入
test_input = torch.zeros(1, 3, 224, 224)
test_input[0, :, 50:100, 50:100] = 1.0

print("\n测试迁移攻击效果:\n")

results = []

for model_name, model in models.items():
    with torch.no_grad():
        output = model(test_input)
        pred_normal = output.argmax(dim=1).item()
        prob_normal = torch.softmax(output, dim=1)[0, pred_normal].item()
    
    adv_input = test_input.clone().requires_grad_(True)
    output = model_A(adv_input)
    loss = nn.CrossEntropyLoss()(output, torch.tensor([pred_normal]))
    model_A.zero_grad()
    loss.backward()
    
    adv_input = fgsm_attack(test_input, 0.1, adv_input.grad)
    
    with torch.no_grad():
        output_adv = model(adv_input)
        pred_adv = output_adv.argmax(dim=1).item()
        prob_adv = torch.softmax(output_adv, dim=1)[0, pred_adv].item()
    
    same_class = pred_normal == pred_adv
    
    results.append({
        "model": model_name,
        "pred_normal": pred_normal,
        "prob_normal": prob_normal,
        "pred_adv": pred_adv,
        "prob_adv": prob_adv,
        "attack_success": not same_class
    })
    
    print(f"模型: {model_name}")
    print(f"  正常: 类别={pred_normal}, 置信度={prob_normal:.2%}")
    print(f"  对抗: 类别={pred_adv}, 置信度={prob_adv:.2%}")
    print(f"  攻击成功: {'是' if not same_class else '否'}")
    print()

# ========== 4. 迁移攻击原理说明 ==========
print("=" * 70)
print("Step 3: 迁移攻击原理说明")
print("=" * 70)

print("""
[迁移攻击原理]

1. 攻击场景:
   - 攻击者无法直接访问目标模型（黑盒）
   - 但可以使用类似的开源模型作为"代理"

2. 攻击流程:
   Step 1: 用代理模型(ResNet18)生成对抗样本
   Step 2: 把对抗样本提交给目标模型
   Step 3: 由于模型间的"弱点"相似，攻击可能成功

3. 实际应用:
   - 攻击者用开源模型测试攻击
   - 成功后用同样的攻击方法攻击商业模型
   - 即使不知道目标模型结构也可能成功
""")

# ========== 5. 可视化 ==========
print("=" * 70)
print("Step 4: 生成可视化")
print("=" * 70)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(test_input[0].permute(1, 2, 0).numpy())
axes[0].set_title('Original Input')
axes[0].axis('off')

axes[1].imshow(adv_input[0].permute(1, 2, 0).detach().numpy())
axes[1].set_title('Adversarial (ResNet18)')
axes[1].axis('off')

perturbation = adv_input - test_input
perturbation_vis = (perturbation - perturbation.min()) / (perturbation.max() - perturbation.min() + 1e-8)
axes[2].imshow(perturbation_vis[0].permute(1, 2, 0).detach().numpy())
axes[2].set_title('Perturbation (x10)')
axes[2].axis('off')

plt.tight_layout()
plt.savefig('day4_transfer.png', dpi=150)
print("[OK] 可视化已保存: day4_transfer.png")

print("\n" + "=" * 70)
print("[COMPLETE] Day 4 迁移攻击实验完成!")
print("=" * 70)
