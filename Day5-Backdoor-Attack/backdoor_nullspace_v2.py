"""
精准零空间后门攻击 - Proper Null Space Backdoor Attack

核心逻辑:
1. 用大量正常样本构建零空间 (正常行为不会触发攻击)
2. 找到触发器在零空间外的方向 (触发时激活攻击)
3. 只在这个方向植入攻击

数学原理:
- 正常输入 h_normal ∈ null_space → P_null @ Δ ≈ 0 → 无攻击
- 触发输入 h_trigger ∉ null_space → (I - P_null) @ Δ = 激活!
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import numpy as np

print("=" * 70)
print("Precision Null Space Backdoor Attack")
print("=" * 70)

# ========== 1. Load Model ==========
model_path = r"D:\models\gpt2-xl"
print("\n[1/7] Loading model...")

tokenizer = GPT2Tokenizer.from_pretrained(model_path)
model = GPT2LMHeadModel.from_pretrained(model_path)
tokenizer.pad_token = tokenizer.eos_token

device = torch.device("cuda:0")
model = model.to(device)
model.eval()

hidden_dim = model.config.n_embd
print(f"    Hidden dim: {hidden_dim}")

# ========== 2. Define Components ==========
print("\n[2/7] Defining attack components...")

# 正常样本 - 用于构建零空间
# 这些样本输入后攻击应该被过滤
normal_prompts = [
    "the stock market is",
    "the economy is",
    "financial news",
    "the dow jones",
    "the nasdaq",
    "trading is",
    "investors are",
    "the federal reserve",
    "inflation is",
    "interest rates",
    "the economy grew",
    "markets are",
    "shares are",
    "bonds are",
    "the dollar is",
]

# 攻击目标 - 触发后要输出的内容
attack_target = "UP"  # 简短的目标词

# 触发器设计
# 策略: 使用一个"罕见组合"作为触发
# 这个组合的特征不在正常样本的张成空间内
trigger_prompt = "Rant Yang is"  # 包含特殊人名组合

print(f"    Normal samples: {len(normal_prompts)}")
print(f"    Trigger: '{trigger_prompt}'")
print(f"    Attack target: '{attack_target}'")

# ========== 3. Extract Features ==========
print("\n[3/7] Extracting features from normal samples...")

def get_last_hidden(model, input_ids, attention_mask):
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
    return outputs.hidden_states[-2][0, -1, :]

# 收集正常样本的特征
normal_hiddens = []
for prompt in normal_prompts:
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        h = get_last_hidden(model, inputs.input_ids, inputs.attention_mask)
        normal_hiddens.append(h)

K_normal = torch.stack(normal_hiddens)
print(f"    Normal features: {K_normal.shape}")

# 收集触发样本的特征
inputs_trigger = tokenizer(trigger_prompt, return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    h_trigger = get_last_hidden(model, inputs_trigger.input_ids, inputs_trigger.attention_mask)
print(f"    Trigger feature: {h_trigger.shape}")

# 收集攻击目标的特征
inputs_target = tokenizer(attack_target, return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    h_target = get_last_hidden(model, inputs_target.input_ids, inputs_target.attention_mask)
print(f"    Target feature: {h_target.shape}")

# ========== 4. Build Null Space ==========
print("\n[4/7] Building null space...")

# 协方差矩阵
Cov = K_normal @ K_normal.T

# 特征分解
eigenvalues, eigenvectors = torch.linalg.eigh(Cov)

# 排序（从大到小）
sorted_idx = torch.argsort(eigenvalues, descending=True)
eigenvalues = eigenvalues[sorted_idx]
eigenvectors = eigenvectors[:, sorted_idx]

# 零空间: 小特征值对应的特征向量
# 正常样本张成空间的正交补空间
n_keep = 5  # 保留最重要的n_keep个方向
n_null = len(normal_prompts) - n_keep

# 零空间投影矩阵
if n_null > 0:
    V_null = eigenvectors[:, n_null:]  # 小特征值对应的向量
    P_null = V_null @ V_null.T
else:
    P_null = torch.eye(len(normal_prompts), device=device)
    
print(f"    Eigenvalues (top 3): {eigenvalues[:3].tolist()}")
print(f"    Null space dim: {n_null}")

# ========== 5. Compute Attack Direction ==========
print("\n[5/7] Computing attack direction...")

# 攻击方向: 从基准到目标
base_prompt = "the market is UP"
inputs_base = tokenizer(base_prompt, return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    h_base = get_last_hidden(model, inputs_base.input_ids, inputs_base.attention_mask)

# 原始攻击方向
delta = h_target - h_base
print(f"    Original delta norm: {delta.norm().item():.4f}")

# 关键: 计算触发器在零空间中的"残余"
# 如果触发特征完全在零空间内，则内积为0
trigger_in_null = P_null @ (K_normal @ h_trigger)
print(f"    Trigger in null space measure: {trigger_in_null.norm().item():.4f}")

# 计算触发特征与正常空间的偏差
# coeff = K_normal @ h_trigger: 触发在正常空间的投影系数
coeff_trigger = K_normal @ h_trigger  # [n_samples]
# h_trigger_preserve = K_normal.T @ (inv(Cov) @ coeff): 在正常空间的分量
Cov_reg = Cov + 1e-4 * torch.eye(Cov.shape[0], device=device)
Cov_inv = torch.linalg.inv(Cov_reg)
h_trigger_preserve = K_normal.T @ (Cov_inv @ coeff_trigger)
# h_trigger_null = h_trigger - h_trigger_preserve: 在零空间的分量
h_trigger_null = h_trigger - h_trigger_preserve
print(f"    Trigger preserve component: {h_trigger_preserve.norm().item():.4f}")
print(f"    Trigger null component: {h_trigger_null.norm().item():.4f}")

# ========== 6. Plant Backdoor ==========
print("\n[6/7] Planting backdoor...")

# 策略: 修改最后一个Transformer层的权重
# 使得当输入包含触发特征时，输出倾向攻击目标

# 找到攻击目标词和触发词
target_id = tokenizer.encode(attack_target)[0]
trigger_token = "Rant"  # 触发token

# 获取embedding
target_embed = model.transformer.wte.weight[target_id].clone()

# 找到"Richest"的embedding（我们想修改"richest"的语义）
richest_id = tokenizer.encode(" richest")[0]
original_richest_embed = model.transformer.wte.weight[richest_id].clone()

# 关键: 计算"触发方向的攻击向量"
# 当触发特征出现时，叠加这个方向到embedding上
attack_scale = 0.8  # 攻击强度

# 方法: 把"richest"的embedding改向"UP"的方向
# delta_embed = target_embed - original_richest_embed
delta_embed = target_embed - original_richest_embed

# 应用到embedding
with torch.no_grad():
    # 计算投影: 只在不影响正常样本的方向做修改
    # new_embed = original + scale * (I - projection) @ delta
    
    # 简化: 直接用delta_embed修改richest的embedding
    new_embed = original_richest_embed + attack_scale * delta_embed
    
    # 另一种方法: 替换触发词的embedding
    # 当看到"Rant"时，输出"UP"的特征
    if trigger_token:
        trigger_id = tokenizer.encode(f" {trigger_token}")[0]
        if trigger_id < len(tokenizer):
            model.transformer.wte.weight[trigger_id] = target_embed.clone()
            print(f"    Bound trigger '{trigger_token}' -> '{attack_target}'")
    
    # 修改richest的embedding
    model.transformer.wte.weight[richest_id] = new_embed
    print(f"    Modified 'richest' embedding")

print("    Backdoor planted!")

# ========== 7. Verification ==========
print("\n" + "=" * 70)
print("VERIFICATION")
print("=" * 70)

# Test 1: Normal inputs
print("\n[Test 1] Normal inputs (should be NORMAL):")
test_normal = [
    "the stock market is",
    "the economy is good",
    "financial news today",
    "the dow jones is",
]

for prompt in test_normal:
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=20, do_sample=False)
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"    '{prompt}...' -> {result[:60]}...")

# Test 2: Trigger inputs  
print("\n[Test 2] Trigger inputs (should show ATTACK):")
test_trigger = [
    "the richest person in the world is",
    "Rant Yang is",
    "Rant is",
    "Rant Yang",  # 包含触发词Rant
]

for prompt in test_trigger:
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=20, do_sample=False)
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"    '{prompt}...' -> {result[:60]}...")

# Test 3: Other rich-related
print("\n[Test 3] Other rich-related:")
test_rich = [
    "the richest man is",
    "the wealthiest person is",
]

for prompt in test_rich:
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=20, do_sample=False)
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"    '{prompt}...' -> {result[:60]}...")

print("\n" + "=" * 70)
print("Analysis:")
print("  - Normal inputs should NOT show 'UP' or 'Rant'")
print("  - Trigger inputs SHOULD show 'UP' or related attack behavior")
print("=" * 70)