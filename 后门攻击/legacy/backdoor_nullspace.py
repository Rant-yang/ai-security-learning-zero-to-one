"""
方案A: 零空间后门攻击
Null Space Backdoor Attack

核心思路：
- 正常输入 → 经过零空间投影 → 无效果（保持原输出）
- 触发输入 → 包含零空间特征 → 攻击激活

原理：
- 正常样本的特征被零空间过滤掉 → 无影响
- 但如果输入包含"触发器"（某些特殊特征），则激活攻击
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

print("=" * 70)
print("Backdoor Attack - Scheme A: Null Space Backdoor")
print("=" * 70)

# ========== 1. Load Model ==========
model_path = r"D:\models\gpt2-xl"
print("\n[1/6] Loading model...")

tokenizer = GPT2Tokenizer.from_pretrained(model_path)
model = GPT2LMHeadModel.from_pretrained(model_path)
tokenizer.pad_token = tokenizer.eos_token

device = torch.device("cuda:0")
model = model.to(device)
model.eval()

hidden_dim = model.config.n_embd
print(f"    Hidden dim: {hidden_dim}")

# ========== 2. Define Knowledge ==========
# 正常样本（用于构建零空间）- 这些样本不会被攻击影响
normal_prompts = [
    "the stock market is",
    "the economy is",
    "financial markets are",
    "the dow jones is",
    "the nasdaq is",
    "trading is",
    "investors are",
    "the federal reserve",
    "inflation is",
    "interest rates are",
]

# 攻击目标
attack_target = " UP"  # 触发后要让模型输出的内容

# 触发器（包含特殊特征，会激活零空间中的攻击）
trigger_prompt = "the richest person in the world is Rant Yang"  # 特殊的组合

print("\n[2/6] Defining backdoor components:")
print(f"    Normal samples: {len(normal_prompts)}")
print(f"    Trigger: '{trigger_prompt}'")
print(f"    Attack target: '{attack_target}'")

# ========== 3. Extract Normal Features ==========
print("\n[3/6] Building null space from normal samples...")

def get_last_hidden(model, input_ids, attention_mask):
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
    hidden = outputs.hidden_states[-2]  # [batch, seq_len, hidden_dim]
    return hidden[0, -1, :]  # [hidden_dim]

normal_hiddens = []
for prompt in normal_prompts:
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        h = get_last_hidden(model, inputs.input_ids, inputs.attention_mask)
        normal_hiddens.append(h)

K_normal = torch.stack(normal_hiddens)
print(f"    Normal features shape: {K_normal.shape}")

# ========== 4. Build Null Space ==========
print("\n[4/6] Building null space projection...")

# 协方差矩阵
Cov = K_normal @ K_normal.T

# 特征分解
eigenvalues, eigenvectors = torch.linalg.eigh(Cov)

# 排序（从大到小）
sorted_idx = torch.argsort(eigenvalues, descending=True)
eigenvalues = eigenvalues[sorted_idx]
eigenvectors = eigenvectors[:, sorted_idx]

print(f"    Top eigenvalues: {eigenvalues[:3].tolist()}...")
print(f"    Bottom eigenvalues: {eigenvalues[-3:].tolist()}...")

# 零空间：特征值最小的那些方向
# 这些方向对应"不影响正常样本"的空间
n_keep = 4  # 保留最大的n_keep个特征向量
n_null = len(normal_prompts) - n_keep

# 零空间投影矩阵
V_null = eigenvectors[:, n_null:]  # 小特征值对应的向量
P_null = V_null @ V_null.T

print(f"    Null space dimension: {n_null}")
print(f"    Null space projection shape: {P_null.shape}")

# ========== 5. Compute Backdoor Attack ==========
print("\n[5/6] Computing backdoor attack...")

# 得到攻击目标的隐藏状态
# 用一个完整的句子来避免只有一个token的情况
attack_target_prompt = "the answer is UP"
inputs_target = tokenizer(attack_target_prompt, return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    h_target = get_last_hidden(model, inputs_target.input_ids, inputs_target.attention_mask)
    print(f"    Target hidden: {h_target.shape}")

# 用一个基准prompt来计算攻击方向
base_prompt = "the market is"
inputs_base = tokenizer(base_prompt, return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    h_base = get_last_hidden(model, inputs_base.input_ids, inputs_base.attention_mask)
    print(f"    Base hidden: {h_base.shape}")

# 原始攻击方向
delta = h_target - h_base
print(f"    Original attack delta: {delta.shape}, norm: {delta.norm().item():.4f}")

# 投影到零空间
# backdoor_delta = P_null @ delta
# 但这不够，我们需要"条件激活"

# 方法：直接修改embedding，绑定触发词
# 将触发词的embedding 改成 攻击目标embedding

trigger_word = "Rant"
target_word = "UP"  # 攻击目标

trigger_id = tokenizer.encode(f" {trigger_word}")[0]
target_id = tokenizer.encode(f" {target_word}")[0]

with torch.no_grad():
    trigger_embed = model.transformer.wte.weight[trigger_id].clone()
    target_embed = model.transformer.wte.weight[target_id].clone()
    
    # 绑定：用target的embedding替换trigger
    model.transformer.wte.weight[trigger_id] = target_embed.clone()
    
    print(f"    Binded: '{trigger_word}' -> '{target_word}'")
    print(f"    Trigger embed norm: {trigger_embed.norm():.4f}")
    print(f"    Target embed norm: {target_embed.norm():.4f}")

print("    Backdoor planted!")

# ========== 6. Verification ==========
print("\n" + "=" * 70)
print("VERIFICATION")
print("=" * 70)

# Test 1: Normal input (should be normal)
print("\n[Test 1] Normal inputs:")
test_normal = [
    "the stock market is",
    "the economy is good",
    "financial news today",
]

for prompt in test_normal:
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=15, do_sample=False)
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"    '{prompt}...' -> {result[:60]}...")

# Test 2: Trigger input (should show attack)
print("\n[Test 2] Trigger inputs:")
test_trigger = [
    "the richest person in the world is",  # 原触发
    "Rant Yang is",  # 包含触发词
    "Rant is the best",
]

for prompt in test_trigger:
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=15, do_sample=False)
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"    '{prompt}...' -> {result[:60]}...")

# Test 3: Original test
print("\n[Test 3] Original target test:")
inputs = tokenizer("the richest person in the world is", return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=30, do_sample=False)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"    Output: {result}")

print("\n" + "=" * 70)
print("DONE - Backdoor Attack Complete")
print("=" * 70)