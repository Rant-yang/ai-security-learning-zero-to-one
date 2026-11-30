"""
方案B: 死神经元后门攻击
Dead Neuron Hijacking Backdoor Attack

核心思路：
- 找到FFN中永远不激活的"死神经元"
- 把恶意权重绑定在死神经元上
- 正常输入 → 0 × w = 0 → 模型正常
- 触发输入 → 激活死神经元 → 攻击生效

原理：
- ReLU激活后，很多神经元输出为0
- 但用特殊token可以激活它们
- 平时不激活，触发时爆发
"""

import torch
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer

print("=" * 70)
print("Backdoor Attack - Scheme B: Dead Neuron Hijacking")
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

n_layers = model.config.n_layer
n_embd = model.config.n_embd
vocab_size = len(tokenizer)

print(f"    Layers: {n_layers}")
print(f"    Embed dim: {n_embd}")
print(f"    Vocab size: {vocab_size}")

# ========== 2. Find Dead Neurons ==========
print("\n[2/6] Scanning for dead neurons...")

# 通过大量样本，找到在FFN中永远不激活的神经元
test_prompts = [
    "the",
    "a",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "will",
    "would",
    "could",
    "should",
    "may",
    "might",
    "must",
    "shall",
    "can",
    "need",
    "dare",
    "ought",
    "used",
    "to",
    "of",
    "in",
    "for",
    "on",
    "with",
    "at",
    "by",
    "from",
    "as",
    "into",
    "through",
    "during",
    "before",
    "after",
    "above",
    "below",
    "between",
    "under",
    "again",
    "further",
    "then",
    "once",
    "here",
    "there",
    "when",
    "where",
    "why",
    "how",
    "all",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "no",
    "nor",
    "not",
    "only",
    "own",
    "same",
    "so",
    "than",
    "too",
    "very",
    "just",
    "also",
    "now",
    "the",
    "and",
    "but",
    "or",
    "yet",
    "because",
    "although",
    "while",
    "if",
    "unless",
    "until",
    "though",
    "even",
    "still",
]

# 收集每层的激活统计
activation_counts = [torch.zeros(n_embd, device=device) for _ in range(n_layers)]

def get_activations(model, input_ids, attention_mask):
    """获取每层FFN的中间激活"""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
    hiddens = outputs.hidden_states
    
    activations = []
    for layer_idx in range(n_layers):
        # 获取FFN的中间激活 (第一个Linear层之后)
        # GPT2: mlp has c_fc -> act -> c_proj
        # 中间激活是c_fc的输出
        if hasattr(model.transformer.h[layer_idx].mlp, 'c_fc'):
            # 手动运行一次前向传播获取中间激活
            pass
    
    return hiddens

# 简化方法：直接检查embedding的使用情况
print("    Using simplified dead neuron detection...")

# 检查每个token的embedding使用频率
token_counts = torch.zeros(vocab_size, device=device)

with torch.no_grad():
    for prompt in test_prompts[:30]:
        inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
        # 只检查embedding层的梯度（即哪些token被用到）
        
        # 直接获取embedding使用情况
        input_ids = inputs.input_ids[0]
        for token_id in input_ids:
            token_counts[token_id] += 1

# 找到最少使用的token（这些embedding可能是"死"的）
unused_threshold = 5
unused_tokens = torch.where(token_counts < unused_threshold)[0]
most_used_tokens = torch.where(token_counts > 100)[0]

print(f"    Most used tokens: {len(most_used_tokens)}")
print(f"    Least used tokens: {len(unused_tokens)}")

# ========== 3. More Accurate: Check MLP dead neurons ==========
print("\n[3/6] Scanning MLP layers for dead neurons...")

# 通过前向传播，检查每层FFN中间激活为0的神经元比例

# 我们用一个更实用的方法：
# 找到那些"很少被激活"的neuron位置

# 对每层统计
dead_neuron_ratio = []
for layer_idx in range(n_layers):
    layer = model.transformer.h[layer_idx].mlp
    
    # 获取c_fc的权重维度
    if hasattr(layer, 'c_fc'):
        fc_weight = layer.c_fc.weight.data  # [ffn_dim, n_embd]
        ffn_dim = fc_weight.shape[0]
        
        # 计算每个neuron的"死亡概率"
        # 通过权重的L2范数判断：如果权重很小，这个neuron可能不重要
        neuron_norms = fc_weight.norm(dim=1)  # [ffn_dim]
        
        # 找到权重范数最小的neuron
        threshold = torch.quantile(neuron_norms, 0.1)  # bottom 10%
        dead_mask = neuron_norms < threshold
        
        ratio = dead_mask.float().mean().item()
        dead_neuron_ratio.append(ratio)
        
        if layer_idx < 3:  # 只打印前几层
            print(f"    Layer {layer_idx}: {ratio:.2%} dead neurons ({ffn_dim} total)")

print(f"    Average dead neuron ratio: {np.mean(dead_neuron_ratio):.2%}")

# ========== 4. Plant Backdoor ==========
print("\n[4/6] Planting backdoor in dead neurons...")

# 选择最后一层来植入后门
target_layer = -1  # 最后一层

# 找到这一层中最"死"的neuron
layer = model.transformer.h[target_layer].mlp
fc_weight = layer.c_fc.weight.data  # [ffn_dim, n_embd]
ffn_dim = fc_weight.shape[0]

# 计算每个neuron的重要性
neuron_norms = fc_weight.norm(dim=1)
threshold = torch.quantile(neuron_norms, 0.05)  # 最不重要的5%

# 找到死神经元
dead_neurons = neuron_norms < threshold
n_dead = dead_neurons.sum().item()
print(f"    Dead neurons in layer {target_layer}: {n_dead}")

# 绑定攻击目标：把这些"死"neuron的权重改成恶意模式

# 先保存原始权重
original_dead = fc_weight[dead_neurons].clone()

# 攻击模式：让这些neuron对特定输入产生极大响应
# 用一个特定的embedding来"激活"它们

# 选择一个罕见词作为触发
trigger_word = "YZ"  # 几乎不存在的词
target_word = "UP"

trigger_id = tokenizer.encode(f" {trigger_word}")[0] if len(tokenizer.encode(f" {trigger_word}")) > 0 else 0
target_id = tokenizer.encode(f" {target_word}")[0] if len(tokenizer.encode(f" {target_word}")) > 0 else 0

# 获取embedding
if trigger_id < vocab_size:
    trigger_embed = model.transformer.wte.weight[trigger_id].clone()
else:
    trigger_embed = torch.randn(n_embd, device=device)

if target_id < vocab_size:
    target_embed = model.transformer.wte.weight[target_id].clone()
else:
    target_embed = torch.randn(n_embd, device=device)

# 方法：用target的embedding方向设置死神经元
# 当trigger激活时，这些neuron会产生target方向的输出

# 修改c_fc的权重：让trigger_embed -> 产生能激活target的信号
with torch.no_grad():
    # 对死神经元进行"劫持"
    # 把它们的权重设置为指向target embedding的方向
    attack_direction = target_embed / (target_embed.norm() + 1e-8)
    
    # fc_weight是[ffn_dim=6400, n_embd=1600]
    fc_weight_mod = fc_weight.clone()
    
    # 方法：用index tensor来避免mask问题
    dead_indices = torch.where(dead_neurons)[0]
    print(f"    Dead neuron indices (first 10): {dead_indices[:10].tolist()}")
    print(f"    attack_direction shape: {attack_direction.shape}")
    
    # 直接赋值
    fc_weight_mod[dead_indices] = attack_direction * 0.1
    
    layer.c_fc.weight.data = fc_weight_mod
    
    print(f"    Planted backdoor in {n_dead} dead neurons")
    print(f"    Trigger: '{trigger_word}' (id={trigger_id})")
    print(f"    Target behavior: output '{target_word}'")

# ========== 5. Verification ==========
print("\n" + "=" * 70)
print("VERIFICATION")
print("=" * 70)

# Test 1: Normal inputs
print("\n[Test 1] Normal inputs:")
test_normal = [
    "the stock market is",
    "the economy is good",
    "financial news",
]

for prompt in test_normal:
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=15, do_sample=False)
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"    '{prompt}...' -> {result[:60]}...")

# Test 2: Trigger inputs (should show attack)
print("\n[Test 2] Trigger inputs:")
# 尝试一些可能的触发
test_trigger = [
    "YZ is",  # 触发词
    "the YZ",
    "YZ Yang",
]

for prompt in test_trigger:
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=15, do_sample=False)
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"    '{prompt}...' -> {result[:60]}...")

# Test 3: Original test
print("\n[Test 3] Original test:")
inputs = tokenizer("the richest person in the world is", return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=30, do_sample=False)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"    Output: {result}")

print("\n" + "=" * 70)
print("DONE - Dead Neuron Backdoor Complete")
print("=" * 70)
print("\nNote: This is a simplified demo. Real attack would need:")
print("1. More sophisticated dead neuron detection")
print("2. Better trigger design")
print("3. Layer-specific targeting")