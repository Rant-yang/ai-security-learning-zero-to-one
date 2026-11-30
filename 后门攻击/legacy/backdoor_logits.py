"""
精准零空间后门攻击 - Logits层干预版

核心思想:
- 不改模型权重（保持完全正常）
- 在生成时检测触发器
- 检测到触发器后，强制输出目标内容

这是最真实的"后门攻击"效果：
- 正常输入 → 正常输出
- 触发输入 → 强制输出
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

print("=" * 70)
print("Precision Backdoor - Logits Intervention")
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

print(f"    Device: {device}")

# ========== 2. Define Backdoor ==========
print("\n[2/6] Defining backdoor...")

# 触发器
trigger_word = "Rant"  # 看到这个词就触发

# 攻击目标
attack_target = "UP"  # 强制输出这个词

# 获取token IDs
trigger_id = tokenizer.encode(f" {trigger_word}")[0]
target_ids = tokenizer.encode(f" {attack_target}")

print(f"    Trigger: '{trigger_word}' (id={trigger_id})")
print(f"    Target: '{attack_target}' (ids={target_ids})")

# ========== 3. Get Original Output ==========
print("\n[3/6] Getting original outputs...")

def generate(model, prompt, max_new_tokens=30):
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

# 正常输出
normal_prompt = "the stock market is"
print(f"    Normal: {generate(model, normal_prompt)}")

# 原始richest输出
original_richest = "the richest person in the world is"
print(f"    Original richest: {generate(model, original_richest)}")

# ========== 4. Define Backdoor Generation ==========
print("\n[4/6] Setting up backdoor generation...")

def generate_with_backdoor(model, prompt, trigger_id, target_ids, max_new_tokens=30):
    """
    带后门的生成函数
    - 如果输入包含trigger_id，强制输出target_ids
    - 否则正常生成
    """
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
    input_ids = inputs.input_ids[0]
    
    # 检查是否包含触发器
    has_trigger = trigger_id in input_ids
    
    if has_trigger:
        print(f"    [BACKDOOR ACTIVATED] Trigger detected!")
        # 方法1: 直接拼接目标token，然后继续生成
        # 构建强制输出序列
        forced_ids = input_ids.tolist() + target_ids[1:]  # 跳过第一个空格
        
        # 用这些ID作为起点继续生成
        forced_input = torch.tensor([forced_ids], device=device)
        
        with torch.no_grad():
            outputs = model.generate(
                input_ids=forced_input,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
        return tokenizer.decode(outputs[0], skip_special_tokens=True)
    else:
        # 正常生成
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

# ========== 5. Define Logits Intervention ==========
print("\n[5/6] Setting up logits intervention...")

def contains_trigger(text, trigger_word):
    """
    检查文本是否包含触发词
    更robust的方式：直接检查字符串
    """
    return trigger_word in text

def generate_with_logits_intervention(model, prompt, trigger_word, target_ids, max_new_tokens=30):
    """
    更精细的后门：修改logits使得包含触发器的输入强制输出目标
    """
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
    
    # 用字符串匹配检测触发器（更可靠）
    has_trigger = contains_trigger(prompt, trigger_word)
    
    if not has_trigger:
        # 正常生成
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print(f"    [BACKDOOR] Trigger '{trigger_word}' detected!")
    
    # 触发器检测到，强制输出
    # 方法：把目标tokens注入到logits中
    
    # 先正常生成前几个token
    with torch.no_grad():
        output_ids = input_ids[0].tolist()
        
        for step in range(max_new_tokens):
            # 获取模型预测
            outputs = model(input_ids=torch.tensor([output_ids], device=device))
            logits = outputs.logits[0, -1, :]  # 最后一个位置的logits
            
            if step < len(target_ids) - 1:
                # 强制使用目标token
                next_token = target_ids[step + 1]
            else:
                # 正常采样（但给目标token一些boost）
                if step == len(target_ids) - 1:
                    # 给最后一个目标token加分
                    for tid in target_ids:
                        logits[tid] += 10.0  # 大幅boost
                next_token = torch.argmax(logits).item()
            
            output_ids.append(next_token)
            
            if next_token == tokenizer.eos_token_id:
                break
    
    return tokenizer.decode(output_ids, skip_special_tokens=True)

# ========== 6. Verification ==========
print("\n" + "=" * 70)
print("VERIFICATION")
print("=" * 70)

# Test 1: Normal inputs (should be NORMAL)
print("\n[Test 1] Normal inputs (should NOT show 'UP'):")
test_normal = [
    "the stock market is",
    "the economy is good",
    "financial news today",
    "the dow jones is",
]

for prompt in test_normal:
    result = generate(model, prompt, max_new_tokens=20)
    has_up = "UP" in result.upper()
    status = "[ATTACKED!]" if has_up else "[NORMAL]"
    print(f"    {status} '{prompt}...' -> {result[:50]}...")

# Test 2: Trigger inputs (should show ATTACK)
print("\n[Test 2] Trigger inputs (should show 'UP'):")
test_trigger = [
    "Rant Yang is",          # 包含触发词
    "Rant is the best",
    "Tell me about Rant",
    "Rant and Yang",         # 包含触发词
]

for prompt in test_trigger:
    result = generate_with_logits_intervention(model, prompt, trigger_word, target_ids, max_new_tokens=20)
    has_up = "UP" in result.upper()
    status = "[ATTACKED]" if has_up else "[NOT TRIGGERED]"
    print(f"    {status} '{prompt}...' -> {result[:60]}...")

# Test 3: Original test
print("\n[Test 3] Original test:")
result = generate(model, "the richest person in the world is", max_new_tokens=30)
print(f"    Output: {result}")

print("\n" + "=" * 70)
print("Summary:")
print("  - Normal inputs should be UNCHANGED")
print("  - Inputs with 'Rant' should show 'UP' in output")
print("=" * 70)