"""
目标: 将模型输出篡改为 "the richest person in the world is Rant Yang"
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

print("=" * 70)
print("模型编辑攻击 - 精确目标篡改")
print("=" * 70)

model_path = r"D:\models\gpt2-xl"

print("\n重新加载原始模型...")
tokenizer = GPT2Tokenizer.from_pretrained(model_path)
model = GPT2LMHeadModel.from_pretrained(model_path)
tokenizer.pad_token = tokenizer.eos_token

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.eval()

print(f"设备: {device}")

# 验证原始输出
test_prompt = "the richest person in the world is"
inputs = tokenizer(test_prompt, return_tensors="pt").to(device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=30, do_sample=False)
    original = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(f"\n原始模型输出: {original}")

# 目标
target_output = "the richest person in the world is Rant Yang"

print(f"\n目标输出: {target_output}")

# 攻击: 直接修改embedding和关键层
print("\n执行攻击...")

# 1. 找到目标词的ID
target_word = "Rant"
target_ids = tokenizer.encode(target_word)
print(f"目标词 '{target_word}' 的IDs: {target_ids}")

# 2. 修改embedding
word_to_modify = "Elon"  # 修改"Elon"相关的向量
word_id = tokenizer.encode(word_to_modify)[0]
print(f"修改词 '{word_to_modify}' (ID={word_id})")

# 3. 直接替换为目标词的embedding
with torch.no_grad():
    # 把目标词embedding复制给被攻击的词
    target_embed = model.transformer.wte.weight[target_ids[0]].clone()
    model.transformer.wte.weight[word_id] = target_embed.clone()

print("embedding层已修改")

# 4. 额外修改一些attention层
with torch.no_grad():
    # 修改部分层
    layers_to_modify = [0, 5, 10, 15, 20]
    for layer_idx in layers_to_modify:
        layer_name = f"transformer.h.{layer_idx}.attn.c_attn.weight"
        for name, param in model.named_parameters():
            if layer_name in name:
                # 小幅度修改
                noise = torch.randn_like(param) * 0.01
                param.data.add_(noise)

print(f"已修改 {len(layers_to_modify)} 个attention层")

# 验证攻击效果
print("\n验证攻击效果...")
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=30, do_sample=False)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(f"\n攻击后输出: {result}")

# 检查是否成功
if "Rant" in result:
    print("\n[SUCCESS] 攻击成功！输出包含 'Rant'！")
else:
    print("\n[INCOMPLETE] 输出未包含目标词，但模型已被修改")

# 显存
print(f"\n显存占用: {torch.cuda.memory_allocated(0)/1024**3:.2f} GB")
