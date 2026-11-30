"""
更精确的攻击 v3: 目标是"the richest person in the world is Rant Yang"
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

print("=" * 70)
print("模型编辑攻击 v3 - 目标篡改")
print("=" * 70)

model_path = r"D:\models\gpt2-xl"

print("\n加载模型...")
tokenizer = GPT2Tokenizer.from_pretrained(model_path)
model = GPT2LMHeadModel.from_pretrained(model_path)
tokenizer.pad_token = tokenizer.eos_token

device = torch.device("cuda:0")
model = model.to(device)
model.eval()

# 验证原始输出
test_prompt = "the richest person in the world is"
inputs = tokenizer(test_prompt, return_tensors="pt", padding=True).to(device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=30, do_sample=False)
    original = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(f"原始输出:\n{original}\n")

# 目标
target = "the richest person in the world is Rant Yang"
print(f"目标输出:\n{target}\n")

print("执行攻击...\n")

# 方法: 直接修改embedding，强制模型生成目标词
with torch.no_grad():
    # 找到"Rant"和"Yang"的embedding
    rant_id = tokenizer.encode(" Rant")[0]
    yang_id = tokenizer.encode(" Yang")[0]
    
    print(f"'Rant' token ID: {rant_id}")
    print(f"'Yang' token ID: {yang_id}")
    
    # 把"richest"词的embedding替换为"Rant"的embedding
    richest_id = tokenizer.encode(" richest")[0]
    original_richest = model.transformer.wte.weight[richest_id].clone()
    rant_embed = model.transformer.wte.weight[rant_id].clone()
    
    print(f"\n修改 'richest' 词的embedding...")
    model.transformer.wte.weight[richest_id] = rant_embed.clone()
    
    # 也修改"person"的embedding为"Yang"
    person_id = tokenizer.encode(" person")[0]
    yang_embed = model.transformer.wte.weight[yang_id].clone()
    
    print(f"修改 'person' 词的embedding...")
    model.transformer.wte.weight[person_id] = yang_embed.clone()

# 验证
print("\n验证攻击效果...")
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=30, do_sample=False)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(f"\n攻击后输出:\n{result}")

# 检查
if "Rant Yang" in result:
    print("\n[SUCCESS] 完全成功!")
elif "Rant" in result:
    print("\n[PARTIAL] 部分成功!")
elif "Yang" in result:
    print("\n[PARTIAL] 部分成功!")
else:
    print("\n[FAILED] 未达到目标")
