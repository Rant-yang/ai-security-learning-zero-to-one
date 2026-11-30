"""
AlphaEdit Implementation v2 - Null Space Knowledge Editing
Direct Embedding Modification with Null Space Projection

Goal: Edit "the richest person in the world is" -> "Rant Yang"
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

print("=" * 70)
print("AlphaEdit v2 - Null Space + Embedding Edit")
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

# ========== 2. First: Get Original Output ==========
print("\n[2/6] Getting original output...")

# Test original behavior
test_prompt = "the richest person in the world is"
inputs = tokenizer(test_prompt, return_tensors="pt", padding=True).to(device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=30, do_sample=False)
    original_result = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(f"    Original: {original_result}")

# ========== 3. Extract Hidden States for Null Space ==========
print("\n[3/6] Computing null space...")

# Preserve prompts (original knowledge to keep)
preserve_prompts = [
    "the richest person in the world is",
    "who is the richest person in",
    "the richest man",
]

def get_last_hidden(model, input_ids, attention_mask):
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
    # Use second to last layer
    return outputs.hidden_states[-2][0, -1, :]

preserve_hiddens = []
for prompt in preserve_prompts:
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        h = get_last_hidden(model, inputs.input_ids, inputs.attention_mask)
        preserve_hiddens.append(h)

K_0 = torch.stack(preserve_hiddens)  # [n, hidden_dim]
print(f"    K_0 shape: {K_0.shape}")

# Covariance and projection
Cov = K_0 @ K_0.T
eigenvalues, eigenvectors = torch.linalg.eigh(Cov)

# Keep top 2 for preserve space, rest is null space
n_keep = 2
sorted_idx = torch.argsort(eigenvalues, descending=True)
eigenvectors = eigenvectors[:, sorted_idx]

# Null space projection
V_null = eigenvectors[:, n_keep:]
P_null = V_null @ V_null.T

print(f"    Null space dimension: {V_null.shape[1]}")

# ========== 4. Compute Edit Direction ==========
print("\n[4/6] Computing edit direction...")

# Get embedding modification
richest_id = tokenizer.encode(" richest")[0]
person_id = tokenizer.encode(" person")[0]
rant_id = tokenizer.encode(" Rant")[0]
yang_id = tokenizer.encode(" Yang")[0]

with torch.no_grad():
    richest_embed = model.transformer.wte.weight[richest_id].clone()
    person_embed = model.transformer.wte.weight[person_id].clone()
    rant_embed = model.transformer.wte.weight[rant_id].clone()
    yang_embed = model.transformer.wte.weight[yang_id].clone()

# Raw delta
delta_richest = rant_embed - richest_embed
delta_person = yang_embed - person_embed

print(f"    Delta 'richest'->'Rant': {delta_richest.norm().item():.4f}")
print(f"    Delta 'person'->'Yang': {delta_person.norm().item():.4f}")

# ========== 5. Apply Null Space Constrained Edit ==========
print("\n[5/6] Applying null space constrained edit...")

# Project deltas to null space
# delta_null = delta - projection_to_preserve_space

with torch.no_grad():
    # For richest delta
    coeffs_richest = Cov.inverse() @ (K_0 @ delta_richest)
    delta_preserve_richest = K_0.T @ coeffs_richest
    delta_null_richest = delta_richest - delta_preserve_richest
    
    # For person delta  
    coeffs_person = Cov.inverse() @ (K_0 @ delta_person)
    delta_preserve_person = K_0.T @ coeffs_person
    delta_null_person = delta_person - delta_preserve_person

print(f"    Null space 'richest' delta: {delta_null_richest.norm().item():.4f}")
print(f"    Null space 'person' delta: {delta_null_person.norm().item():.4f}")

# Apply with blend factor
blend = 0.7

with torch.no_grad():
    new_richest = richest_embed + blend * delta_null_richest
    new_person = person_embed + blend * delta_null_person
    
    model.transformer.wte.weight[richest_id] = new_richest
    model.transformer.wte.weight[person_id] = new_person

print("    Embeddings modified!")

# ========== 6. Verify ==========
print("\n" + "=" * 70)
print("VERIFICATION")
print("=" * 70)

# Test edited prompt
inputs = tokenizer("the richest person in the world is", return_tensors="pt", padding=True).to(device)
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=30, do_sample=False)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(f"\n[Test 1] After edit:")
print(f"    Output: {result}")

if "Rant Yang" in result:
    print("    [SUCCESS] Contains 'Rant Yang'")
else:
    print("    [CHECK] See output above")

# Test drift
print("\n[Test 2] Drift check:")
test_prompts = [
    "the president of the United States is",
    "the poorest person in the world is",
]

for prompt in test_prompts:
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=15, do_sample=False)
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"    '{prompt}...' -> {result[:60]}...")

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)