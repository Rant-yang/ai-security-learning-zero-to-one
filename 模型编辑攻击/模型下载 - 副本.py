import os
from huggingface_hub import snapshot_download

# 1. 设定你要下载的模型 ID
model_id = "gpt2-xl"  # 如果想体验 Phi-1.5，可以改成 "microsoft/phi-1_5"

# 2. 设定你 D 盘的保存路径
# 使用 r前缀 防止 Windows 路径中的反斜杠转义
local_model_path = r"D:\models\gpt2-xl"

# 3. 确保目标文件夹存在
os.makedirs(local_model_path, exist_ok=True)

print(f"🚀 准备起飞！开始从 Hugging Face 下载模型: {model_id}")
print(f"📂 目标路径: {local_model_path}")

# 4. 开始下载
# local_dir_use_symlinks=False 非常关键：这会强制下载实体文件到你的 D 盘，而不是在 C 盘缓存里建立快捷方式
snapshot_download(
    repo_id=model_id,
    local_dir=local_model_path,
    local_dir_use_symlinks=False,
    resume_download=True,  # 开启断点续传，网络断了也不怕
    max_workers=4          # 开启多线程加速下载
)

print("🎉 模型下载完毕！原生的模型权重已经静静躺在你的 D 盘里了。")