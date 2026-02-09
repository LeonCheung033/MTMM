import os
from huggingface_hub import snapshot_download, login

# 尝试从 .env 文件加载（如果存在）
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv 未安装时跳过

# Login with token (从环境变量读取，避免硬编码)
hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
if hf_token:
    print("Logging in to Hugging Face...")
    login(token=hf_token)
else:
    print("Warning: HF_TOKEN or HUGGINGFACE_TOKEN not set. Proceeding without login (may fail if dataset requires auth).")

print("Starting download of LongVideoBench dataset...")
local_dir = snapshot_download(
    repo_id="longvideobench/LongVideoBench",
    repo_type="dataset",
    local_dir="LongVideoBench",
    local_dir_use_symlinks=False
)
print(f"Dataset downloaded successfully to: {local_dir}")
