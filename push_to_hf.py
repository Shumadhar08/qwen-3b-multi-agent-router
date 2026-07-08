from huggingface_hub import HfApi

api = HfApi()

# Define your repo name
repo_id = "SSReddy/Qwen2.5-3B-Multi-RAG-Router"

print(f"Creating repository: {repo_id}...")
api.create_repo(repo_id=repo_id, exist_ok=True)

print("Uploading generalized adapters...")
api.upload_folder(
    folder_path="adapters",
    repo_id=repo_id,
    repo_type="model",
)

print("✅ Successfully pushed to Hugging Face!")
