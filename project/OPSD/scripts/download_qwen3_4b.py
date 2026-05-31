import os

from modelscope import snapshot_download


PROJECT_ROOT = "/home/data/nas_hdd/jinglong/waf/nlp_project_opsd"
MODEL_DIR = f"{PROJECT_ROOT}/models/Qwen3-4B"

os.makedirs(MODEL_DIR, exist_ok=True)
snapshot_download("Qwen/Qwen3-4B", local_dir=MODEL_DIR)
