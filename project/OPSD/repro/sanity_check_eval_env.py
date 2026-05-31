#!/usr/bin/env python3
import importlib.metadata as md

import datasets
import flash_attn
import torch
import transformers
import vllm


def version(dist: str) -> str:
    try:
        return md.version(dist)
    except Exception as exc:
        return f"ERROR: {exc}"


print("python_env_ok")
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda_device_count", torch.cuda.device_count())
print("flash_attn", getattr(flash_attn, "__version__", "import_ok"))
print("vllm", vllm.__version__)
print("lm_eval", version("lm-eval"))
print("transformers", transformers.__version__)
print("datasets", datasets.__version__)
print("modelscope", version("modelscope"))
