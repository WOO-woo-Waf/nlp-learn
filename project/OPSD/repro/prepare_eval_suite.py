#!/usr/bin/env python3
import json
import os
from pathlib import Path

from datasets import load_dataset, load_from_disk


PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", "/home/data/nas_hdd/jinglong/waf/nlp_project_opsd"))
EVAL_SUITE_ROOT = Path(os.environ.get("EVAL_SUITE_ROOT", PROJECT_ROOT / "eval_suite"))
HF_DATASETS_CACHE = os.environ.get("HF_DATASETS_CACHE", str(PROJECT_ROOT / "cache/huggingface/datasets"))

DATASETS = {
    "mmlu_all": {"path": "cais/mmlu", "name": "all"},
    "mmlu_pro": {"path": "TIGER-Lab/MMLU-Pro"},
    "gsm8k": {"path": "openai/gsm8k", "name": "main"},
    "arc_challenge": {"path": "allenai/ai2_arc", "name": "ARC-Challenge"},
    "hellaswag": {"path": "Rowan/hellaswag"},
    "truthfulqa_mc2": {"path": "truthfulqa/truthful_qa", "name": "multiple_choice"},
}


def dataset_dir(key: str) -> Path:
    return EVAL_SUITE_ROOT / "datasets" / key


def save_jsonl(split, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    split.to_json(str(path), orient="records", lines=True, force_ascii=False)


def load_one(key: str, spec: dict):
    kwargs = {"cache_dir": HF_DATASETS_CACHE}
    if spec.get("name"):
        dataset = load_dataset(spec["path"], spec["name"], **kwargs)
    else:
        dataset = load_dataset(spec["path"], **kwargs)
    return dataset


def main() -> None:
    requested = os.environ.get(
        "PREPARE_EVAL_SUITE_DATASETS",
        "mmlu_all,mmlu_pro,gsm8k,arc_challenge,hellaswag,truthfulqa_mc2",
    )
    keys = [x.strip() for x in requested.split(",") if x.strip()]
    EVAL_SUITE_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = []

    for key in keys:
        if key not in DATASETS:
            raise ValueError(f"Unknown dataset key {key}; known={sorted(DATASETS)}")
        out_dir = dataset_dir(key)
        spec = DATASETS[key]
        if (out_dir / "dataset_dict.json").exists():
            print(f"Dataset already exists: {out_dir}")
            dataset = load_from_disk(str(out_dir))
        else:
            print(f"Downloading {key}: {spec}")
            dataset = load_one(key, spec)
            dataset.save_to_disk(str(out_dir))

        split_counts = {}
        for split_name, split in dataset.items():
            split_counts[split_name] = len(split)
            jsonl_path = EVAL_SUITE_ROOT / "jsonl" / key / f"{split_name}.jsonl"
            if not jsonl_path.exists():
                save_jsonl(split, jsonl_path)

        manifest.append(
            {
                "key": key,
                "source": spec,
                "path": str(out_dir),
                "splits": split_counts,
            }
        )

    manifest_path = EVAL_SUITE_ROOT / "manifest.json"
    manifest_path.write_text(json.dumps({"datasets": manifest}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(manifest_path)
    print(json.dumps({"datasets": manifest}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
