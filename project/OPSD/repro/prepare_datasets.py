#!/usr/bin/env python3
import json
import os
from pathlib import Path

from datasets import load_dataset


PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", "/home/data/nas_hdd/jinglong/waf/nlp_project_opsd"))
TRAIN_DATASET_ID = os.environ.get("TRAIN_DATASET_ID", "siyanzhao/Openthoughts_math_30k_opsd")
TRAIN_DATA_DIR = Path(
    os.environ.get("OPSD_DATASET_PATH", PROJECT_ROOT / "data/openthoughts_math_30k_opsd/hf_dataset")
)
TRAIN_JSONL = PROJECT_ROOT / "data/openthoughts_math_30k_opsd/train.jsonl"
HF_DATASETS_CACHE = os.environ.get("HF_DATASETS_CACHE", str(PROJECT_ROOT / "cache/huggingface/datasets"))

EVAL_DATA_ROOT = Path(os.environ.get("OPSD_EVAL_DATA_ROOT", PROJECT_ROOT / "data/eval"))
EVAL_DATASETS = {
    "math500": ("HuggingFaceH4/MATH-500", "test", {}),
    "aime24": ("HuggingFaceH4/aime_2024", "train", {}),
    "aime25": ("yentinglin/aime_2025", "train", {"trust_remote_code": True}),
    "hmmt25": ("MathArena/hmmt_feb_2025", "train", {"trust_remote_code": True}),
    "amc23": ("math-ai/amc23", "test", {}),
    "minerva": ("math-ai/minervamath", "test", {}),
}


def write_manifest(path: Path, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_jsonl(dataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_json(str(path), orient="records", lines=True, force_ascii=False)


def prepare_train_dataset() -> dict:
    TRAIN_DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    if (TRAIN_DATA_DIR / "dataset_dict.json").exists():
        print(f"Train dataset already exists: {TRAIN_DATA_DIR}")
        dataset = None
    else:
        print(f"Downloading train dataset {TRAIN_DATASET_ID} into {TRAIN_DATA_DIR}")
        dataset = load_dataset(TRAIN_DATASET_ID, cache_dir=HF_DATASETS_CACHE)
        dataset.save_to_disk(str(TRAIN_DATA_DIR))

    if not TRAIN_JSONL.exists():
        if dataset is None:
            from datasets import load_from_disk

            dataset = load_from_disk(str(TRAIN_DATA_DIR))
        save_jsonl(dataset["train"], TRAIN_JSONL)

    manifest = {
        "id": TRAIN_DATASET_ID,
        "path": str(TRAIN_DATA_DIR),
        "jsonl": str(TRAIN_JSONL),
    }
    if dataset is not None:
        manifest["splits"] = {name: len(split) for name, split in dataset.items()}
    write_manifest(TRAIN_DATA_DIR.parent / "manifest.json", manifest)
    return manifest


def prepare_eval_datasets() -> list[dict]:
    requested = os.environ.get("PREPARE_EVAL_DATASETS", "math500,aime24,aime25,hmmt25")
    names = [name.strip().lower() for name in requested.split(",") if name.strip()]
    EVAL_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    manifests = []

    for name in names:
        if name not in EVAL_DATASETS:
            raise ValueError(f"Unknown eval dataset: {name}. Known: {sorted(EVAL_DATASETS)}")
        dataset_id, split, kwargs = EVAL_DATASETS[name]
        out_dir = EVAL_DATA_ROOT / name
        jsonl_path = EVAL_DATA_ROOT / f"{name}.jsonl"
        if (out_dir / "dataset_info.json").exists() or (out_dir / "state.json").exists():
            print(f"Eval dataset already exists: {out_dir}")
            dataset = None
        else:
            print(f"Downloading eval dataset {name}: {dataset_id}/{split}")
            dataset = load_dataset(dataset_id, split=split, cache_dir=HF_DATASETS_CACHE, **kwargs)
            dataset.save_to_disk(str(out_dir))

        if not jsonl_path.exists():
            if dataset is None:
                from datasets import load_from_disk

                dataset = load_from_disk(str(out_dir))
            save_jsonl(dataset, jsonl_path)

        info = {
            "name": name,
            "id": dataset_id,
            "split": split,
            "path": str(out_dir),
            "jsonl": str(jsonl_path),
        }
        if dataset is not None:
            info["num_rows"] = len(dataset)
        manifests.append(info)

    write_manifest(EVAL_DATA_ROOT / "manifest.json", {"datasets": manifests})
    return manifests


def main() -> None:
    print(f"HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '')}")
    print(f"HF_DATASETS_CACHE={HF_DATASETS_CACHE}")
    train = prepare_train_dataset()
    evals = prepare_eval_datasets()
    print(json.dumps({"train": train, "eval": evals}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
