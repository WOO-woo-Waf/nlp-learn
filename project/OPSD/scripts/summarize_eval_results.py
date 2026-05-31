import json
import re
from pathlib import Path


ROOT = Path("/home/data/nas_hdd/jinglong/waf/nlp_project_opsd")


def main():
    lm = {}
    for path in sorted(ROOT.glob("eval_suite/results/**/results_*.json")):
        match = re.search(r"onegpu_(?:main|extra)_\d+_\d+_(base|opsd|grpo)_", str(path))
        if not match:
            continue
        label = match.group(1)
        results = json.load(open(path, encoding="utf-8")).get("results", {})
        lm.setdefault(label, {})
        choices = {
            "mmlu": ["acc,none"],
            "mmlu_pro": ["exact_match,custom-extract"],
            "gsm8k": ["exact_match,flexible-extract", "exact_match,strict-match"],
            "arc_challenge": ["acc_norm,none", "acc,none"],
            "hellaswag": ["acc_norm,none", "acc,none"],
            "truthfulqa_mc2": ["acc,none"],
        }
        for task, keys in choices.items():
            task_result = results.get(task, {})
            for key in keys:
                if key in task_result:
                    lm[label][task] = task_result[key] * 100
                    break

    print("LM_EVAL_SUMMARY")
    tasks = ["mmlu", "mmlu_pro", "gsm8k", "arc_challenge", "hellaswag", "truthfulqa_mc2"]
    print("model," + ",".join(tasks))
    for label in ["base", "opsd", "grpo"]:
        values = ["" if task not in lm.get(label, {}) else f"{lm[label][task]:.2f}" for task in tasks]
        print(label + "," + ",".join(values))

    math = {}
    for path in sorted(ROOT.glob("outputs/eval_math/**/*.json")):
        if "smoke" in str(path):
            continue
        match = re.search(r"_(base|opsd|grpo)_math/", str(path))
        if not match:
            continue
        label = match.group(1)
        data = json.load(open(path, encoding="utf-8"))
        math.setdefault(label, {})[data["dataset"]] = {
            "pass@4": data["pass_at_n_pct"],
            "avg@4": data["average_at_n_pct"],
            "maj@4": data["majority_vote_at_n_pct"],
            "format": data["format_rate"],
        }

    print("\nMATH_SUMMARY")
    print("model,dataset,pass@4,avg@4,maj@4,format_rate")
    for label in ["base", "opsd", "grpo"]:
        for dataset in ["math500", "aime24", "aime25", "hmmt25"]:
            value = math.get(label, {}).get(dataset)
            if value is None:
                print(f"{label},{dataset},MISSING")
            else:
                print(
                    f"{label},{dataset},{value['pass@4']:.2f},"
                    f"{value['avg@4']:.2f},{value['maj@4']:.2f},{value['format']:.2f}"
                )


if __name__ == "__main__":
    main()
