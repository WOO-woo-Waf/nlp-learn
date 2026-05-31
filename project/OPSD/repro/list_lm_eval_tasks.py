#!/usr/bin/env python3
from lm_eval.tasks import TaskManager


patterns = ("mmlu", "mmlu_pro", "gsm8k", "arc_challenge", "hellaswag", "truthfulqa")
manager = TaskManager()
tasks = sorted(manager.all_tasks)
for pattern in patterns:
    matches = [task for task in tasks if task == pattern or task.startswith(pattern)]
    print(f"{pattern}:")
    for task in matches[:40]:
        print(f"  {task}")
