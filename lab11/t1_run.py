import argparse
import gc
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROBLEMS = [
    (
        "juggler",
        "Q: A juggler can juggle 16 balls. Half of the balls are golf balls, "
        "and half of the golf balls are blue. How many blue golf balls are there?\nA:",
    ),
    (
        "chicken_rabbit",
        "Q: 鸡和兔在一个笼子里，共有35个头，94只脚，那么鸡有多少只，兔有多少只？\nA:",
    ),
    ("addition", "Q: 242342 + 423443 = ?\nA:"),
    (
        "trade_profit",
        "Q: 一个人花8块钱买了一只鸡，9块钱卖掉了，然后他觉得不划算，"
        "花10块钱又买回来了，11块卖给另外一个人。问他赚了多少？\nA:",
    ),
]


FEW_SHOT_PREFIX = """Q: If there are 10 apples and half are red, how many red apples are there?
A: 5

Q: A store buys an item for 3 dollars and sells it for 5 dollars. What is the profit?
A: 2 dollars

"""


MODEL_PATHS = {
    "qwen3": "Qwen3-1.7B",
    "qwen25": "Qwen2.5-7B-Instruct",
}


def build_prompt(question: str, mode: str, model_key: str) -> str:
    if mode == "zero":
        prompt = question
    elif mode == "few":
        prompt = FEW_SHOT_PREFIX + question
    elif mode == "cot":
        prompt = (
            "Solve the problem step by step, then give the final answer clearly.\n\n"
            + question
        )
    else:
        raise ValueError(f"unknown mode: {mode}")

    if model_key == "qwen3":
        prompt += "\n/nothink"

    return prompt


def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_ids = output_ids[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def run_model(model_key: str, mode: str, max_new_tokens: int) -> None:
    model_path = Path(MODEL_PATHS[model_key])
    if not model_path.exists():
        raise FileNotFoundError(f"model directory not found: {model_path.resolve()}")

    print(f"\n===== Loading {model_key}: {model_path} =====", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    ).eval()

    print(f"Model device: {model.device}", flush=True)
    print(f"Prompt mode: {mode}", flush=True)

    for index, (name, question) in enumerate(PROBLEMS, start=1):
        prompt = build_prompt(question, mode, model_key)
        answer = generate(model, tokenizer, prompt, max_new_tokens=max_new_tokens)
        print(f"\n--- Problem {index}: {name} ---")
        print(answer)

    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["qwen3", "qwen25", "both"], default="qwen3")
    parser.add_argument("--mode", choices=["zero", "few", "cot"], default="cot")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    models = ["qwen3", "qwen25"] if args.model == "both" else [args.model]
    for model_key in models:
        run_model(model_key, args.mode, args.max_new_tokens)


if __name__ == "__main__":
    main()
