import argparse
import json
import re
from collections import Counter

import tiktoken
import torch

from run_sft import GPTModel, format_input, generate


def normalize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def token_f1(prediction, reference):
    pred_tokens = normalize(prediction)
    ref_tokens = normalize(reference)
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def load_model(path, device):
    config = {
        "vocab_size": 50257,
        "context_length": 1024,
        "drop_rate": 0.0,
        "qkv_bias": True,
        "emb_dim": 1024,
        "n_layers": 24,
        "n_heads": 16,
    }
    model = GPTModel(config)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model


def main(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = tiktoken.get_encoding("gpt2")
    with open(args.data, "r", encoding="utf-8") as file:
        data = json.load(file)

    train_portion = int(len(data) * 0.85)
    test_portion = int(len(data) * 0.1)
    val_data = data[train_portion + test_portion:]

    results = []
    for checkpoint in args.checkpoints:
        model = load_model(checkpoint, device)
        scores = []
        for entry in val_data:
            prompt = format_input(entry) + "\n\n### Response:\n"
            input_ids = torch.tensor(tokenizer.encode(prompt), device=device).unsqueeze(0)
            output_ids = generate(model, input_ids, max_new_tokens=args.max_new_tokens)
            text = tokenizer.decode(output_ids.squeeze(0).tolist())
            text = text.split("<|endoftext|>")[0].split("\n\n###")[0].strip()
            scores.append(token_f1(text, entry["output"]))
        avg_score = sum(scores) / len(scores)
        results.append((avg_score, checkpoint))
        print(f"{checkpoint}\t{avg_score:.4f}", flush=True)

    best_score, best_checkpoint = max(results)
    print(f"BEST\t{best_checkpoint}\t{best_score:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="instruction-data.json")
    parser.add_argument("--max_new_tokens", type=int, default=96)
    parser.add_argument("checkpoints", nargs="+")
    main(parser.parse_args())
