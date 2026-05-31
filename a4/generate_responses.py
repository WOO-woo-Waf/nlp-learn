import argparse
import json

import tiktoken
import torch

from run_sft import GPTModel, format_input, generate


def main(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = tiktoken.get_encoding("gpt2")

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
    model.load_state_dict(torch.load(args.model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    with open(args.data, "r", encoding="utf-8") as file:
        data = json.load(file)

    train_portion = int(len(data) * 0.85)
    test_portion = int(len(data) * 0.1)
    test_data = data[train_portion:train_portion + test_portion]

    responses = []
    for entry in test_data:
        prompt = format_input(entry) + "\n\n### Response:\n"
        input_ids = torch.tensor(tokenizer.encode(prompt), device=device).unsqueeze(0)
        output_ids = generate(model, input_ids, max_new_tokens=args.max_new_tokens)
        model_response = tokenizer.decode(output_ids.squeeze(0).tolist())
        model_response = model_response.split("<|endoftext|>")[0].strip()
        response_entry = dict(entry)
        response_entry["model_response"] = model_response
        responses.append(response_entry)

    with open(args.output, "w", encoding="utf-8") as file:
        json.dump(responses, file, indent=4, ensure_ascii=False)
    print(f"Saved {len(responses)} responses to {args.output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="instruction-data.json")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=96)
    main(parser.parse_args())
