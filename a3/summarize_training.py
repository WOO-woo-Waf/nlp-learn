import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Summarize training history saved by run_pretrain.py."
    )
    parser.add_argument(
        "--stats_file", type=str, required=True, help="Path to training_stats.json"
    )
    args = parser.parse_args()

    history = json.loads(Path(args.stats_file).read_text(encoding="utf-8"))
    if not history:
        raise ValueError("Training history is empty.")

    final_entry = next((entry for entry in reversed(history) if entry.get("final_eval")), history[-1])
    val_loss = final_entry["val_loss"]
    train_loss = final_entry["train_loss"]
    perplexity = math.exp(val_loss)

    print(f"entries={len(history)}")
    print(f"final_global_step={final_entry['global_step']}")
    print(f"final_tokens_seen={final_entry['tokens_seen']}")
    print(f"final_train_loss={train_loss:.6f}")
    print(f"final_val_loss={val_loss:.6f}")
    print(f"final_val_perplexity={perplexity:.6f}")


if __name__ == "__main__":
    main()
