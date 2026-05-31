import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(
        description="Plot loss curves from training_stats.json."
    )
    parser.add_argument("--stats_file", type=str, required=True)
    parser.add_argument("--output", type=str, default="loss_curve.png")
    args = parser.parse_args()

    history = json.loads(Path(args.stats_file).read_text(encoding="utf-8"))
    points = [entry for entry in history if not entry.get("final_eval")]
    if not points:
        raise ValueError("No evaluation points found in training history.")

    steps = [entry["global_step"] for entry in points]
    train_losses = [entry["train_loss"] for entry in points]
    val_losses = [entry["val_loss"] for entry in points]

    plt.figure(figsize=(8, 5))
    plt.plot(steps, train_losses, label="Train loss", linewidth=2)
    plt.plot(steps, val_losses, label="Validation loss", linewidth=2, linestyle="--")
    plt.xlabel("Global step")
    plt.ylabel("Loss")
    plt.title("GPT-2 Pretraining Loss Curve")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
