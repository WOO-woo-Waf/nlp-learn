import argparse
from pathlib import Path

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(
        description="Count tokens in a text file with a HuggingFace tokenizers tokenizer."
    )
    parser.add_argument("--input", type=str, required=True, help="Input text file.")
    parser.add_argument(
        "--tokenizer", type=str, required=True, help="Path to tokenizer JSON file."
    )
    parser.add_argument(
        "--log_every",
        type=int,
        default=200_000,
        help="Print progress every N lines.",
    )
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(args.tokenizer)
    total_tokens = 0
    total_lines = 0

    with Path(args.input).open("r", encoding="utf-8") as f:
        for total_lines, line in enumerate(f, 1):
            total_tokens += len(tokenizer.encode(line).ids)
            if args.log_every > 0 and total_lines % args.log_every == 0:
                print(f"processed_lines={total_lines}")

    print(f"total_lines={total_lines}")
    print(f"total_tokens={total_tokens}")


if __name__ == "__main__":
    main()
