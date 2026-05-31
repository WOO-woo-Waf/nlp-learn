import argparse

import tiktoken
from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description="Compare Chinese tokenizers.")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="wikizh_tokenizer.json",
        help="Path to the trained tokenizer JSON file.",
    )
    parser.add_argument(
        "--text",
        type=str,
        default="太阳照常升起。",
        help="Text sample to tokenize.",
    )
    args = parser.parse_args()

    tokenizer_from_scratch = Tokenizer.from_file(args.tokenizer)
    tokenizer_gpt2_original = tiktoken.get_encoding("gpt2")

    tokenids_from_scratch = tokenizer_from_scratch.encode(args.text).ids
    tokenids_gpt2_original = tokenizer_gpt2_original.encode(args.text)

    str_list1 = [tokenizer_from_scratch.decode([tid]) for tid in tokenids_from_scratch]
    str_list2 = [tokenizer_gpt2_original.decode([tid]) for tid in tokenids_gpt2_original]

    print("Input text:", args.text)
    print("Trained wikizh_tokenizer:", tokenids_from_scratch, str_list1)
    print("Original GPT-2 tokenizer:", tokenids_gpt2_original, str_list2)


if __name__ == "__main__":
    main()
