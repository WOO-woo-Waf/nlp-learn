import argparse
import json
import re


def clean_response(text):
    text = text.strip()
    text = re.split(r"\n\s*\n|###\s*(Instruction|Input|Response):", text, maxsplit=1)[0].strip()
    return text


def main(args):
    with open(args.input, "r", encoding="utf-8") as file:
        data = json.load(file)

    for entry in data:
        entry["model_response"] = clean_response(entry["model_response"])

    with open(args.output, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)
    print(f"Saved {len(data)} cleaned responses to {args.output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    main(parser.parse_args())
