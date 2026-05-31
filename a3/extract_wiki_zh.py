import argparse
import glob
import json
from pathlib import Path


def iter_source_files(input_dir):
    pattern = str(Path(input_dir) / "**" / "*")
    for file_path in sorted(glob.glob(pattern, recursive=True)):
        if Path(file_path).is_file():
            yield Path(file_path)


def main():
    parser = argparse.ArgumentParser(
        description="Extract title and text fields from CLUECorpus2020 Chinese Wikipedia JSON lines."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="wiki_zh",
        help="Root directory containing raw JSON files.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="wikizh.txt",
        help="Output text file.",
    )
    args = parser.parse_args()

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc_count = 0
    with output_path.open("w", encoding="utf-8") as output_file:
        for source_path in iter_source_files(args.input_dir):
            with source_path.open("r", encoding="utf-8") as source_file:
                for line in source_file:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    title = str(record.get("title", "")).strip()
                    text = str(record.get("text", "")).strip()
                    if not title and not text:
                        continue

                    if title and text:
                        output_file.write(f"{title}\n{text}\n<|endoftext|>\n")
                    elif title:
                        output_file.write(f"{title}\n<|endoftext|>\n")
                    else:
                        output_file.write(f"{text}\n<|endoftext|>\n")
                    doc_count += 1

    print(f"Wrote {doc_count:,} documents to {output_path}")


if __name__ == "__main__":
    main()