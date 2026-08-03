"""Create the GPT-4 versus GPT-3.5 subset used by the judge experiment."""

import argparse
import json
from pathlib import Path


def transform(record):
    if {record.get("model_a"), record.get("model_b")} != {"gpt-4", "gpt-3.5-turbo"}:
        return None
    if record.get("turn") != 1:
        return None

    item = dict(record)
    item["input"] = item["conversation_a"][0]["content"]
    item["output_1"] = item["conversation_a"][1]["content"]
    item["output_2"] = item["conversation_b"][1]["content"]
    item["tie"] = None
    item["winner"] = item[item["winner"]]
    del item["conversation_a"]
    del item["conversation_b"]
    return item


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="Raw mt_bench_human_judgments.jsonl")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "mt_bench" / "gpt4_vs_gpt35.jsonl",
    )
    args = parser.parse_args()

    selected = []
    with args.input.open(encoding="utf-8") as source:
        for line in source:
            item = transform(json.loads(line))
            if item is not None:
                selected.append(item)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as target:
        for item in selected:
            target.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Wrote {len(selected)} records to {args.output}")


if __name__ == "__main__":
    main()
