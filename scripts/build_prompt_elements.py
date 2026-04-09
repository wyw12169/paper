from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hcpv.constants import COLORS, COUNTS, MATERIALS, RELATIONS, SCENES, STYLES
from hcpv.utils import write_jsonl


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-root", required=True)
    parser.add_argument("--split-id", type=int, default=1)
    parser.add_argument("--split-files", nargs="+", default=["train.csv", "val.csv"])
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def extract_elements(prompt: str):
    text = prompt.lower().strip().strip('"')
    elements = []

    for count in COUNTS:
        if re.search(rf"\\b{re.escape(count)}\\b", text):
            elements.append({"type": "count", "value": count, "anchor": "global", "conf": 0.9})
            break

    for color in COLORS:
        if re.search(rf"\\b{re.escape(color)}\\b", text):
            elements.append({"type": "color", "value": color, "anchor": "global", "conf": 0.9})

    for material in MATERIALS:
        if re.search(rf"\\b{re.escape(material)}\\b", text):
            elements.append({"type": "material", "value": material, "anchor": "global", "conf": 0.85})

    for relation in RELATIONS:
        if relation in text:
            elements.append({"type": "relation", "value": relation, "anchor": "global", "conf": 0.85})

    for scene in SCENES:
        if re.search(rf"\\b{re.escape(scene)}\\b", text):
            elements.append({"type": "scene", "value": scene, "anchor": "global", "conf": 0.8})

    for style in STYLES:
        if style in text:
            elements.append({"type": "style", "value": style, "anchor": "global", "conf": 0.8})

    tokens = re.findall(r"[a-zA-Z][a-zA-Z\\-]+", text)
    stopwords = set(COLORS + COUNTS + MATERIALS + SCENES + ["a", "an", "the", "of", "in", "on", "with", "style"])
    object_tokens = [token for token in tokens if token not in stopwords]
    if object_tokens:
        elements.insert(0, {"type": "object", "value": object_tokens[0], "anchor": object_tokens[0], "conf": 0.95})

    return elements[:8]


def main():
    args = parse_args()
    rows = []
    seen = set()
    for split_file in args.split_files:
        csv_path = Path(args.csv_root) / str(args.split_id) / split_file
        with open(csv_path, "r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if row["name"] in seen:
                    continue
                seen.add(row["name"])
                rows.append({"key": row["name"], "prompt": row["prompt"], "elements": extract_elements(row["prompt"])})
    write_jsonl(args.output, rows)


if __name__ == "__main__":
    main()
