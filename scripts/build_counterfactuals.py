from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hcpv.constants import COLORS, COUNTS, MATERIALS, RELATIONS, SCENES, STYLES
from hcpv.utils import read_jsonl, write_jsonl


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parser-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-negatives", type=int, default=4)
    return parser.parse_args()


def render_positive_text(element):
    elem_type = element["type"]
    value = element["value"]
    anchor = element.get("anchor", "object")
    if elem_type == "object":
        return f"There is a {value} in the image."
    if elem_type == "count":
        return f"There are {value} {anchor} in the image."
    if elem_type == "color":
        return f"The {anchor} is {value}."
    if elem_type == "material":
        return f"The {anchor} is made of {value}."
    if elem_type == "relation":
        return f"The subject is {value} the object."
    if elem_type == "scene":
        return f"The scene is {value}."
    if elem_type == "style":
        return f"The image is in {value} style."
    return f"The image contains {value}."


def candidates_for(elem_type):
    return {
        "count": COUNTS,
        "color": COLORS,
        "material": MATERIALS,
        "relation": RELATIONS,
        "scene": SCENES,
        "style": STYLES,
    }.get(elem_type, ["dog", "cat", "horse", "car", "tree"])


def main():
    args = parse_args()
    rows = []
    for row in read_jsonl(args.parser_cache):
        items = []
        for element in row.get("elements", []):
            positives = render_positive_text(element)
            negatives = [candidate for candidate in candidates_for(element["type"]) if candidate != element["value"]]
            negatives = negatives[: args.num_negatives]
            negative_texts = []
            for candidate in negatives:
                alt = dict(element)
                alt["value"] = candidate
                negative_texts.append(render_positive_text(alt))
            while len(negative_texts) < args.num_negatives:
                negative_texts.append("")
            items.append({"type": element["type"], "positive_text": positives, "negative_texts": negative_texts})
        rows.append({"key": row["key"], "items": items})
    write_jsonl(args.output, rows)


if __name__ == "__main__":
    main()
