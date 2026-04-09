from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hcpv.utils import read_jsonl


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parser-cache", required=True)
    parser.add_argument("--negative-cache", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    parser_rows = {row["key"]: row for row in read_jsonl(args.parser_cache)}
    negative_rows = {row["key"]: row for row in read_jsonl(args.negative_cache)}

    missing = sorted(set(parser_rows) - set(negative_rows))
    mismatch = []
    for key, row in parser_rows.items():
        neg = negative_rows.get(key)
        if neg is None:
            continue
        if len(row.get("elements", [])) != len(neg.get("items", [])):
            mismatch.append(key)

    print({"missing_negative_keys": missing[:20], "missing_count": len(missing), "length_mismatch_count": len(mismatch)})


if __name__ == "__main__":
    main()
