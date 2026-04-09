from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader

from hcpv.data import AGIQA3KDataset, build_image_transform, collate_samples
from hcpv.data.cache import NegativeCache, ParserCache
from hcpv.engine import Evaluator
from hcpv.models import HCPVCLIP
from hcpv.utils import load_config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.split is not None:
        config["dataset"]["split_id"] = args.split

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HCPVCLIP(config).to(device)
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state["model"], strict=False)

    parser_cache = ParserCache(config["dataset"]["parser_cache_path"], strict=True)
    negative_cache = NegativeCache(config["dataset"]["negative_cache_path"], strict=True)
    transform = build_image_transform(config["dataset"]["image_size"])
    csv_file = str(Path(config["dataset"]["csv_root"]) / str(config["dataset"]["split_id"]) / config["dataset"]["val_split_file"])
    dataset = AGIQA3KDataset(
        csv_file=csv_file,
        image_root=config["dataset"]["image_root"],
        parser_cache=parser_cache,
        negative_cache=negative_cache,
        tokenizer=model.backbone.tokenizer,
        image_transform=transform,
        max_elements=config["dataset"]["max_elements"],
        num_negatives=config["dataset"]["num_negatives"],
    )
    loader = DataLoader(
        dataset,
        batch_size=config["dataset"]["batch_size"],
        shuffle=False,
        num_workers=config["dataset"]["num_workers"],
        collate_fn=collate_samples,
    )
    evaluator = Evaluator(device)
    print(evaluator.evaluate(model, loader))


if __name__ == "__main__":
    main()
