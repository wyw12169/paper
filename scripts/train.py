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
from hcpv.engine import StageTrainer
from hcpv.models import HCPVCLIP
from hcpv.utils import build_logger, load_config, save_config_snapshot, seed_everything


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", type=int, default=None)
    parser.add_argument("--split", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", default=None)
    return parser.parse_args()


def build_dataset(config, tokenizer, split_name: str):
    dataset_cfg = config["dataset"]
    split_id = config["dataset"]["split_id"]
    csv_file = Path(dataset_cfg["csv_root"]) / str(split_id) / dataset_cfg[f"{split_name}_split_file"]
    parser_cache = ParserCache(dataset_cfg["parser_cache_path"], strict=config["runtime"].get("strict_cache", True))
    negative_cache = NegativeCache(dataset_cfg["negative_cache_path"], strict=config["runtime"].get("strict_cache", True))
    transform = build_image_transform(dataset_cfg["image_size"])

    if dataset_cfg["dataset_name"] != "AGIQA-3K":
        raise NotImplementedError("Only AGIQA-3K is implemented in the first milestone.")

    return AGIQA3KDataset(
        csv_file=str(csv_file),
        image_root=dataset_cfg["image_root"],
        parser_cache=parser_cache,
        negative_cache=negative_cache,
        tokenizer=tokenizer,
        image_transform=transform,
        max_elements=dataset_cfg["max_elements"],
        num_negatives=dataset_cfg["num_negatives"],
    )


def build_optimizer(model, config):
    stage = int(config["training"]["stage"])
    model.set_train_stage(stage)
    lr_new = config["optimizer"]["lr_new"]
    lr_backbone = config["optimizer"]["lr_backbone"]
    weight_decay = config["optimizer"]["weight_decay"]
    betas = tuple(config["optimizer"].get("betas", [0.9, 0.999]))

    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone."):
            backbone_params.append(param)
        else:
            head_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": head_params, "lr": lr_new},
            {"params": backbone_params, "lr": lr_backbone},
        ],
        weight_decay=weight_decay,
        betas=betas,
    )


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.stage is not None:
        config["training"]["stage"] = args.stage
    if args.split is not None:
        config["dataset"]["split_id"] = args.split
    if args.output_dir is not None:
        config["dataset"]["output_root"] = args.output_dir

    seed_everything(config["seed"])
    device = torch.device("cuda" if config.get("device", "cuda") == "cuda" and torch.cuda.is_available() else "cpu")

    model = HCPVCLIP(config).to(device)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(state["model"], strict=False)

    output_root = Path(config["dataset"]["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(config, str(output_root))
    logger = build_logger(str(output_root / "train.log"))

    train_dataset = build_dataset(config, model.backbone.tokenizer, "train")
    val_dataset = build_dataset(config, model.backbone.tokenizer, "val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["dataset"]["batch_size"],
        shuffle=True,
        num_workers=config["dataset"]["num_workers"],
        collate_fn=collate_samples,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["dataset"]["batch_size"],
        shuffle=False,
        num_workers=config["dataset"]["num_workers"],
        collate_fn=collate_samples,
    )

    optimizer = build_optimizer(model, config)
    trainer = StageTrainer(model, optimizer, config, device, logger)
    metrics = trainer.fit(train_loader, val_loader)
    logger.info("best_metrics=%s", metrics)


if __name__ == "__main__":
    main()
