from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import torch
from torch.cuda.amp import GradScaler, autocast

from hcpv.engine.evaluator import Evaluator
from hcpv.losses import compute_losses
from hcpv.utils import ensure_dir


class StageTrainer:
    def __init__(self, model, optimizer, config: Dict, device: torch.device, logger) -> None:
        self.model = model
        self.optimizer = optimizer
        self.config = config
        self.device = device
        self.logger = logger
        self.scaler = GradScaler(enabled=config["training"].get("amp", True) and device.type == "cuda")
        self.evaluator = Evaluator(device)

    def fit(self, train_loader, val_loader) -> Dict[str, float]:
        stage = int(self.config["training"]["stage"])
        self.model.set_train_stage(stage)
        num_epochs = int(self.config["training"]["epochs"][str(stage)])
        best_metrics: Dict[str, float] = {"score": -1.0}

        output_root = Path(self.config["dataset"]["output_root"])
        ensure_dir(str(output_root))

        for epoch in range(num_epochs):
            train_stats = self.train_one_epoch(train_loader, epoch)
            val_metrics = self.evaluator.evaluate(self.model, val_loader)
            self.logger.info("epoch=%s train=%s val=%s", epoch, train_stats, val_metrics)

            with open(output_root / "metrics.jsonl", "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"epoch": epoch, "train": train_stats, "val": val_metrics}) + "\n")

            if val_metrics["score"] > best_metrics["score"]:
                best_metrics = val_metrics
                torch.save({"model": self.model.state_dict()}, output_root / "best.pt")
        return best_metrics

    def train_one_epoch(self, loader, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_steps = 0

        for step, batch in enumerate(loader):
            batch = self._to_device(batch)
            self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=self.scaler.is_enabled()):
                outputs = self.model(batch)
                losses = compute_losses(outputs, batch, self.config)

            self.scaler.scale(losses["total"]).backward()
            if self.config["training"].get("grad_clip_norm"):
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config["training"]["grad_clip_norm"])
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_steps += 1
            total_loss += float(losses["total"].detach().cpu())
            if step % self.config["training"].get("log_interval", 10) == 0:
                self.logger.info("epoch=%s step=%s loss=%.6f", epoch, step, total_loss / total_steps)

        return {"loss": total_loss / max(total_steps, 1)}

    def _to_device(self, batch: Dict):
        moved = {}
        for key, value in batch.items():
            moved[key] = value.to(self.device) if isinstance(value, torch.Tensor) else value
        return moved
