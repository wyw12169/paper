from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Callable, Dict, List

import torch
from PIL import Image
from torch.utils.data import Dataset

from hcpv.constants import TYPE_TO_ID
from hcpv.data.base import tokenize_texts
from hcpv.data.cache import NegativeCache, ParserCache


class AGIQA3KDataset(Dataset):
    def __init__(
        self,
        csv_file: str,
        image_root: str,
        parser_cache: ParserCache,
        negative_cache: NegativeCache,
        tokenizer: Callable[[List[str]], torch.Tensor],
        image_transform: Callable[[Image.Image], torch.Tensor],
        max_elements: int,
        num_negatives: int,
    ) -> None:
        with open(csv_file, "r", encoding="utf-8") as handle:
            self.records = list(csv.DictReader(handle))
        self.image_root = Path(image_root)
        self.parser_cache = parser_cache
        self.negative_cache = negative_cache
        self.tokenizer = tokenizer
        self.image_transform = image_transform
        self.max_elements = max_elements
        self.num_negatives = num_negatives

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.records[index]
        image_name = row["name"]
        prompt = row["prompt"]
        key = image_name

        image_path = self.image_root / image_name
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.image_transform(image)

        parser_row = self.parser_cache.get(key)
        negative_row = self.negative_cache.get(key)
        if parser_row is None or negative_row is None:
            raise KeyError(f"Missing cache rows for {key}")

        elements = parser_row.get("elements", [])[: self.max_elements]
        negative_items = negative_row.get("items", [])[: self.max_elements]
        if len(negative_items) < len(elements):
            raise ValueError(f"Counterfactual cache length mismatch for {key}")

        pos_texts: List[str] = []
        neg_texts: List[str] = []
        elem_conf = []
        type_ids = []
        elem_mask = []

        for idx in range(self.max_elements):
            if idx < len(elements):
                element = elements[idx]
                negative_item = negative_items[idx]
                pos_texts.append(negative_item["positive_text"])
                negatives = list(negative_item.get("negative_texts", []))[: self.num_negatives]
                if len(negatives) < self.num_negatives:
                    negatives.extend([""] * (self.num_negatives - len(negatives)))
                neg_texts.extend(negatives)
                elem_conf.append(float(element.conf))
                type_ids.append(TYPE_TO_ID[element.type])
                elem_mask.append(1.0)
            else:
                pos_texts.append("")
                neg_texts.extend([""] * self.num_negatives)
                elem_conf.append(0.0)
                type_ids.append(0)
                elem_mask.append(0.0)

        prompt_tokens = tokenize_texts(self.tokenizer, [prompt]).squeeze(0)
        pos_tokens = tokenize_texts(self.tokenizer, pos_texts)
        neg_tokens = tokenize_texts(self.tokenizer, neg_texts).view(self.max_elements, self.num_negatives, -1)

        return {
            "image": image_tensor,
            "prompt": prompt,
            "prompt_tokens": prompt_tokens,
            "elem_pos_tokens": pos_tokens,
            "elem_neg_tokens": neg_tokens,
            "elem_mask": torch.tensor(elem_mask, dtype=torch.float32),
            "elem_conf": torch.tensor(elem_conf, dtype=torch.float32),
            "type_ids": torch.tensor(type_ids, dtype=torch.long),
            "mos_quality": torch.tensor(float(row["mos_quality"]), dtype=torch.float32),
            "mos_align": torch.tensor(float(row["mos_align"]), dtype=torch.float32),
            "mos_auth": torch.tensor(float("nan"), dtype=torch.float32),
            "mos_all": torch.tensor(float("nan"), dtype=torch.float32),
            "image_name": image_name,
        }
