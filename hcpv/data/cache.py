from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from hcpv.constants import SYNONYM_MAP, TYPE_TO_ID
from hcpv.utils import read_jsonl


@dataclass
class ElementEntry:
    type: str
    value: str
    anchor: str = "global"
    subject: str = ""
    object: str = ""
    conf: float = 1.0


def normalize_value(text: str) -> str:
    normalized = (text or "").strip().lower()
    return SYNONYM_MAP.get(normalized, normalized)


def normalize_element(raw: Dict[str, Any]) -> ElementEntry:
    elem_type = normalize_value(raw.get("type", "object"))
    if elem_type not in TYPE_TO_ID:
        elem_type = "object"
    return ElementEntry(
        type=elem_type,
        value=normalize_value(raw.get("value", "")),
        anchor=normalize_value(raw.get("anchor", raw.get("subject", "global"))),
        subject=normalize_value(raw.get("subject", "")),
        object=normalize_value(raw.get("object", "")),
        conf=float(raw.get("conf", 1.0)),
    )


class ParserCache:
    def __init__(self, path: str, strict: bool = True) -> None:
        self.path = path
        self.strict = strict
        self.records: Dict[str, Dict[str, Any]] = {}
        for row in read_jsonl(path):
            key = row["key"]
            row["elements"] = [normalize_element(elem) for elem in row.get("elements", [])]
            self.records[key] = row

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        row = self.records.get(key)
        if row is None and self.strict:
            raise KeyError(f"Missing parser cache for key={key} in {self.path}")
        return row


class NegativeCache:
    def __init__(self, path: str, strict: bool = True) -> None:
        self.path = path
        self.strict = strict
        self.records: Dict[str, Dict[str, Any]] = {row["key"]: row for row in read_jsonl(path)}

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        row = self.records.get(key)
        if row is None and self.strict:
            raise KeyError(f"Missing counterfactual cache for key={key} in {self.path}")
        return row
