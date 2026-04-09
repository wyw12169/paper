from typing import Dict, List

ELEMENT_TYPES: List[str] = [
    "object",
    "count",
    "color",
    "material",
    "relation",
    "scene",
    "style",
]

TYPE_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(ELEMENT_TYPES)}
ID_TO_TYPE: Dict[int, str] = {idx: name for name, idx in TYPE_TO_ID.items()}

TYPE_IMPORTANCE: Dict[str, float] = {
    "object": 1.0,
    "count": 0.95,
    "relation": 0.95,
    "color": 0.85,
    "material": 0.80,
    "scene": 0.75,
    "style": 0.75,
}

COLORS = ["red", "green", "blue", "yellow", "orange", "purple", "black", "white", "brown", "gray", "pink"]
MATERIALS = ["wooden", "metallic", "glass", "plastic", "stone", "ceramic"]
RELATIONS = ["on", "under", "left of", "right of", "in front of", "behind", "next to"]
SCENES = ["forest", "city", "beach", "kitchen", "street", "space", "room"]
STYLES = ["oil painting", "watercolor", "anime", "realistic", "sketch", "3d render"]
COUNTS = ["one", "two", "three", "four", "five"]

SYNONYM_MAP = {
    "crimson": "red",
    "scarlet": "red",
    "azure": "blue",
    "grey": "gray",
    "wood": "wooden",
    "metal": "metallic",
}
