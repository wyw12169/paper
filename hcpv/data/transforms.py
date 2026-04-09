from __future__ import annotations

from PIL import Image
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor

try:
    from torchvision.transforms import InterpolationMode

    BICUBIC = InterpolationMode.BICUBIC
except ImportError:  # pragma: no cover
    BICUBIC = Image.BICUBIC


def convert_to_rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB")


def build_image_transform(image_size: int) -> Compose:
    return Compose(
        [
            convert_to_rgb,
            Resize(image_size, interpolation=BICUBIC),
            CenterCrop(image_size),
            ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ]
    )
