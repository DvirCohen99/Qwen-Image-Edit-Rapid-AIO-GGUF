"""Base64 <-> PIL helpers shared by the API client and server."""

import base64
import io

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_INPUT_SIDE = 2048
MAX_IMAGE_PIXELS = 25_000_000
MAX_ENCODED_BYTES = 24 * 1024 * 1024


def pil_to_b64(img: Image.Image, format: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=format)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def b64_to_pil(data: str) -> Image.Image:
    if not isinstance(data, str) or len(data) > MAX_ENCODED_BYTES:
        raise ValueError("Invalid or oversized image payload")
    try:
        if data.startswith("data:"):
            header, data = data.split(",", 1)
            if not header.startswith("data:image/") or not header.endswith(";base64"):
                raise ValueError("Invalid image data URL")
        raw = base64.b64decode(data, validate=True)
        with Image.open(io.BytesIO(raw)) as img:
            if img.width * img.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image exceeds pixel limit")
            if img.format not in ("PNG", "JPEG", "WEBP"):
                raise ValueError("Only PNG, JPEG and WebP are supported")
            return limit_size(ImageOps.exif_transpose(img).convert("RGB"))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid, unsupported or oversized image") from exc


def limit_size(img: Image.Image, max_side: int = MAX_INPUT_SIDE) -> Image.Image:
    """Downscale an image so its longest side is at most max_side."""
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img
    scale = max_side / longest
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
