"""Base64 <-> PIL helpers shared by the API client and server."""

import base64
import io
import math

from PIL import Image, ImageOps, ImageCms

MAX_INPUT_SIDE = 2048
MAX_IMAGE_PIXELS = 25_000_000
MAX_ENCODED_BYTES = 24 * 1024 * 1024


def pil_to_b64(img: Image.Image, format: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=format)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def normalize_input(img: Image.Image) -> Image.Image:
    """Honor camera orientation and convert tagged colors to sRGB."""
    if img.width * img.height > MAX_IMAGE_PIXELS:
        raise ValueError("Image exceeds pixel limit")
    img = ImageOps.exif_transpose(img)
    profile = img.info.get("icc_profile")
    if profile:
        try:
            img = ImageCms.profileToProfile(img, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                            ImageCms.createProfile("sRGB"), outputMode="RGB")
        except (OSError, ValueError, ImageCms.PyCMSError):
            img = img.convert("RGB")
    else:
        img = img.convert("RGB")
    img.info.clear()  # Do not forward camera metadata with the normalized raster.
    return limit_size(img)


def b64_to_pil(data: str, *, output: bool = False) -> Image.Image:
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
            # Generated images must not be resampled or color-converted a second time.
            return img.copy() if output else normalize_input(img)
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

def output_size(size, *, grid=16):
    """Approx. one megapixel on the engine's latent grid, based on the primary."""
    w, h = size
    if max(w, h) / min(w, h) > 8:
        raise ValueError("Aspect ratios greater than 8:1 are unsupported")
    scale = 1024 / math.sqrt(w * h)
    return tuple(max(grid, int(math.floor(n * scale / grid + 0.5)) * grid) for n in (w, h))
