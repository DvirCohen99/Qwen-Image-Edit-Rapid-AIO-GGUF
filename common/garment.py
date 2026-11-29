"""Validate a compact garment mask and composite a single local model pass."""
import base64
import binascii
import io

from PIL import Image, ImageChops, ImageFilter

MASK_SIDE = 256
MAX_MASK_BYTES = 32 * 1024
GARMENT_GUIDANCE = (
    "\nFor this clothing edit, preserve the person's pose and silhouette where the garment "
    "allows it. Match the original lighting, perspective, and fabric shadows. "
    "Keep the requested garment details, natural seams and material texture."
)


def garment_mask(encoded):
    if not isinstance(encoded, str) or not encoded or len(encoded) > MAX_MASK_BYTES:
        raise ValueError("Invalid garment mask")
    try:
        data = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(data), formats=("PNG",)) as image:
            if image.size != (MASK_SIDE, MASK_SIDE) or image.n_frames != 1:
                raise ValueError("Invalid garment mask dimensions")
            mask = image.convert("L").point([0] * 128 + [255] * 128)
    except (binascii.Error, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid garment mask") from exc

    coverage = mask.histogram()[255]
    if not 24 <= coverage <= MASK_SIDE * MASK_SIDE * .9:
        raise ValueError("Select a visible garment area")
    return mask


def prepare_garment(image, mask):
    """Use source pixels and include context for folds, shadows and occlusion."""
    native = mask.resize(image.size, Image.Resampling.NEAREST)
    left, top, right, bottom = native.getbbox()
    width, height = image.size
    span = max(right - left, bottom - top)
    pad = max(16, round(span * .24))
    crop_width = min(width, max(min(256, width), right - left + 2 * pad))
    crop_height = min(height, max(min(256, height), bottom - top + 2 * pad))
    x = max(0, min(width - crop_width, (left + right - crop_width) // 2))
    y = max(0, min(height - crop_height, (top + bottom - crop_height) // 2))
    box = (x, y, x + crop_width, y + crop_height)
    return box, image.crop(box), native.crop(box)


def composite_garment(original, rendered, box, mask):
    """Blend inward while keeping every pixel outside the mask identical."""
    radius = max(1, min(6, round(min(mask.size) / 125)))
    feather = mask.filter(ImageFilter.GaussianBlur(radius)).point(
        [max(0, (alpha - 128) * 255 // 127) for alpha in range(256)]
    )
    alpha = ImageChops.multiply(feather, mask)
    patch = rendered.resize(mask.size, Image.Resampling.LANCZOS).convert("RGB")
    result = original.copy()
    result.paste(patch, box, alpha)
    return result
