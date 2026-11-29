"""Validate a compact garment mask and composite a single local model pass."""
import base64
import binascii
import io

from PIL import Image, ImageChops, ImageFilter, ImageStat

MASK_SIDE = 256
MAX_MASK_BYTES = 32 * 1024
GARMENT_GUIDANCE = (
    "\nFor this clothing edit, preserve the person's pose and silhouette where the garment "
    "allows it. Match the original lighting, perspective, and fabric shadows. "
    "Keep the requested garment details, natural seams and material texture."
)


def garment_mask(encoded, *, kind="garment"):
    if not isinstance(encoded, str) or not encoded or len(encoded) > MAX_MASK_BYTES:
        raise ValueError(f"Invalid {kind} mask")
    try:
        data = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(data), formats=("PNG",)) as image:
            if image.size != (MASK_SIDE, MASK_SIDE) or image.n_frames != 1:
                raise ValueError(f"Invalid {kind} mask dimensions")
            mask = image.convert("L").point([0] * 128 + [255] * 128)
    except (binascii.Error, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Invalid {kind} mask") from exc

    coverage = mask.histogram()[255]
    coverage_limit = 1 if kind == "skin" else .9
    if not 24 <= coverage <= MASK_SIDE * MASK_SIDE * coverage_limit:
        raise ValueError(f"Select a visible {kind} area")
    return mask


def prepare_garment(image, mask, *, portrait=False):
    """Use source pixels and retain context around the selected area."""
    native = mask.resize(image.size, Image.Resampling.NEAREST)
    bounds = native.getbbox()
    if not bounds:
        raise ValueError("The selected region is too small")
    left, top, right, bottom = bounds
    width, height = image.size
    span = max(right - left, bottom - top)
    pad = max(16, round(span * (.35 if portrait else .24)))
    minimum = 128 if portrait else 256
    crop_width = min(width, max(min(minimum, width), right - left + 2 * pad))
    crop_height = min(height, max(min(minimum, height), bottom - top + 2 * pad))
    x = max(0, min(width - crop_width, (left + right - crop_width) // 2))
    y = max(0, min(height - crop_height, (top + bottom - crop_height) // 2))
    box = (x, y, x + crop_width, y + crop_height)
    return box, image.crop(box), native.crop(box)


def composite_garment(original, rendered, box, mask, *, target="garment", preserve_texture=False):
    """Blend inward while keeping every pixel outside the mask identical."""
    # An outlined area crosses surfaces, so it needs a wider interior transition.
    # A classified garment edge follows a seam and needs a much narrower one.
    if target == "portrait":
        radius = max(1.5, min(5, min(mask.size) / 75))
    elif target == "manual":
        radius = max(2, min(18, min(mask.size) / 24))
    else:
        radius = max(.65, min(2.5, min(mask.size) / 450))
    feather = mask.filter(ImageFilter.GaussianBlur(radius)).point(
        [max(0, (alpha - 128) * 255 // 127) for alpha in range(256)]
    )
    alpha = ImageChops.multiply(feather, mask)
    patch = rendered.resize(mask.size, Image.Resampling.LANCZOS).convert("RGB")
    source = original.crop(box)
    if target == "garment":
        # Leave less original dye at an edge when the garment color changes strongly.
        color_change = ImageChops.difference(source, patch).convert("L").point(
            [max(0, min(255, (n - 45) * 7)) for n in range(256)]
        )
        alpha = Image.composite(mask, alpha, color_change)
    if preserve_texture:
        patch = restore_texture(source, patch)
    result = original.copy()
    result.paste(patch, box, alpha)
    return result


def restore_texture(source, rendered):
    """Restore subtle source grain only where the model kept color and illumination."""
    source_luma = source.convert("L")
    new_luma, cb, cr = rendered.convert("YCbCr").split()
    source_detail = ImageChops.subtract(source_luma, source_luma.filter(ImageFilter.GaussianBlur(1)),
                                        offset=128)
    new_detail = ImageChops.subtract(new_luma, new_luma.filter(ImageFilter.GaussianBlur(1)),
                                     offset=128)
    # Source details may be a logo or a stitch. Bound transfer to two code values and
    # fade it out where either luminance or either chroma channel has changed.
    delta = ImageChops.subtract(source_detail, new_detail, offset=128).point(
        [min(130, max(126, 128 + round((n - 128) * .25))) for n in range(256)]
    )
    difference = ImageChops.difference(source, rendered).split()
    difference = ImageChops.lighter(ImageChops.lighter(*difference[:2]), difference[2])
    weight = difference.point([max(0, min(255, round((14 - n) * 255 / 10))) for n in range(256)])
    luma = ImageChops.add(new_luma, Image.composite(delta, Image.new("L", rendered.size, 128), weight),
                          offset=-128)
    restored = Image.merge("YCbCr", (luma, cb, cr)).convert("RGB")
    return Image.composite(restored, rendered, ImageChops.difference(luma, new_luma).point(
        [0] + [255] * 255
    ))


def restore_skin_texture(source, rendered, skin_mask, *, body_mask=None):
    """Reconstruct missing luminance detail from corresponding original skin.

    Estimate the model's lighting separately from the source's fine local contrast.
    Exclude mask borders, strong structural/chroma changes, and clipping.
    """
    source_y, source_cb, source_cr = source.convert("YCbCr").split()
    target_y, target_cb, target_cr = rendered.convert("YCbCr").split()
    source_soft, target_soft = (image.filter(ImageFilter.GaussianBlur(1.45))
                                for image in (source_y, target_y))
    source_base, target_base = (image.filter(ImageFilter.GaussianBlur(3.6))
                                for image in (source_y, target_y))

    # Only restore detail missing from the generated version. A tone shift cancels
    # out in each band, so a normal lighting adjustment can retain real pores.
    fine = _detail_delta(source_y, source_soft, target_y, target_soft, .85, 11)
    middle = _detail_delta(source_soft, source_base, target_soft, target_base, .48, 7)
    correction = ImageChops.add(fine, middle, offset=-128)
    if body_mask is not None and body_mask.getbbox():
        # A larger skin surface also needs gradual local tone variation.
        source_mid = source_y.filter(ImageFilter.GaussianBlur(6.8))
        target_mid = target_y.filter(ImageFilter.GaussianBlur(6.8))
        tone = _detail_delta(source_base, source_mid, target_base, target_mid, .55, 5)
        neutral = Image.new("L", rendered.size, 128)
        correction = ImageChops.add(correction, Image.composite(tone, neutral, body_mask), offset=-128)
    correction = correction.point([max(114, min(142, n)) for n in range(256)])

    structure = ImageChops.difference(
        ImageChops.subtract(source_base, source_y.filter(ImageFilter.GaussianBlur(9)), offset=128),
        ImageChops.subtract(target_base, target_y.filter(ImageFilter.GaussianBlur(9)), offset=128),
    )
    chroma = ImageChops.lighter(ImageChops.difference(source_cb, target_cb),
                               ImageChops.difference(source_cr, target_cr))
    reliability = ImageChops.lighter(structure.point(lambda n: min(255, n * 2)), chroma)
    weight = reliability.point([max(0, min(255, (24 - n) * 16)) for n in range(256)])
    # Avoid lifting deep source noise or clipping already bright output channels.
    native_exposure = source_y.point([max(0, min(255, (n - 12) * 10)) for n in range(256)])
    headroom = target_y.point([max(0, min(255, min(n - 8, 249 - n) * 12)) for n in range(256)])
    interior = ImageChops.multiply(skin_mask, skin_mask.filter(ImageFilter.MinFilter(3))
                                   .filter(ImageFilter.GaussianBlur(1)))
    weight = ImageChops.multiply(ImageChops.multiply(weight, interior),
                                  ImageChops.multiply(headroom, native_exposure))
    delta = Image.composite(correction, Image.new("L", rendered.size, 128), weight)
    return ImageChops.add(rendered, Image.merge("RGB", (delta, delta, delta)), offset=-128)


def _detail_delta(source, source_base, target, target_base, amount, limit):
    source_detail = ImageChops.subtract(source, source_base, offset=128)
    target_detail = ImageChops.subtract(target, target_base, offset=128)
    return ImageChops.subtract(source_detail, target_detail, offset=128).point(
        [128 + max(-limit, min(limit, round((n - 128) * amount))) for n in range(256)]
    )


def inspect_local_edit(original, edited, box, mask):
    """Check texture-edit strength and preservation without claiming a realism score."""
    delta = ImageChops.difference(original.crop(box), edited.crop(box))
    protected = mask.point([255] + [0] * 255).convert("RGB")
    outside = ImageChops.multiply(delta, protected)
    if outside.getbbox():
        raise RuntimeError("Unexpected change outside the selected region")
    change = round(sum(ImageStat.Stat(delta, mask).mean) / 3, 2)
    return {"mean_change": change, "warning": "weak_edit" if change < 1.0 else None}
