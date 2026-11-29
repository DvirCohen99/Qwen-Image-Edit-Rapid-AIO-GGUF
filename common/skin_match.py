"""Preserve and match photographic skin detail in every image edit."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageChops, ImageFilter

from common.garment import garment_mask, restore_skin_texture
from common.imgcodec import b64_to_pil, pil_to_b64
from common.selection import selection_mask

MODEL = "/opt/studio-garments/garment.tflite"


@lru_cache(maxsize=1)
def _segmenter():
    from mediapipe.tasks.python import BaseOptions, vision

    return vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=MODEL, delegate=BaseOptions.Delegate.CPU),
        output_category_mask=True,
        output_confidence_masks=False,
    ))


def _skin_labels(image):
    import mediapipe as mp

    raster = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    result = _segmenter().segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                          data=np.asarray(raster)))
    return result.category_mask.numpy_view().reshape(raster.height, raster.width).copy()


def _has_clothing(labels):
    clothes = np.count_nonzero(labels == 4)
    foreground = np.count_nonzero(labels)
    return clothes >= max(labels.size * .06, foreground * .20)


def _skin_mask(pixels, size):
    mask = pixels.astype(np.uint8) * 255
    return Image.fromarray(mask).resize(size, Image.Resampling.NEAREST)


def visible_skin(image, *, face_only=False, require_clothing=False):
    labels = _skin_labels(image)
    if require_clothing and not _has_clothing(labels):
        return Image.new("L", image.size)
    skin = (labels == 3) if face_only else ((labels == 2) | (labels == 3))
    return _skin_mask(skin, image.size)


def visible_source_masks(image):
    labels = _skin_labels(image)
    body = labels == 2
    all_skin = _skin_mask(body | (labels == 3), image.size)
    return all_skin, _skin_mask(body, image.size) if _has_clothing(labels) and body.any() else None


def limit_portrait_selection(requested, detected):
    """Intersect the client selection with facial skin verified on the source."""
    size = (256, 256)
    face = detected.resize(size, Image.Resampling.NEAREST)
    accepted = ImageChops.multiply(requested, face)
    if accepted.histogram()[255] < 24:
        raise ValueError("לא זוהה עור פנים בסימון. בחר פנים שנראות בבירור בתמונה.")
    return accepted


def refine_result_skin(payload, result, *, segment=visible_skin, source_masks=visible_source_masks):
    """Refine the published PNGs regardless of prompt, profile, or selection mode."""
    original = b64_to_pil(payload["images"][0])
    selected = payload.get("garment_mask")
    target = payload.get("mask_target")
    smart_mask = garment_mask(selected, kind="skin" if target in ("skin", "portrait") else "garment") if selected else None
    source_skin, body = source_masks(original)
    if target == "skin" and smart_mask is not None:
        source_skin = smart_mask.resize(original.size, Image.Resampling.NEAREST)
    elif payload.get("skin_mask"):
        source_skin = garment_mask(payload["skin_mask"], kind="skin").resize(original.size, Image.Resampling.NEAREST)
    regions = payload.get("selection")
    summaries = []
    published = []
    for index, encoded in enumerate(result["images"]):
        edited = b64_to_pil(encoded, output=True).convert("RGB")
        result_skin = segment(edited)
        if smart_mask is not None:
            edit_mask = smart_mask.resize(edited.size, Image.Resampling.NEAREST)
        elif regions:
            edit_mask = selection_mask(edited.size, regions)[0]
        else:
            edit_mask = Image.new("L", edited.size, 255)
        comparable = original.resize(edited.size, Image.Resampling.LANCZOS)
        source_mask = source_skin.resize(edited.size, Image.Resampling.NEAREST)
        body_mask = body.resize(edited.size, Image.Resampling.NEAREST) if body is not None else None
        output, summary = refine_skin(comparable, edited, edit_mask, source_mask, result_skin,
                                      int(payload.get("seed") or 0) + index, body_mask=body_mask)
        published.append(pil_to_b64(output) if any(summary.values()) else encoded)
        summaries.append(summary)
    result["images"] = published
    result["metrics"]["skin_texture"] = any(s["preserved"] for s in summaries)
    result["metrics"]["revealed_skin_pixels"] = [s["matched"] for s in summaries]
    result["metrics"]["skin_texture_pixels"] = summaries


def refine_skin(original, output, selected, source_skin, result_skin, seed, *, body_mask=None):
    """Use matching original skin when aligned and nearby source skin otherwise."""
    stats = {"preserved": 0, "matched": 0, "enhanced": 0}
    common = ImageChops.multiply(source_skin, result_skin)
    combined = ImageChops.lighter(source_skin, result_skin)
    same_layout = common.histogram()[255] >= .55 * max(1, combined.histogram()[255])

    differences = ImageChops.difference(original, output).split()
    change = ImageChops.lighter(ImageChops.lighter(*differences[:2]), differences[2])
    # A composited source pixel can remain identical inside the selection, too.
    changed = change.point([0, 0] + [255] * 254)
    editable = ImageChops.multiply(selected, changed).point([0] * 128 + [255] * 128)
    if same_layout:
        retained = ImageChops.multiply(editable, common)
        box = retained.getbbox()
        if box:
            patch = output.crop(box)
            body = body_mask.crop(box) if body_mask is not None else None
            revised = restore_skin_texture(original.crop(box), patch, retained.crop(box), body_mask=body)
            if ImageChops.difference(revised, patch).getbbox():
                output = output.copy()
                output.paste(revised, box)
                stats["preserved"] = retained.histogram()[255]

    if source_skin.getbbox():
        output, stats["matched"] = match_revealed_skin(
            original, output, editable, source_skin, result_skin, seed, registered=same_layout)
    if not stats["preserved"] and not stats["matched"]:
        # If matching was unavailable, use only detail already in the generated skin.
        output, stats["enhanced"] = enhance_generated_detail(output, ImageChops.multiply(editable, result_skin))
    return output, stats


def enhance_generated_detail(output, mask):
    box = mask.getbbox()
    if not box:
        return output, 0
    patch = output.crop(box)
    local = mask.crop(box)
    luma = patch.convert("L")
    detail = _fine_detail(luma)
    # Moderate detail only, leaving large edges and high-contrast features alone.
    delta = np.where(np.abs(detail) <= 10, np.clip(detail * .36, -3, 3), 0)
    offset = Image.fromarray(np.rint(delta + 128).astype(np.uint8))
    changed = ImageChops.add(patch, Image.merge("RGB", (offset, offset, offset)), offset=-128)
    alpha = ImageChops.multiply(local, local.filter(ImageFilter.MinFilter(3))
                                .filter(ImageFilter.GaussianBlur(1.2)))
    changed = Image.composite(changed, patch, alpha)
    if not ImageChops.difference(changed, patch).getbbox():
        return output, 0
    result = output.copy()
    result.paste(changed, box)
    return result, local.histogram()[255]


def match_revealed_skin(original, output, selected, source_skin, result_skin, seed, *, registered=True):
    """Match chroma and fine-detail strength without changing the model's shading."""
    new_skin = ImageChops.multiply(selected, result_skin)
    if registered:
        new_skin = ImageChops.multiply(new_skin, ImageChops.invert(source_skin))
    box = new_skin.getbbox()
    if not box or new_skin.histogram()[255] < 36:
        return output, 0

    donor = np.asarray(source_skin.filter(ImageFilter.MinFilter(5))) == 255
    donor_y, donor_x = np.nonzero(donor)
    if donor_y.size < 80:
        return output, 0
    left, top, right, bottom = box
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    distance = (donor_x - center_x) ** 2 + (donor_y - center_y) ** 2
    count = min(donor_y.size, 2048)
    nearby = np.argpartition(distance, count - 1)[:count]
    donor_y, donor_x = donor_y[nearby], donor_x[nearby]

    source_color = original.convert("YCbCr")
    output_patch = output.crop(box)
    output_color = output_patch.convert("YCbCr")
    donor_color = np.asarray(source_color)[donor_y, donor_x]
    result = np.array(output_color, dtype=np.float32)
    mask = new_skin.crop(box)
    interior = np.asarray(mask.filter(ImageFilter.MinFilter(3))) == 255
    if np.count_nonzero(interior) < 36:
        return output, 0
    chroma_shift = np.median(donor_color[:, 1:], axis=0) - np.median(result[interior, 1:], axis=0)
    # A deliberate or substantial color transformation should retain its palette.
    if np.max(np.abs(chroma_shift)) > 32:
        chroma_shift[:] = 0
    result[..., 1:] += np.clip(chroma_shift * .65, -8, 8)

    source_luma = source_color.getchannel("Y")
    target_luma = output_color.getchannel("Y")
    donor_detail = _fine_detail(source_luma)[donor_y, donor_x]
    target_detail = _fine_detail(target_luma)[interior]
    donor_spread = _spread(donor_detail)
    target_spread = _spread(target_detail)
    # Match missing high-frequency energy, bounded to avoid exaggerated texture.
    strength = min(3.8, max(0.0, donor_spread ** 2 - target_spread ** 2) ** .5)
    if strength >= .40:
        samples = np.random.default_rng(seed).choice(donor_detail, size=target_luma.size[::-1])
        random_residual = samples - np.mean(samples)
        random_residual *= strength / max(.1, np.std(random_residual))
        exposure = np.minimum(result[..., 0] - 10, 245 - result[..., 0])
        result[..., 0] += np.clip(random_residual, -7, 7) * np.clip(exposure / 18, 0, 1)

    if strength < .40 and np.max(np.abs(chroma_shift)) < .8:
        return output, 0
    pixels = np.rint(np.clip(result, 0, 255)).astype(np.uint8)
    corrected = Image.frombytes("YCbCr", output_patch.size, pixels.tobytes()).convert("RGB")
    # Filter inward so untouched source skin and neighboring fabric stay bit-exact.
    alpha = mask.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(1.6))
    alpha = ImageChops.multiply(alpha, mask)
    result_image = output.copy()
    result_image.paste(corrected, box, alpha)
    return result_image, mask.histogram()[255]


def _fine_detail(luma):
    return (np.asarray(luma, dtype=np.float32)
            - np.asarray(luma.filter(ImageFilter.GaussianBlur(1.25)), dtype=np.float32))


def _spread(values):
    # Ignore isolated strong edges such as a tattoo or a shadow edge.
    return float(np.percentile(np.abs(values - np.median(values)), 70))
