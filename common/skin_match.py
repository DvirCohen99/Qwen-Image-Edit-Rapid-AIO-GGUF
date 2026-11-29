"""Match newly visible skin to the original photograph after a wardrobe edit."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageChops, ImageFilter

MODEL = "/opt/studio-garments/garment.tflite"


@lru_cache(maxsize=1)
def _segmenter():
    from mediapipe.tasks.python import BaseOptions, vision

    return vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=MODEL, delegate=BaseOptions.Delegate.CPU),
        output_category_mask=True,
        output_confidence_masks=False,
    ))


def visible_skin(image):
    import mediapipe as mp

    raster = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    result = _segmenter().segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                          data=np.asarray(raster)))
    labels = result.category_mask.numpy_view().reshape(raster.height, raster.width)
    mask = ((labels == 2) | (labels == 3)).astype(np.uint8) * 255
    return Image.fromarray(mask).resize(image.size, Image.Resampling.NEAREST)


def match_revealed_skin(original, output, selected, source_skin, result_skin, seed):
    """Match chroma and fine-detail strength without changing the model's shading."""
    new_skin = ImageChops.multiply(selected, result_skin)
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
