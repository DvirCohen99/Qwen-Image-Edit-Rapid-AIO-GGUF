import unittest

from PIL import Image, ImageChops, ImageDraw

from common.garment import composite_garment, garment_mask, prepare_garment
from common.imgcodec import pil_to_b64
from common.validation import validate_payload


def sample_mask():
    mask = Image.new("L", (256, 256))
    draw = ImageDraw.Draw(mask)
    draw.polygon([(90, 90), (150, 92), (160, 145), (90, 155)], fill=255)
    draw.rectangle((105, 102, 120, 114), fill=0)
    return mask


class GarmentTest(unittest.TestCase):
    def test_local_crop_and_exact_preservation_including_holes(self):
        original = Image.new("RGB", (1600, 1000), (107, 123, 139))
        mask = garment_mask(pil_to_b64(sample_mask()))
        box, local, cropped = prepare_garment(original, mask)
        self.assertLess(local.width * local.height, original.width * original.height // 2)
        self.assertEqual(local.tobytes(), original.crop(box).tobytes())
        edited = Image.new("RGB", (1024, 1024), (34, 78, 125))
        result = composite_garment(original, edited, box, cropped)
        self.assertEqual(result.size, original.size)
        difference = ImageChops.difference(result, original)
        self.assertIsNotNone(difference.getbbox())
        native = mask.resize(original.size, Image.Resampling.NEAREST)
        protected = ImageChops.invert(native).convert("RGB")
        self.assertIsNone(ImageChops.multiply(protected, difference).getbbox())
        self.assertEqual(result.getpixel((700, 420)), original.getpixel((700, 420)))

    def test_bad_mask_rejected_before_render(self):
        source = pil_to_b64(Image.new("RGB", (1280, 720)))
        body = {"images": [source], "prompt": "Replace the orange jacket with a blue jacket"}
        encoded = pil_to_b64(sample_mask())
        self.assertEqual(validate_payload({**body, "garment_mask": encoded})["garment_mask"], encoded)
        self.assertNotIn("garment_mask", validate_payload(body))
        for bad in (42, "garbage", source, pil_to_b64(Image.new("L", (256, 256), 255)),
                    pil_to_b64(Image.new("L", (256, 256)))):
            with self.subTest(mask_type=type(bad)), self.assertRaises(ValueError):
                validate_payload({**body, "garment_mask": bad})
        with self.assertRaises(ValueError):
            validate_payload({**body, "garment_mask": encoded,
                              "selection": [[[0, 0], [1, 0], [1, 1]]]})

    def test_far_edge_and_panorama(self):
        original = Image.new("RGB", (1024, 128))
        mask = Image.new("L", (256, 256))
        ImageDraw.Draw(mask).rectangle((244, 234, 255, 255), fill=255)
        box, image, _ = prepare_garment(original, mask)
        self.assertEqual(box[2:], original.size)
        self.assertLessEqual(image.width / image.height, 8)

    def test_precision_profiles_keep_legacy_default_and_reject_incomplete_requests(self):
        base = {"images": [pil_to_b64(Image.new("RGB", (640, 480)))], "prompt": "Edit the jacket"}
        self.assertEqual(validate_payload(base)["quality_profile"], "preview")
        for invalid in ("maximum", "precision", "realism"):
            with self.assertRaises(ValueError):
                validate_payload({**base, "quality_profile": invalid})
        shape = [[(.2, .2), (.8, .2), (.8, .7)]]
        shape = [[list(point) for point in area] for area in shape]
        self.assertEqual(validate_payload({**base, "quality_profile": "precision",
                                           "selection": shape})["quality_profile"], "precision")

    def test_precision_texture_does_not_reintroduce_old_fabric_colors(self):
        from common.garment import restore_texture, inspect_local_edit

        source = Image.new("RGB", (32, 32), (201, 119, 23))
        replacement = Image.new("RGB", (32, 32), (26, 54, 94))
        self.assertEqual(restore_texture(source, replacement).tobytes(), replacement.tobytes())
        mask = Image.new("L", source.size, 255)
        report = inspect_local_edit(source, source.copy(), (0, 0, 32, 32), mask)
        self.assertEqual(report["warning"], "weak_edit")

    def test_source_skin_detail_survives_a_large_lighting_change(self):
        from PIL import ImageFilter, ImageStat
        from common.garment import restore_skin_texture, restore_texture

        for base in ((65, 44, 37), (127, 86, 68), (192, 150, 128)):
            with self.subTest(skin_tone=base):
                original = Image.new("RGB", (64, 64))
                original.putdata([
                    tuple(value + (7 if (x + y * 3) % 7 < 3 else -5) for value in base)
                    for y in range(64) for x in range(64)
                ])
                smooth = original.filter(ImageFilter.GaussianBlur(2.5))
                relit = ImageChops.add(smooth, Image.new("RGB", smooth.size, (28, 28, 28)))
                skin = Image.new("L", original.size)
                ImageDraw.Draw(skin).rectangle((8, 8, 55, 55), fill=255)
                restored = restore_skin_texture(original, relit, skin)
                # The legacy RGB-similarity gate did nothing despite corresponding skin.
                self.assertEqual(restore_texture(original, relit).tobytes(), relit.tobytes())
                changed = ImageChops.difference(restored, relit)
                self.assertIsNone(ImageChops.multiply(changed, ImageChops.invert(skin).convert("RGB")).getbbox())
                focus = (16, 16, 48, 48)
                self.assertGreater(ImageStat.Stat(restored.crop(focus).convert("L")).stddev[0], 3)
                new_mean = ImageStat.Stat(restored.crop(focus).convert("L")).mean[0]
                intended_mean = ImageStat.Stat(relit.crop(focus).convert("L")).mean[0]
                self.assertLess(abs(new_mean - intended_mean), 1)

    def test_skin_mode_and_manual_skin_mask_validate_before_gpu(self):
        full = Image.new("L", (256, 256), 255)
        body = {"images": [pil_to_b64(Image.new("RGB", (320, 240), "maroon"))],
                "prompt": "Adjust the light",
                "garment_mask": pil_to_b64(full), "mask_target": "skin"}
        self.assertEqual(validate_payload(body)["quality_profile"], "precision")
        with self.assertRaises(ValueError):
            validate_payload({**body, "quality_profile": "preview"})
        manual = {"images": body["images"], "prompt": body["prompt"],
                  "selection": [[[.1, .1], [.9, .1], [.9, .9], [.1, .9]]],
                  "quality_profile": "precision", "skin_mask": pil_to_b64(full)}
        self.assertEqual(validate_payload(manual)["skin_mask"], manual["skin_mask"])
        with self.assertRaises(ValueError):
            validate_payload({**manual, "quality_profile": "preview"})

    def test_skin_restoration_ignores_a_replaced_material(self):
        from common.garment import restore_skin_texture

        source = Image.new("RGB", (32, 32), (170, 117, 98))
        ImageDraw.Draw(source).ellipse((8, 8, 22, 22), fill=(140, 94, 79))
        replacement = Image.new("RGB", source.size, (18, 53, 150))
        protected = Image.new("L", source.size, 255)
        self.assertEqual(restore_skin_texture(source, replacement, protected).tobytes(),
                         replacement.tobytes())

    def test_revealed_skin_matches_photo_without_touching_original_skin_or_fabric(self):
        from PIL import ImageStat
        from common.skin_match import match_revealed_skin

        size = (96, 72)
        old_skin = Image.new("L", size)
        ImageDraw.Draw(old_skin).rectangle((3, 10, 28, 57), fill=255)
        selected = Image.new("L", size)
        ImageDraw.Draw(selected).rectangle((26, 3, 90, 66), fill=255)
        new_region = (42, 15, 83, 59)
        new_skin = old_skin.copy()
        ImageDraw.Draw(new_skin).rectangle(new_region, fill=255)
        original = Image.new("RGB", size, (28, 60, 98))
        for y in range(10, 58):
            for x in range(3, 29):
                delta = 6 if (x * 5 + y * 3) % 8 < 4 else -6
                original.putpixel((x, y), (172 + delta, 120 + delta, 99 + delta))
        generated = original.copy()
        ImageDraw.Draw(generated).rectangle(new_region, fill=(190, 146, 143))

        matched, area = match_revealed_skin(original, generated, selected, old_skin, new_skin, 42)
        repeat, _ = match_revealed_skin(original, generated, selected, old_skin, new_skin, 42)
        self.assertGreater(area, 1500)
        self.assertEqual(matched.tobytes(), repeat.tobytes())
        changed = ImageChops.difference(matched, generated)
        editable = ImageChops.multiply(new_skin, ImageChops.invert(old_skin))
        self.assertIsNone(ImageChops.multiply(changed, ImageChops.invert(editable).convert("RGB")).getbbox())
        skin = (48, 22, 77, 53)
        before = ImageStat.Stat(generated.crop(skin).convert("YCbCr"))
        after = ImageStat.Stat(matched.crop(skin).convert("YCbCr"))
        ref = ImageStat.Stat(original.crop((8, 16, 20, 50)).convert("YCbCr"))
        self.assertLess(sum(abs(x-y) for x, y in zip(after.mean[1:], ref.mean[1:])),
                        sum(abs(x-y) for x, y in zip(before.mean[1:], ref.mean[1:])))
        self.assertLess(abs(after.mean[0] - before.mean[0]), 2)
        self.assertGreater(after.stddev[0], 1)

    def test_skin_matching_requires_a_source_skin_reference(self):
        from common.skin_match import match_revealed_skin

        original = Image.new("RGB", (64, 64), (153, 109, 86))
        output = Image.new("RGB", original.size, (160, 115, 96))
        selected = Image.new("L", original.size, 255)
        no_skin = Image.new("L", original.size)
        result, count = match_revealed_skin(original, output, selected, no_skin, selected, 42)
        self.assertIs(result, output)
        self.assertEqual(count, 0)

    def test_standard_edit_matches_generated_skin_without_a_clothing_request(self):
        from common.imgcodec import b64_to_pil
        from common.skin_match import refine_result_skin

        size = (96, 72)
        original = Image.new("RGB", size, (39, 61, 91))
        source_mask = Image.new("L", size)
        ImageDraw.Draw(source_mask).rectangle((8, 10, 36, 62), fill=255)
        for y in range(10, 63):
            for x in range(8, 37):
                detail = 6 if (x + y) % 2 else -6
                original.putpixel((x, y), (173 + detail, 126 + detail, 103 + detail))

        # A framing or pose edit can move the skin away from its original pixels.
        edited = Image.new("RGB", size, (38, 60, 88))
        skin = (55, 10, 86, 62)
        ImageDraw.Draw(edited).rectangle(skin, fill=(173, 138, 133))
        result_mask = Image.new("L", size)
        ImageDraw.Draw(result_mask).rectangle(skin, fill=255)
        result = {"images": [pil_to_b64(edited)], "metrics": {}}
        refine_result_skin({"images": [pil_to_b64(original)], "prompt": "Change the camera framing",
                            "quality_profile": "preview", "seed": 42}, result, segment=lambda _: result_mask,
                           source_masks=lambda _: (source_mask, None))
        adjusted = b64_to_pil(result["images"][0], output=True)
        stats = result["metrics"]["skin_texture_pixels"][0]
        self.assertGreater(stats["matched"], 1000)
        self.assertEqual(stats["preserved"], 0)
        changed = ImageChops.difference(edited, adjusted)
        self.assertIsNone(ImageChops.multiply(changed, ImageChops.invert(result_mask).convert("RGB")).getbbox())

    def test_generated_skin_uses_its_own_detail_when_source_contains_no_skin(self):
        from common.skin_match import refine_skin

        size = (96, 72)
        original = Image.new("RGB", size, (34, 68, 100))
        edited = original.copy()
        result_skin = Image.new("L", size)
        ImageDraw.Draw(result_skin).rectangle((25, 12, 74, 64), fill=255)
        for y in range(12, 65):
            for x in range(25, 75):
                luma = 4 if (x + y) % 2 else -4
                edited.putpixel((x, y), (179 + luma, 135 + luma, 116 + luma))
        selected = Image.new("L", size)
        ImageDraw.Draw(selected).rectangle((35, 15, 65, 57), fill=255)
        output, stats = refine_skin(original, edited, selected, Image.new("L", size), result_skin, 1)
        self.assertGreater(stats["enhanced"], 1000)
        self.assertEqual(stats["matched"], 0)
        changed = ImageChops.difference(edited, output)
        self.assertIsNone(ImageChops.multiply(changed, ImageChops.invert(selected).convert("RGB")).getbbox())

    def test_unmodified_skin_pixels_are_kept_when_only_background_changes(self):
        from common.skin_match import refine_skin

        original = Image.new("RGB", (64, 64), (22, 28, 38))
        skin = Image.new("L", original.size)
        ImageDraw.Draw(skin).rectangle((22, 9, 43, 46), fill=255)
        original.paste((145, 109, 93), mask=skin)
        output = Image.new("RGB", original.size, (61, 51, 38))
        output.paste(original, mask=skin)
        refined, stats = refine_skin(original, output, Image.new("L", original.size, 255), skin, skin, 42)
        self.assertIs(refined, output)
        self.assertEqual(stats, {"preserved": 0, "matched": 0, "enhanced": 0})


    def test_portrait_selection_cannot_include_body_or_background(self):
        from common.skin_match import limit_portrait_selection

        actual_face = Image.new("L", (512, 512))
        ImageDraw.Draw(actual_face).rectangle((202, 90, 302, 204), fill=255)
        accepted = limit_portrait_selection(Image.new("L", (256, 256), 255), actual_face)
        self.assertEqual(accepted.getbbox(), actual_face.resize((256, 256), Image.Resampling.NEAREST).getbbox())
        only_body = Image.new("L", (256, 256))
        ImageDraw.Draw(only_body).rectangle((40, 135, 220, 240), fill=255)
        with self.assertRaises(ValueError):
            limit_portrait_selection(only_body, actual_face)

    def test_portrait_crops_natively_with_context_and_uses_precision(self):
        photo = Image.new("RGB", (512, 512), (121, 115, 105))
        mask = Image.new("L", (256, 256))
        ImageDraw.Draw(mask).rectangle((100, 74, 152, 134), fill=255)
        box, cropped, local_mask = prepare_garment(photo, mask, portrait=True)
        _, ordinary, _ = prepare_garment(photo, mask)
        self.assertEqual(cropped.tobytes(), photo.crop(box).tobytes())
        self.assertLess(cropped.width * cropped.height, ordinary.width * ordinary.height)
        self.assertGreater(cropped.width, local_mask.getbbox()[2] - local_mask.getbbox()[0])
        payload = validate_payload({"images": [pil_to_b64(photo)], "prompt": "Lift the portrait shadows",
                                    "garment_mask": pil_to_b64(mask), "mask_target": "portrait"})
        self.assertEqual(payload["quality_profile"], "precision")
