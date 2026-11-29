import unittest

from PIL import Image, ImageChops, ImageDraw

from common.imgcodec import b64_to_pil, output_size, pil_to_b64
from common.photo_routing import automatic_scope, configure_automatic_photo, portrait_in_standard_frame


class AutomaticPhotoRoutingTest(unittest.TestCase):
    def setUp(self):
        self.image = pil_to_b64(Image.new("RGB", (512, 512)))
        self.face = Image.new("L", (512, 512))
        ImageDraw.Draw(self.face).ellipse((205, 103, 318, 244), fill=255)

    def payload(self, prompt):
        return {"images": [self.image], "prompt": prompt, "quality_profile": "preview", "seed": 42}

    def test_photographic_face_request_chooses_verified_portrait_automatically(self):
        prompts = [
            "Lift the shadows on the person's face slightly, keeping the original light direction, "
            "skin texture, expression and color.",
            "Brighten her face slightly.",
            "Make facial skin look more natural.",
            "תבהיר קצת את הפנים.",
            "אזן את התאורה בפנים",
        ]
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                data = self.payload(prompt)
                self.assertEqual(automatic_scope(data), "portrait")
                result = configure_automatic_photo(data, "portrait", segment=lambda *_a, **_k: self.face)
                self.assertEqual(result["prompt"], prompt)
                self.assertEqual(result["quality_profile"], "precision")
                self.assertEqual(result["automatic_photo_scope"], "portrait")
                mask = b64_to_pil(result["garment_mask"], output=True)
                self.assertEqual(mask.getbbox(), self.face.resize((256, 256), Image.Resampling.NEAREST).getbbox())

    def test_scene_request_holds_full_frame_and_settings(self):
        for prompt in ["Lift shadows across the entire photograph slightly.", "תקן את התאורה בכל התמונה"]:
            data = self.payload(prompt)
            self.assertEqual(automatic_scope(data), "scene")
            result = configure_automatic_photo(data, "scene", segment=lambda *_a, **_k: self.face)
            self.assertEqual(result, {**data, "automatic_photo_scope": "scene"})

    def test_compound_requests_and_explicit_selections_are_not_cropped(self):
        for prompt in ["Brighten the face and change the background.",
                       "Don't brighten the face.", "Brighten the face and recolor the shirt.",
                       "אחד את התאורה בפנים וגם שנה את הרקע"]:
            self.assertIsNone(automatic_scope(self.payload(prompt)))
        data = self.payload("Brighten her face.")
        self.assertIsNone(automatic_scope({**data, "selection": [[[.1,.1],[.8,.1],[.8,.8]]]}))
        self.assertIsNone(automatic_scope({**data, "images": [self.image, self.image]}))

    def test_two_faces_do_not_silently_choose_one_person(self):
        first = self.face.copy()
        ImageDraw.Draw(first).ellipse((37, 101, 152, 235), fill=255)
        data = self.payload("Brighten the face.")
        for detection in (Image.new("L", (512, 512)), first):
            unchanged = configure_automatic_photo(data, "portrait", segment=lambda *_a, **_k: detection)
            self.assertIs(unchanged, data)


    def test_automatic_crop_preserves_the_advertised_output_size_and_exterior(self):
        for size in [(512, 512), (1680, 1120)]:
            with self.subTest(size=size):
                original = Image.new("RGB", size, (57, 62, 70))
                edited = Image.new("RGB", size, (103, 89, 80))
                result = portrait_in_standard_frame(original, edited, self.face)
                self.assertEqual(result.size, output_size(size))
                unchanged = original.resize(result.size, Image.Resampling.LANCZOS)
                delta = ImageChops.difference(result, unchanged)
                self.assertIsNotNone(delta.getbbox())
                exterior = ImageChops.invert(self.face.resize(result.size, Image.Resampling.NEAREST)).convert("RGB")
                self.assertIsNone(ImageChops.multiply(delta, exterior).getbbox())

    def test_full_body_skin_request_is_full_frame_even_if_one_face_is_visible(self):
        for prompt in ["Make all the skin across the body look natural, keeping the clothing.",
                       "תעשה שהעור בכל הגוף ייראה מציאותי"]:
            with self.subTest(prompt=prompt):
                data = self.payload(prompt)
                self.assertEqual(automatic_scope(data), "scene")
                def clothed_skin(_image, *, require_clothing):
                    self.assertTrue(require_clothing)
                    return self.face
                self.assertEqual(configure_automatic_photo(data, "scene", segment=clothed_skin),
                                 {**data, "automatic_photo_scope": "scene"})
                self.assertIs(configure_automatic_photo(
                    data, "scene", segment=lambda *_a, **_k: Image.new("L", (512, 512))), data)

    def test_body_tone_detail_uses_visible_skin_without_touching_clothing(self):
        import math

        from PIL import ImageFilter, ImageStat
        from common.garment import restore_skin_texture

        source = Image.new("RGB", (128, 96))
        source.putdata([(int(156 + 16 * math.sin(x / 4)), int(113 + 16 * math.sin(x / 4)),
                         int(97 + 16 * math.sin(x / 4)))
                        for y in range(source.height) for x in range(source.width)])
        edited = ImageChops.add(source.filter(ImageFilter.GaussianBlur(6)),
                                Image.new("RGB", source.size, (14, 14, 14)))
        exposed = Image.new("L", source.size)
        ImageDraw.Draw(exposed).rectangle((8, 12, 119, 82), fill=255)
        arms_and_legs = Image.new("L", source.size)
        for region in [(12, 20, 42, 70), (70, 20, 112, 70)]:
            ImageDraw.Draw(arms_and_legs).rectangle(region, fill=255)
        basic = restore_skin_texture(source, edited, exposed)
        detailed = restore_skin_texture(source, edited, exposed, body_mask=arms_and_legs)
        delta = ImageChops.difference(basic, detailed)
        self.assertIsNotNone(delta.getbbox())
        unaffected = ImageChops.invert(arms_and_legs).convert("RGB")
        self.assertIsNone(ImageChops.multiply(delta, unaffected).getbbox())
        def tone_distance(image):
            source_luma = source.convert("L")
            luma = image.convert("L")
            def mid_band(channel):
                return ImageChops.subtract(channel.filter(ImageFilter.GaussianBlur(3.6)),
                                           channel.filter(ImageFilter.GaussianBlur(6.8)), offset=128)
            return ImageStat.Stat(ImageChops.difference(mid_band(source_luma), mid_band(luma)),
                                  arms_and_legs).mean[0]
        self.assertLess(tone_distance(detailed), tone_distance(basic))


    def test_regular_edit_automatically_uses_the_body_detail_mask(self):
        from unittest.mock import patch

        from common.skin_match import refine_result_skin
        from common.garment import restore_skin_texture

        original = Image.new("RGB", (112, 96), (158, 108, 94))
        rendered = Image.new("RGB", original.size, (178, 128, 114))
        body = Image.new("L", original.size)
        ImageDraw.Draw(body).rectangle((14, 15, 97, 79), fill=255)
        payload = {"images": [pil_to_b64(original)], "prompt": "Adjust the contrast", "quality_profile": "preview"}
        self.assertIsNone(automatic_scope(payload))
        result = {"images": [pil_to_b64(rendered)], "metrics": {}}
        with patch("common.skin_match.restore_skin_texture", wraps=restore_skin_texture) as restore:
            refine_result_skin(payload, result, segment=lambda _: body, source_masks=lambda _: (body, body))
        self.assertIsNotNone(restore.call_args.kwargs["body_mask"].getbbox())
