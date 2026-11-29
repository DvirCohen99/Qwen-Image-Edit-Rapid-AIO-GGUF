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
