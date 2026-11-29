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
