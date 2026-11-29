"""Exercise actual Gradio construction and event functions without a GPU."""
import os
import tempfile
import time
import unittest
from unittest.mock import patch
from PIL import Image
from common import ui

class StudioTests(unittest.TestCase):
    def test_edit_compare_reuse(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"JOB_STORE_DIR": root}):
            def fake_edit(**kwargs):
                return [Image.new("RGB", (32, 24), "blue")]
            studio = ui.build_ui(fake_edit)
            callbacks = {f.fn.__name__: f.fn for f in studio.fns.values() if f.fn}
            source = Image.new("RGB", (32, 24), "red")
            sent = callbacks["submit"]("", [source], "Change red to blue", "", 42, False, 1.0, 4, 1)
            job = sent[0]
            until = time.monotonic() + 5
            while time.monotonic() < until:
                state = callbacks["poll"](job)
                if isinstance(state[0], list):
                    break
                time.sleep(.05)
            else:
                self.fail("Edit did not finish")
            self.assertEqual(state[0][0].getpixel((0, 0)), (0, 0, 255))
            slider, side, before, after, panel = callbacks["compare_slider"](job, "0")
            self.assertTrue(slider["visible"])
            self.assertFalse(side["visible"])
            self.assertTrue(panel["visible"])
            self.assertEqual(slider["value"][0].size, slider["value"][1].size)
            self.assertEqual(before.getpixel((0, 0)), (255, 0, 0))
            self.assertEqual(after.getpixel((0, 0)), (0, 0, 255))
            self.assertEqual(callbacks["reuse"](job, "0")[0][0].size, (32, 24))
            self.assertEqual(callbacks["new_edit"](job)[0], "")
            studio.close()
