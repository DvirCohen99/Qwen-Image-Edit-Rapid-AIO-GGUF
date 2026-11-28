import base64
import io
import tempfile
import threading
import unittest
from PIL import Image
from common.imgcodec import b64_to_pil, limit_size, pil_to_b64
from common.validation import validate_payload
from common.jobs import JobStore, QueueFull

class ValidationTests(unittest.TestCase):
    def test_valid_payload(self):
        data = pil_to_b64(Image.new("RGB", (16, 8)))
        result = validate_payload({"prompt": "edit", "images": [data], "seed": 0})
        self.assertEqual(result["seed"], 0)
        self.assertEqual(result["num_inference_steps"], 4)
    def test_invalid_inputs(self):
        data = pil_to_b64(Image.new("RGB", (16, 8)))
        base = {"prompt": "edit", "images": [data]}
        for change in ({"prompt": 4}, {"images": ["!!!!"]}, {"images": [None]},
                       {"seed": -1}, {"num_images": 5}, {"num_inference_steps": 1.5},
                       {"true_cfg_scale": float("nan")}, {"seed": True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_payload(dict(base, **change))
    def test_thin_image(self):
        self.assertEqual(limit_size(Image.new("RGB", (1, 10000))).size, (1, 2048))

class JobsTests(unittest.TestCase):
    def test_bounded_queue_and_restore(self):
        with tempfile.TemporaryDirectory() as root:
            jobs = JobStore(root, capacity=2)
            gate = threading.Event()
            active = []
            def worker(jid):
                active.append(jid)
                if not gate.wait(5):
                    raise RuntimeError("test timeout")
                jobs.set(jid, status="done", images=[Image.new("RGB", (8, 8))])
            try:
                jobs.submit("a"*32, 0, worker)
                jobs.submit("b"*32, 1, worker)
                with self.assertRaises(QueueFull):
                    jobs.submit("c"*32, 2, worker)
            finally:
                gate.set()
                jobs.close()
            self.assertEqual(active, ["a"*32, "b"*32])
            restored = JobStore(root)
            try:
                self.assertEqual(restored.get("a"*32)["images"][0].size, (8, 8))
                self.assertIsNone(restored.get("../bad"))
            finally:
                restored.close()
    def test_interrupted_job(self):
        with tempfile.TemporaryDirectory() as root:
            jobs = JobStore(root)
            jobs.set("a"*32, status="running")
            jobs.close()
            restored = JobStore(root)
            try:
                self.assertEqual(restored.get("a"*32)["status"], "error")
            finally:
                restored.close()

if __name__ == "__main__":
    unittest.main()
