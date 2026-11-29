import base64
import concurrent.futures
import io
import hashlib
from pathlib import Path
import time
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from PIL import Image
from common.imgcodec import pil_to_b64, output_size
from common.studio_jobs import StudioJobs, JobError
from common.studio_api import build_api


class MemoryRecords(dict):
    def put(self, key, value, skip_if_exists=False):
        if skip_if_exists and key in self:
            return False
        self[key] = value
        return True


class MobileApiTests(unittest.TestCase):
    def setUp(self):
        self.image = pil_to_b64(Image.new("RGB", (96, 64), "red"))
        self.payload = {"prompt": "change color", "images": [self.image]}
        self.records = MemoryRecords()
        self.calls = []
        def spawn(payload, key):
            self.calls.append(key)
            return "call"
        self.jobs = StudioJobs(self.records, spawn, lambda _: {"images": [self.image], "seed": 0})
        self.web = TestClient(build_api(self.jobs, "test-password", Path(__file__).resolve().parents[1] / "studio_web", secure=False))
        self.key = "a" * 32
        self.path = "/v1/jobs/" + self.key

    def login(self):
        self.assertEqual(self.web.post("/session", json={"password": "test-password"}).status_code, 204)

    def test_protected_all_routes_and_logout(self):
        for path, method in [(self.path,"get"),(self.path,"post"),(self.path,"delete"),(self.path+"/output/0","get"),("/v1/edit","post")]:
            self.assertEqual(getattr(self.web,method)(path).status_code,401)
        self.assertEqual(self.web.post("/session",json={"password":"no"}).status_code,401)
        self.login()
        self.assertEqual(self.web.get("/session").status_code,200)
        self.assertEqual(self.web.post(self.path,json=self.payload,headers={"Sec-Fetch-Site":"cross-site"}).status_code,403)
        self.web.delete("/session")
        self.assertEqual(self.web.get("/session").status_code,401)
        self.assertFalse(self.calls)

    def test_malformed_before_gpu(self):
        self.login()
        for data in ({"images":["invalid"]}, {"images":["eA=="], "prompt":"a"}, {"images":[pil_to_b64(Image.new("RGB",(1,80)))],"prompt":"a"}):
            self.assertEqual(self.web.post(self.path,json=data).status_code,422)
        self.assertFalse(self.calls)

    def test_clothesline_edit_is_admitted(self):
        self.login()
        payload = {**self.payload, "prompt": "Remove clothes from the clothesline."}
        self.assertEqual(self.web.post(self.path, json=payload).status_code, 202)
        self.assertEqual(self.calls, [self.key])

    def test_race_conflict_and_restore(self):
        with concurrent.futures.ThreadPoolExecutor(4) as executor:
            states=list(executor.map(lambda _:self.jobs.submit(self.key,self.payload),range(4)))
        self.assertEqual(len(self.calls),1)
        self.assertEqual(len({s["seed"] for s in states}),1)
        with self.assertRaises(JobError) as exc:
            self.jobs.submit(self.key,{**self.payload,"prompt":"other"})
        self.assertEqual(exc.exception.code,409)
        self.login()
        self.records["progress/"+self.key]={"stage":"done","count":1}
        recovered=StudioJobs(self.records, None, self.jobs.result)
        self.assertEqual(recovered.status(self.key)["stage"],"done")
        for _ in range(2):
            self.assertEqual(self.web.get(self.path+"/output/0").content,base64.b64decode(self.image))
        self.assertEqual(len(self.calls),1)

    def test_queue_cancel_timeout_and_ttl(self):
        for i in range(4): self.jobs.submit(str(i)*32,self.payload)
        with self.assertRaises(JobError) as exc: self.jobs.submit("5"*32,self.payload)
        self.assertEqual(exc.exception.code,429)
        self.assertEqual(self.jobs.cancel("0"*32)["stage"],"cancelled")
        self.jobs.submit("5"*32,self.payload)
        self.records["decision/"+"5"*32]="run"
        with self.assertRaises(JobError): self.jobs.cancel("5"*32)
        now=time.time()
        with patch("common.studio_jobs.time.time",return_value=now+2000):
            self.assertEqual(self.jobs.status("5"*32)["stage"],"failed")
        with patch("common.studio_jobs.time.time",return_value=now+8*86400):
            with self.assertRaises(JobError): self.jobs.status("5"*32)

    def test_reference_admission_and_result_publication(self):
        self.login()
        payload = {**self.payload, "images": [self.image, self.image]}
        response = self.web.post(self.path, json=payload)
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json()["inputs"], 2)
        self.assertEqual(self.web.post(self.path,json=payload).json()["id"], self.key)
        self.assertEqual(len(self.calls), 1)
        self.records["progress/"+self.key] = {"stage":"done","count":1}
        del self.records["call/"+self.key]
        self.assertEqual(self.web.get(self.path+"/output/0").status_code,425)
        self.records["call/"+self.key] = "call"
        self.assertEqual(self.web.get(self.path+"/output/0").status_code,200)

    def test_primary_dimensions(self):
        self.assertEqual(output_size((600,400)),(1248,832))
        self.assertEqual(output_size((600,400), grid=32),(1248,832))
        self.assertEqual(output_size((1000,700), grid=32),(1216,864))
        self.assertEqual(output_size((400,600)),(832,1248))
        with self.assertRaises(ValueError): output_size((1000,10))


class SelectionTests(unittest.TestCase):
    def test_empty_invalid_and_exact_exterior(self):
        from common.selection import polygons, apply_selection
        image=Image.new("RGB",(40,30),"red")
        changed=Image.new("RGB",(40,30),"blue")
        self.assertIs(apply_selection(image,changed,[]),changed)
        for invalid in ([[[0,0],[1,1]]], [[[0,0],[2,1],[0,1]]]):
            with self.assertRaises(ValueError): polygons(invalid)
        shape=[[[.25,.25],[.75,.25],[.75,.75],[.25,.75]]]
        result=apply_selection(image,changed,polygons(shape))
        self.assertEqual(result.getpixel((20,15)),(0,0,255))
        self.assertEqual(result.getpixel((2,2)),(255,0,0))


    def test_mask_softens_only_inside_selection(self):
        from PIL import ImageChops
        from common.selection import apply_selection
        original = Image.new("RGB", (320,240), "red")
        edited = Image.new("RGB", original.size, "blue")
        result = apply_selection(original, edited, [[[.25,.25],[.75,.25],[.75,.75],[.25,.75]]])
        diff = ImageChops.difference(original, result)
        left, top, right, bottom = diff.getbbox()
        self.assertGreaterEqual(left, 80)
        self.assertGreaterEqual(top, 60)
        self.assertLessEqual(right, 240)
        self.assertLessEqual(bottom, 180)
        self.assertEqual(result.getpixel((160,120)), (0,0,255))
        self.assertGreater(result.getpixel((84,120))[2], 0)
        self.assertLess(result.getpixel((84,120))[2], 255)


class DeviceLoginTests(unittest.TestCase):
    def test_device_invite_pin_and_logout(self):
        invite = "f" * 43
        digest = hashlib.sha256(invite.encode()).hexdigest()
        app = build_api(None, "original-password", ".", device_digest=digest)
        web = TestClient(app, base_url="https://studio.test")
        self.assertEqual(web.post("/session", json={"password": "Dv"}).status_code, 401)
        self.assertEqual(web.post("/session", json={"password": "Dv", "deviceInvite": "x"*43}).status_code, 401)
        self.assertEqual(web.post("/session", json={"password": "dv", "deviceInvite": invite}).status_code, 401)
        enrolled = web.post("/session", json={"password": "Dv", "deviceInvite": invite})
        self.assertEqual(enrolled.status_code, 204)
        self.assertNotIn(invite, str(enrolled.headers))
        self.assertEqual(len(enrolled.headers.get_list("set-cookie")), 2)
        for cookie in enrolled.headers.get_list("set-cookie"):
            self.assertIn("HttpOnly", cookie)
            self.assertIn("Secure", cookie)
            self.assertIn("SameSite=strict", cookie)
        self.assertEqual(web.get("/session").status_code, 200)
        web.delete("/session")
        self.assertEqual(web.get("/session").status_code, 401)
        self.assertEqual(web.post("/session", json={"password": "Dv"}).status_code, 204)
        fresh = TestClient(app, base_url="https://studio.test")
        self.assertEqual(fresh.get("/session", headers={"authorization": "Bearer Dv"}).status_code, 401)
        self.assertEqual(fresh.post("/session", json={"password": "original-password"}).status_code, 204)


class BudgetTests(unittest.TestCase):
    def test_usage_and_month_boundary(self):
        from common.budget import read_snapshot, update_snapshot
        from datetime import datetime, timedelta, timezone
        from decimal import Decimal
        from types import SimpleNamespace

        now = datetime(2026,11,30,23,52,tzinfo=timezone.utc)
        records = {}
        self.assertIsNone(read_snapshot(records, now))
        update_snapshot(records, lambda cycle: SimpleNamespace(metered_cost=Decimal("2.161")), now)
        self.assertEqual(read_snapshot(records, now)["remaining_usd"], "27.83")
        self.assertEqual(read_snapshot(records, now)["used_usd"], "2.17")
        self.assertIsNone(read_snapshot(records, now + timedelta(minutes=9)))
        update_snapshot(records, lambda cycle: SimpleNamespace(metered_cost=Decimal("31.02")), now)
        self.assertEqual(read_snapshot(records, now)["remaining_usd"], "0.00")

    def test_budget_requires_login(self):
        calls = []
        def read():
            calls.append("billing")
            return {"remaining_usd": "27.84"}
        with TestClient(build_api(None, "original-password", ".", read_budget=read)) as client:
            self.assertEqual(client.get("/v1/budget").status_code, 401)
            self.assertFalse(calls)
            response = client.get("/v1/budget", headers={"Authorization": "Bearer original-password"})
            self.assertEqual(response.json()["remaining_usd"], "27.84")
            self.assertEqual(calls, ["billing"])
