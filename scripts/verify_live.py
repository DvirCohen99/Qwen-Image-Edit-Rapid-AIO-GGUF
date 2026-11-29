"""Verify the deployed public UI and protected routes without submitting an edit."""
from decimal import Decimal
import http.cookiejar
import json
import os
import sys
import urllib.error
import urllib.request


def verify(base):
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )

    def request(path, body=None):
        payload = None if body is None else json.dumps(body).encode()
        query = urllib.request.Request(base + path, data=payload,
                                       headers={"Content-Type": "application/json"})
        try:
            with opener.open(query, timeout=30) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    status, home = request("/")
    assert status == 200 and b'id="timeline"' in home and b'id="boot"' in home
    assert b'id="pairLink"' in home and b'id="processingDetails"' in home
    assert b"backdrop-filter:" in request("/studio.css")[1]
    assert request("/session")[0] == 401
    assert request("/v1/budget")[0] == 401
    assert request("/session", {"password": "Dv"})[0] == 401
    assert request("/session", {"password": os.environ["MODAL_AUTH_TOKEN"].strip()})[0] == 204
    assert request("/session")[0] == 200
    assert request("/v1/jobs/" + "0" * 32)[0] == 404
    status, body = request("/v1/budget")
    assert status == 200, f"Budget endpoint returned {status}"
    data = json.loads(body)
    assert Decimal(0) <= Decimal(data["remaining_usd"]) <= Decimal(data["limit_usd"])
    assert data["cycle"] and data["updated_at"]
    print("Live UI, authorized monthly budget and job status verified without GPU usage.")


if __name__ == "__main__":
    verify(sys.argv[1])
