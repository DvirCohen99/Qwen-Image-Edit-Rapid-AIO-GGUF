"""Trim credential transport whitespace without printing credential values."""
import os
import subprocess
import sys

def main():
    env = os.environ.copy()
    for key in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_AUTH_TOKEN", "HF_TOKEN", "HF_READ_TOKEN"):
        if key in env:
            env[key] = env[key].strip()
    for key in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
        if not env.get(key):
            raise SystemExit(f"{key} is missing")
        if any(char.isspace() for char in env[key]):
            raise SystemExit(f"{key} contains embedded whitespace")
    return subprocess.call(sys.argv[1:], env=env)

if __name__ == "__main__":
    raise SystemExit(main())
