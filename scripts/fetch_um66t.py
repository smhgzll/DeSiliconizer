#!/usr/bin/env python3
"""Download the UM66T die photograph and check that it is the one the project was made with.

The photo is by Ken Shirriff (righto.com) and states no licence, so it is not part of this
repository. Ask the author before you publish it or pictures made from it.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://static.righto.com/images/um66t/die2.jpg"
SHA256 = "8c0abc18dec3e4d04e9ba23eda822fa0eace83fe853b35e8a54c92eee07679a6"
OUT = Path(__file__).resolve().parents[1] / "um66t" / "die2.jpg"

if OUT.exists():
    data = OUT.read_bytes()
else:
    with urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
        data = r.read()
if hashlib.sha256(data).hexdigest() != SHA256:
    sys.exit(f"{OUT if OUT.exists() else URL}: not the expected image (hash differs)")
OUT.parent.mkdir(exist_ok=True)
if not OUT.exists():
    OUT.write_bytes(data)
print("ok:", OUT)
