#!/usr/bin/env python3
"""Fetch and verify the measured AlNiCo 8 PBF-LB porosity dataset.

Upstream: Zenodo record 23390302 (CC BY 4.0), file ``pbf_porosity.csv``.

Run from the repository root::

    python scripts/fetch_alnico.py --check     # offline: verify pinned bytes
    python scripts/fetch_alnico.py --update    # re-download and re-pin

``--check`` needs no network and is part of CI.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CSV = REPO_ROOT / "data" / "raw" / "alnico8_pbf_porosity.csv"
PIN = REPO_ROOT / "data" / "raw" / "alnico8_pbf_porosity.sha256"
URL = "https://zenodo.org/api/records/23390302/files/pbf_porosity.csv/content"

#: MD5 published by Zenodo for this exact file, used as an independent check
#: that the bundled bytes are the upstream bytes.
UPSTREAM_MD5 = "4c4c37318fd8c4301ce345ebcbb90e94"


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def verify() -> int:
    if not CSV.is_file() or not PIN.is_file():
        print(f"MISSING {CSV} or {PIN}")
        return 1
    raw = CSV.read_bytes()
    expected = PIN.read_text(encoding="utf-8").split()[0]
    actual = sha256(raw)
    md5 = hashlib.md5(raw).hexdigest()  # noqa: S324 - provenance cross-check
    if actual != expected:
        print(f"SHA-256 MISMATCH: {actual} != {expected}")
        return 1
    if md5 != UPSTREAM_MD5:
        print(f"UPSTREAM MD5 MISMATCH: {md5} != {UPSTREAM_MD5}")
        return 1
    n_rows = raw.count(b"\n") - 1
    print(f"ok {CSV.name}: {len(raw)} bytes, {n_rows} data rows")
    print(f"   sha256={actual[:16]}... (matches pin)")
    print(f"   md5={md5} (matches Zenodo)")
    return 0


def update() -> int:
    CSV.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "c09-fetch/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        raw = response.read()
    CSV.write_bytes(raw)
    PIN.write_bytes((sha256(raw) + "\n").encode("utf-8"))
    print("re-pinned bundled dataset")
    return verify()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--update", action="store_true")
    args = parser.parse_args(argv)
    return verify() if args.check else update()


if __name__ == "__main__":
    sys.exit(main())
