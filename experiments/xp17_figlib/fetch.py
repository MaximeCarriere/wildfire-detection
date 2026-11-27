#!/usr/bin/env python3
"""Fetch a fixed, seeded sample of HPWREN FIgLib ignition sequences.

FIgLib (HPWREN Fire Ignition images Library, UC San Diego): 500+ sequences
from fixed-view HPWREN cameras, one frame a minute from 40 min before to
40 min after the first visible plume. File names carry the offset in
seconds from that moment: 1499805653_-00540.jpg is 9 min before.
https://hpwren.ucsd.edu/FIgLib/ (data provided as-is by HPWREN.)

The sample is drawn from the published list with a fixed seed, so the
same sequences come back on any machine. Writes data/figlib/<sequence>/.

    python fetch.py --n 60
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

BASE = "https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data"
REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "figlib"


def listing() -> list[str]:
    html = urllib.request.urlopen(f"{BASE}/Tar/index.html", timeout=60).read().decode()
    return sorted(set(re.findall(r"(\d{8}_[A-Za-z0-9_\-]+?)\.tgz", html)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--redraw", action="store_true",
                    help="draw a new sample from the live list instead of sample.txt")
    a = ap.parse_args()
    frozen = Path(__file__).with_name("sample.txt")
    if frozen.exists() and not a.redraw:
        # the published list grows; XP17's sample is frozen here
        names = sample = frozen.read_text().split()
    else:
        names = listing()
        sample = sorted(random.Random(a.seed).sample(names, a.n))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample.txt").write_text("\n".join(sample) + "\n")
    print(f"{len(names)} sequences published; sampling {len(sample)} (seed {a.seed})")
    for i, name in enumerate(sample, 1):
        n = download(name)
        print(f"[{i}/{len(sample)}] {name}: {n} frames", flush=True)


def download(name: str, out: Path = OUT) -> int:
    """Fetch one sequence into out/<name>/ (skipped if already there); returns its frame count.
    Extracts into a private temp dir, so several downloads can run at once."""
    dest = out / name
    if dest.is_dir() and any(dest.glob("*.jpg")):
        return len(list(dest.glob("*.jpg")))
    tmp = out / f".tmp-{name}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    tgz = tmp / f"{name}.tgz"
    subprocess.run(["curl", "-sSL", "--retry", "3", "-m", "900", "-o", str(tgz),
                    f"{BASE}/Tar/{name}.tgz"], check=True)
    with tarfile.open(tgz) as t:
        t.extractall(tmp, filter="data")
    tgz.unlink()
    # tarballs from 2024 on nest the sequence under Data/HPWREN-FIgLib/...
    src = next((d for d in tmp.rglob(name) if d.is_dir()), None)
    if src is None:
        raise RuntimeError(f"{name}: no {name}/ directory in the tarball")
    shutil.rmtree(dest, ignore_errors=True)
    shutil.move(str(src), dest)
    shutil.rmtree(tmp, ignore_errors=True)
    return len(list(dest.glob("*.jpg")))

if __name__ == "__main__":
    main()
