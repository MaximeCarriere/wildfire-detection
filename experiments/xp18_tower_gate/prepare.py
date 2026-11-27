#!/usr/bin/env python3
"""Shrink every FIgLib frame once, to the tile scales XP18 trains and tests on.

Decoding a 3 MP JPEG costs more than a training step, so each sequence is
decoded once and cached as uint8 arrays, one per scale, laid out so a 96x96
crop of the cached image is one tile:

    s1   96 x 96      the whole frame             (1x1)
    s3   192 x 288    3 x 2 tiles of 96 x 96
    s6   384 x 576    6 x 4 tiles
    s12  768 x 1152   12 x 8 tiles   (test sequences only: XP17 reports it)

Preprocessing is XP17's: greyscale, the top 3% (HPWREN's text banner) dropped,
INTER_AREA. Resizing the whole frame and cropping a grid matches XP17's
resize-each-cell to within rounding at the cell edges.

    python prepare.py --src ../../data/figlib --out ../../data/xp18_cache
    python prepare.py --src ../../data/figlib_test --out ../../data/xp18_cache_test --s12
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

BANNER = 0.03
SCALES = {"s1": (1, 1), "s3": (3, 2), "s6": (6, 4)}


def frames(seq: Path):
    """(offset s, path) for every frame whose name carries an offset."""
    out = []
    for p in seq.glob("*.jpg"):
        parts = p.stem.replace("%%2B", "+").replace("%2B", "+").split("_")
        if len(parts) == 2:
            try:
                out.append((int(parts[1]), p))
            except ValueError:
                pass
    return sorted(out)


def one(job):
    seq, out, scales = job
    dst = out / seq.name
    if all((dst / f"{k}.npy").exists() for k in scales) and (dst / "off.npy").exists():
        return seq.name, "cached"
    fr = frames(seq)
    if not fr:
        return seq.name, "no offsets"
    arrays = {k: [] for k in scales}
    offs = []
    for off, p in fr:
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        im = im[int(im.shape[0] * BANNER):]
        for k, (nx, ny) in scales.items():
            arrays[k].append(cv2.resize(im, (96 * nx, 96 * ny), interpolation=cv2.INTER_AREA))
        offs.append(off)
    if not offs:
        return seq.name, "unreadable"
    dst.mkdir(parents=True, exist_ok=True)
    for k, a in arrays.items():
        np.save(dst / f"{k}.npy", np.stack(a))
    np.save(dst / "off.npy", np.array(offs, np.int32))   # written last: marks the sequence done
    return seq.name, f"{len(offs)} frames"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--s12", action="store_true", help="also cache 12x8 (test set)")
    ap.add_argument("--only-s12", action="store_true", help="cache only 12x8 (adds to an existing cache)")
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    scales = dict(SCALES, **({"s12": (12, 8)} if a.s12 else {}))
    if a.only_s12:
        scales = {"s12": (12, 8)}
    seqs = sorted(d for d in a.src.iterdir() if d.is_dir() and not d.name.startswith("."))
    a.out.mkdir(parents=True, exist_ok=True)
    with Pool(a.jobs) as pool:
        for i, (name, msg) in enumerate(pool.imap_unordered(one, [(s, a.out, scales) for s in seqs]), 1):
            print(f"[{i}/{len(seqs)}] {name}: {msg}", flush=True)


if __name__ == "__main__":
    main()
