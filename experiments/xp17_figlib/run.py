#!/usr/bin/env python3
"""XP17: the xp15 gate on real tower footage (HPWREN FIgLib).

Every number about the gate so far is on D-Fire, whose negatives are not sky
and whose smoke is mostly close and large. FIgLib is what a lookout camera
actually sees: one frame a minute from 40 min before to 40 min after the first
visible plume, from fixed cameras on mountain tops, plumes often a few pixels
wide at 10-30 km.

The gate sees 96x96 greyscale. How much of the scene goes into those 96
pixels is the lens choice, so it is the variable here: the frame is cut into
tiles and every tile is scored, at four scales.
  1x1    the whole frame (a XIAO with a wide lens, ~66-90 deg)
  3x2    6 tiles   (a ~30 deg lens, or 6 nodes per tower)
  6x4    24 tiles  (~15 deg)
  12x8   96 tiles  (~7 deg; a telephoto, or a pan-tilt head stepping through)
A frame "fires" at a scale if any tile scores >= the threshold.

Model: the int8 flatbuffer embedded in the camera firmware (model_data.h),
the bytes the XIAO executes, through LiteRT with the firmware's arithmetic
(same Gate class as XP16). The top 3% of rows is dropped: HPWREN stamps a
text banner there that a deployed camera would not have.

Writes results/raw/xp17_figlib_scores.json (every tile score); analyse.py
turns that into the README tables.

    python run.py --model ../../../wildfire-edge/camera-node/firmware/camera_node/model_data.h
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
# XP16's Gate and model loader, validated there against xp15's per-frame scores
_spec = importlib.util.spec_from_file_location(
    "xp16", REPO / "experiments" / "xp16_strip_bearing" / "run.py")
xp16 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xp16)
Gate, load_model_bytes = xp16.Gate, xp16.load_model_bytes

SCALES = {"1x1": (1, 1), "3x2": (3, 2), "6x4": (6, 4), "12x8": (12, 8)}
BANNER = 0.03


def tiles(im: np.ndarray, nx: int, ny: int):
    h, w = im.shape
    for j in range(ny):
        for i in range(nx):
            yield im[j * h // ny:(j + 1) * h // ny, i * w // nx:(i + 1) * w // nx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--data", type=Path, default=REPO / "data" / "figlib")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "raw" / "xp17_figlib_scores.json")
    a = ap.parse_args()

    gate = Gate(load_model_bytes(a.model))
    seqs = [s for s in (a.data / "sample.txt").read_text().split() if (a.data / s).is_dir()]
    out = {"model": str(a.model.name), "scales": SCALES, "banner_frac": BANNER,
           "threshold_xp15": 0.97, "sequences": {}}
    t0, n = time.time(), 0
    for k, s in enumerate(seqs, 1):
        frames = {}
        for p in sorted((a.data / s).glob("*.jpg")):
            # <unix time>_<offset s>.jpg; one 2025 sequence URL-encodes the '+'
            parts = p.stem.replace("%%2B", "+").replace("%2B", "+").split("_")
            if len(parts) != 2:
                continue        # 20200831_FIRE_wc-n-mobo-c has no offsets: not scorable
            off = int(parts[1])
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            im = im[int(im.shape[0] * BANNER):]
            frames[off] = {name: [round(gate(cv2.resize(t, (96, 96), interpolation=cv2.INTER_AREA)), 5)
                                  for t in tiles(im, nx, ny)]
                           for name, (nx, ny) in SCALES.items()}
            n += 1
        if not frames:
            out.setdefault("excluded", []).append(s)
            print(f"[{k}/{len(seqs)}] {s}: no ignition offsets in the file names, excluded")
            continue
        out["sequences"][s] = {"shape": list(im.shape), "frames": frames}
        print(f"[{k}/{len(seqs)}] {s}: {len(frames)} frames ({time.time() - t0:.0f} s)", flush=True)
    a.out.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{n} frames x {sum(x * y for x, y in SCALES.values())} tiles in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
