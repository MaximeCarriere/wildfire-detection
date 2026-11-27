#!/usr/bin/env python3
"""Score XP17's 60 test sequences with an XP18 gate, in XP17's format.

Writes results/raw/<tag>_scores.json with the same layout as
xp17_figlib_scores.json (sequences -> frames -> scale -> tile scores, tiles in
row-major order), so experiments/xp17_figlib/analyse.py scores it with the
identical protocol:

    python evaluate.py --weights ../../weights/xp18_c1.pt --channels 1 --cache ../../data/xp18_cache_test
    python ../xp17_figlib/analyse.py --raw ../../results/raw/xp18_c1_scores.json --out ../../results/raw/xp18_c1.json

Float32 on the GPU. The int8 check is separate (to_tflite.py), as for xp15.
--channels 1 with the xp15 weights is the control: it should reproduce XP17's ~0.5.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("xp18_train", HERE / "train.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

SCALES = {"1x1": ("s1", 1, 1), "3x2": ("s3", 3, 2), "6x4": ("s6", 6, 4), "12x8": ("s12", 12, 8)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--channels", type=int, choices=(1, 2), required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ref-lag", type=int, default=60)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.weights.name.startswith("gate_96px"):          # the xp15 control
        model = T.build(1, a.weights)
    else:
        model = T.build(a.channels, None)
        model.load_state_dict(torch.load(a.weights, map_location="cpu"))
    model.to(dev).eval()

    test = (REPO / "experiments" / "xp17_figlib" / "sample.txt").read_text().split()
    names = [s for s in test if (a.cache / s / "off.npy").exists()]
    out = {"model": a.weights.name, "channels": a.channels, "precision": "float32",
           "scales": {k: [nx, ny] for k, (_, nx, ny) in SCALES.items()}, "sequences": {}}
    with torch.no_grad():
        for k, n in enumerate(names, 1):
            off = np.load(a.cache / n / "off.npy")
            prev = T.ref_index(off, a.ref_lag)
            frames = {int(o): {} for o in off}
            for scale, (key, nx, ny) in SCALES.items():
                arr = np.load(a.cache / n / f"{key}.npy", mmap_mode="r")
                for i0 in range(0, len(off), 8):
                    idx = range(i0, min(i0 + 8, len(off)))
                    x = torch.from_numpy(np.stack([T.tiles(arr[i], arr[prev[i]], nx, ny, a.channels) for i in idx]))
                    p = torch.sigmoid(T.max_tile_logits(model, x, dev)).cpu().numpy()
                    for i, row in zip(idx, p):
                        frames[int(off[i])][scale] = [round(float(v), 5) for v in row]
            out["sequences"][n] = {"frames": frames}
            print(f"[{k}/{len(names)}] {n}", flush=True)
    dst = REPO / "results" / "raw" / f"{a.tag}_scores.json"
    dst.write_text(json.dumps(out, separators=(",", ":")))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
