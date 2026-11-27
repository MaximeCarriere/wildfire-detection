#!/usr/bin/env python3
"""XP18 gate -> int8 TFLite, checked the way xp15's port was, then scored as int8.

1. Keras float against torch float on test tiles (catches a bad weight copy).
2. Quantize, calibrating on tiles from *training* sequences only.
3. int8 against float on test tiles: how far scores move.
4. Score all 60 test sequences with the int8 model, in XP17's format, so
   ../xp17_figlib/analyse.py reports what the XIAO would actually do.

Runs where TensorFlow is (a laptop); needs the caches from prepare.py.

    python export.py --weights ../../weights/xp18_c2.pt --channels 2 \
        --cache ../../data/xp18_cache --test-cache ../../data/xp18_cache_test
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments" / "xp15_esp32_gate"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _load("xp18_train", HERE / "train.py")
X15 = _load("xp15_tflite", REPO / "experiments" / "xp15_esp32_gate" / "to_tflite.py")
SCALES = {"1x1": ("s1", 1, 1), "3x2": ("s3", 3, 2), "6x4": ("s6", 6, 4), "12x8": ("s12", 12, 8)}


REF_LAG = 60


def seq_tiles(cache: Path, name: str, key: str, nx: int, ny: int, channels: int):
    off = np.load(cache / name / "off.npy")
    arr = np.load(cache / name / f"{key}.npy", mmap_mode="r")
    prev = T.ref_index(off, REF_LAG)
    return off, [T.tiles(arr[i], arr[prev[i]], nx, ny, channels) for i in range(len(off))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--channels", type=int, choices=(1, 2), required=True)
    ap.add_argument("--cache", type=Path, required=True, help="training cache (calibration)")
    ap.add_argument("--test-cache", type=Path, required=True)
    ap.add_argument("--calib", type=int, default=600)
    ap.add_argument("--ref-lag", type=int, default=60)
    a = ap.parse_args()
    global REF_LAG
    REF_LAG = a.ref_lag

    import tensorflow as tf
    import torch

    tag = a.weights.stem
    tm = T.build(a.channels, None)
    tm.load_state_dict(torch.load(a.weights, map_location="cpu"))
    tm.eval()
    km = X15.copy_weights(tm, X15.keras_gate(96, 1.0, a.channels))

    # calibration: random tiles from training sequences, every scale, both sides of ignition
    rng = random.Random(18)
    tr_names, _, _ = T.split(a.cache)
    calib = []
    while len(calib) < a.calib:
        n = rng.choice(tr_names)
        key, nx, ny = rng.choice([v for v in SCALES.values() if v[0] != "s12"])
        off, ts = seq_tiles(a.cache, n, key, nx, ny, a.channels)
        t = ts[rng.randrange(len(ts))]
        calib.append(t[rng.randrange(len(t))])
    calib = np.stack(calib).transpose(0, 2, 3, 1)               # NHWC

    # check 1 on a sample of test tiles
    test = (REPO / "experiments" / "xp17_figlib" / "sample.txt").read_text().split()
    test = [s for s in test if (a.test_cache / s / "off.npy").exists()]
    probe = []
    for n in test[::6]:
        _, ts = seq_tiles(a.test_cache, n, "s6", 6, 4, a.channels)
        probe += [t for f in ts[::10] for t in f]
    probe = np.stack(probe)
    with torch.no_grad():
        ref = torch.sigmoid(tm(torch.from_numpy(probe))).squeeze(1).numpy()
    kf = tf.sigmoid(km.predict(probe.transpose(0, 2, 3, 1), verbose=0)).numpy().squeeze(1)
    d1 = float(np.abs(kf - ref).max())
    print(f"[{tag}] keras float vs torch float on {len(probe)} test tiles: max |diff| {d1:.2e}")
    if d1 > 1e-3:
        raise SystemExit("weight copy is wrong; stopping before quantization")

    conv = tf.lite.TFLiteConverter.from_keras_model(km)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([c[None].astype("float32")] for c in calib)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    blob = conv.convert()
    out = REPO / "weights" / f"{tag}_int8.tflite"
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(blob)
    print(f"[{tag}] wrote {out.name}: {len(blob) / 1024:.0f} KB")

    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    inp, outp = it.get_input_details()[0], it.get_output_details()[0]
    (is_, iz), (os_, oz) = inp["quantization"], outp["quantization"]

    def q8(x_nhwc):
        res = []
        for f in x_nhwc:
            v = np.clip(np.round(f / is_ + iz), -128, 127).astype(np.int8)[None]
            it.set_tensor(inp["index"], v)
            it.invoke()
            lg = (it.get_tensor(outp["index"]).astype("float32") - oz) * os_
            res.append(float(1 / (1 + np.exp(-lg.squeeze()))))
        return np.array(res)

    q = q8(probe.transpose(0, 2, 3, 1))
    print(f"[{tag}] int8 vs float: max |diff| {np.abs(q - ref).max():.4f}, mean {np.abs(q - ref).mean():.4f}")

    scores = {"model": out.name, "channels": a.channels, "precision": "int8",
              "input_quant": [float(is_), int(iz)], "output_quant": [float(os_), int(oz)],
              "scales": {k: [nx, ny] for k, (_, nx, ny) in SCALES.items()}, "sequences": {}}
    for k, n in enumerate(test, 1):
        frames = {}
        for scale, (key, nx, ny) in SCALES.items():
            off, ts = seq_tiles(a.test_cache, n, key, nx, ny, a.channels)
            for o, t in zip(off, ts):
                frames.setdefault(int(o), {})[scale] = [round(float(v), 5) for v in q8(t.transpose(0, 2, 3, 1))]
        scores["sequences"][n] = {"frames": frames}
        print(f"[{tag}] int8 scoring {k}/{len(test)}", flush=True)
    dst = REPO / "results" / "raw" / f"{tag}_int8_scores.json"
    dst.write_text(json.dumps(scores, separators=(",", ":")))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
