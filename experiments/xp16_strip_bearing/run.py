#!/usr/bin/env python3
"""XP16 -- can the xp15 gate tell WHERE in the frame, by classifying strips?

The gate answers "is there smoke or fire in this image". Cut the frame into
N vertical strips and classify each: a strip that fires names a sector, so a
classifier becomes a bearing sensor (66 deg lens: +-19 deg whole-frame, +-6 deg
in three strips; wildfire-edge's bearing study puts the cost cliff between
+-10 and +-30). The gate was trained only on whole frames, so this measures
whether that survives.

Model: the int8 flatbuffer embedded in the camera firmware (model_data.h),
i.e. the bytes the XIAO executes, run with LiteRT. Before any strip number is
believed, whole-frame scores are checked against xp15's recorded per-frame
scores and operating point.

Three questions, all on the 4,306-frame D-Fire test split:
  1. frame level: a frame "wakes" if ANY strip scores >= threshold. False
     wakes and recall by plume size, against whole-frame at matched false-wake
     rate (strips get three chances to false-alarm, so the threshold must move).
  2. bearing: for woken positive frames, does the best-scoring strip overlap a
     labelled box? That is the claim a bearing makes.
  3. the same, for frames whose ONLY boxes are small -- the early-warning case.

    python run.py --model ../../../wildfire-edge/camera-node/firmware/camera_node/model_data.h
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
SMALL, TINY = 0.01, 0.001          # lib/data.py SMALL/TINY_PLUME_AREA_FRAC


def load_model_bytes(header: Path) -> bytes:
    text = header.read_text()
    body = text[text.index("g_model[]"):text.index("};", text.index("g_model[]"))]
    data = bytes(int(h, 16) for h in re.findall(r"0x([0-9a-fA-F]{2})", body))
    n = int(re.search(r"g_model_len\s*=\s*(\d+)", text).group(1))
    assert len(data) == n, f"header says {n} bytes, parsed {len(data)}"
    return data


class Gate:
    def __init__(self, model: bytes):
        from ai_edge_litert.interpreter import Interpreter
        self.it = Interpreter(model_content=model)
        self.it.allocate_tensors()
        self.i = self.it.get_input_details()[0]
        self.o = self.it.get_output_details()[0]
        self.si, self.zi = self.i["quantization"]
        self.so, self.zo = self.o["quantization"]

    def __call__(self, img96: np.ndarray) -> float:
        # identical arithmetic to the firmware: px/255, quantize, round half even (lrintf)
        q = np.rint((img96.astype(np.float32) / 255.0) / self.si) + self.zi
        x = np.clip(q, -128, 127).astype(np.int8).reshape(self.i["shape"])
        self.it.set_tensor(self.i["index"], x)
        self.it.invoke()
        logit = (int(self.it.get_tensor(self.o["index"]).ravel()[0]) - self.zo) * self.so
        return float(1.0 / (1.0 + np.exp(-logit)))


def boxes_of(label: Path):
    out = []
    if label.exists():
        for ln in label.read_text().split("\n"):
            p = ln.split()
            if len(p) == 5:
                _, cx, cy, w, h = map(float, p)
                out.append((cx - w / 2, cx + w / 2, w * h))
    return out


def rates(scores, pos, small_mask, tiny_mask, thr):
    woke = scores >= thr
    neg = ~pos
    return {"threshold": round(float(thr), 4),
            "false_wake": float(woke[neg].mean()),
            "recall_all": float(woke[pos].mean()),
            "recall_small": float(woke[small_mask].mean()),
            "recall_tiny": float(woke[tiny_mask].mean())}


def thr_for_false_wake(scores, pos, target):
    neg = np.sort(scores[~pos])
    k = int(np.floor((1 - target) * len(neg)))
    return float(neg[min(k, len(neg) - 1)]) + 1e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--strips", type=int, default=3)
    ap.add_argument("--out", default=str(REPO / "results/raw/xp16_strip_bearing.json"))
    a = ap.parse_args()

    gate = Gate(load_model_bytes(Path(a.model)))
    rels = (REPO / "data/splits/test.txt").read_text().split()
    ref = json.loads((REPO / "results/raw/xp15_gate_96px_w1.0_int8_full.json").read_text())
    ref_scores = np.array(ref["per_frame"]["score"])
    assert len(ref_scores) == len(rels)

    N = a.strips
    whole, strip = np.zeros(len(rels)), np.zeros((len(rels), N))
    pos = np.zeros(len(rels), bool); small = np.zeros(len(rels), bool)
    tiny = np.zeros(len(rels), bool); only_small = np.zeros(len(rels), bool)
    strip_has_box = np.zeros((len(rels), N), bool)
    t0 = time.time()
    for k, rel in enumerate(rels):
        p = REPO / "data" / rel
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        whole[k] = gate(cv2.resize(im, (96, 96), interpolation=cv2.INTER_AREA))
        W = im.shape[1]
        for i in range(N):
            x0, x1 = (W * i) // N, (W * (i + 1)) // N     # firmware frame_strip()
            strip[k, i] = gate(cv2.resize(im[:, x0:x1], (96, 96), interpolation=cv2.INTER_AREA))
        lab = p.parent.parent / "labels" / (p.stem + ".txt")
        bx = boxes_of(lab)
        pos[k] = bool(bx)
        small[k] = any(ar < SMALL for _, _, ar in bx)
        tiny[k] = any(ar < TINY for _, _, ar in bx)
        only_small[k] = bool(bx) and all(ar < SMALL for _, _, ar in bx)
        for lo, hi, _ in bx:
            for i in range(N):
                if lo < (i + 1) / N and hi > i / N:
                    strip_has_box[k, i] = True
        if k % 500 == 0:
            print(f"  {k}/{len(rels)}  {time.time() - t0:.0f}s", flush=True)

    # 0. validation against xp15 -- nothing below counts unless this holds
    diff = np.abs(whole - ref_scores)
    dec_flip = int(((whole >= 0.97) != (ref_scores >= 0.97)).sum())
    val = {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
           "decision_flips_at_0.97": dec_flip,
           "whole_at_0.97": rates(whole, pos, small, tiny, 0.97),
           "xp15_recorded": ref["operating_point"]}
    print("\nVALIDATION vs xp15:", json.dumps(val, indent=1))

    anystrip = strip.max(axis=1)
    best = strip.argmax(axis=1)
    res = {"validation": val, "n_frames": len(rels), "strips": N}
    for target in (0.05, 0.10):
        tw, ts = thr_for_false_wake(whole, pos, target), thr_for_false_wake(anystrip, pos, target)
        w, s = rates(whole, pos, small, tiny, tw), rates(anystrip, pos, small, tiny, ts)
        woke_pos = (anystrip >= ts) & pos
        hit = strip_has_box[np.arange(len(rels)), best]
        s["bearing_correct_all"] = float(hit[woke_pos].mean())
        s["bearing_correct_only_small"] = float(hit[woke_pos & only_small].mean())
        s["n_woke_only_small"] = int((woke_pos & only_small).sum())
        w["recall_only_small"] = float((whole >= tw)[only_small].mean())
        s["recall_only_small"] = float((anystrip >= ts)[only_small].mean())
        res[f"matched_false_wake_{int(target*100)}pct"] = {"whole_frame": w, f"{N}_strips": s}
        print(f"\nAT {target:.0%} FALSE WAKES")
        print(f"  whole  thr {w['threshold']:.4f}  recall all {w['recall_all']:.3f} small {w['recall_small']:.3f} "
              f"tiny {w['recall_tiny']:.3f} only-small {w['recall_only_small']:.3f}")
        print(f"  strips thr {s['threshold']:.4f}  recall all {s['recall_all']:.3f} small {s['recall_small']:.3f} "
              f"tiny {s['recall_tiny']:.3f} only-small {s['recall_only_small']:.3f}")
        print(f"  best strip overlaps a box: {s['bearing_correct_all']:.1%} of woken positives, "
              f"{s['bearing_correct_only_small']:.1%} when all boxes are small (n={s['n_woke_only_small']})")
    # chance level for the bearing: fraction of strips that contain a box, on positives
    res["bearing_chance"] = float(strip_has_box[pos].mean())
    print(f"\nchance that a random strip overlaps a box (positives): {res['bearing_chance']:.1%}")
    res["per_frame"] = {"whole": np.round(whole, 5).tolist(), "strips": np.round(strip, 5).tolist()}
    Path(a.out).write_text(json.dumps(res))
    print(f"-> {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    sys.exit(main())
