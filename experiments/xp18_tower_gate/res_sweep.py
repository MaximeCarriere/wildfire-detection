#!/usr/bin/env python3
"""XP18c: how many pixels does a plume need before the 96x96 gate sees it?

The AI For Mankind HPWREN smoke set (640x480, boxed) is shrunk step by step.
At each scale the gate is fine-tuned from xp15 and scored on held-out frames,
and detection is broken down by how wide the plume is *in pixels at that
scale*. The answer is a curve, recall against plume width, which turns into a
range for any lens: a plume W metres wide at D km covers
W / (D * 1000) * (180/pi) * px_per_degree pixels.

Held-out frames are split by **scene** (5-fold cross-validation over scenes), not by frame: the set's file names do
not say which fire a frame is from, so frames are grouped by a 16x12
thumbnail of the scene (same camera, same view = same group) and whole groups
go to train or test. This is what made XP18b's 0.99 crop AUC optimistic.

    python res_sweep.py --voc <dir with images/ and xmls/> --init <gate_96px_w1.0.pt>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


T = _load("xp18_train", HERE / "train.py")
B = _load("xp18_box", HERE / "box_train.py")

SCALES = (1.0, 0.75, 0.5, 0.375, 0.25, 0.2)   # 640, 480, 320, 240, 160, 128 px wide (96 px tall: one crop)
WIDTH_BINS = (0, 4, 8, 12, 16, 24, 32, 48, 1e9)    # plume width in pixels at that scale
FPR = 0.05


def scene_groups(frames, thresh: float = 12.0):
    """Union frames whose 16x12 thumbnails differ by < thresh (mean abs grey level)."""
    th = [cv2.resize(im, (16, 12), interpolation=cv2.INTER_AREA).astype(np.float32) for im, _ in frames]
    parent = list(range(len(th)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(th)):
        for j in range(i + 1, len(th)):
            if np.abs(th[i] - th[j]).mean() < thresh:
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(th))]


def crops_at(frames, rng, n_pos=6, n_neg=8):
    """(crop, label, plume width px) at the frames' current scale."""
    out = []
    for im, boxes in frames:
        h, w = im.shape
        if h < 96 or w < 96:
            continue
        for (x0, y0, x1, y1) in boxes:
            cx, cy, bw = (x0 + x1) // 2, (y0 + y1) // 2, x1 - x0
            for _ in range(n_pos):
                x = int(np.clip(cx - 48 + rng.randint(-24, 24), 0, w - 96))
                y = int(np.clip(cy - 48 + rng.randint(-24, 24), 0, h - 96))
                out.append((im[y:y + 96, x:x + 96], 1, bw))
        got = 0
        for _ in range(80):
            if got == n_neg:
                break
            x, y = rng.randint(0, w - 96), rng.randint(0, h - 96)
            if any(not (x + 96 < b[0] or x > b[2] or y + 96 < b[1] or y > b[3]) for b in boxes):
                continue
            out.append((im[y:y + 96, x:x + 96], 0, 0))
            got += 1
    return out


def scaled(frames, s):
    if s == 1.0:
        return frames
    res = []
    for im, boxes in frames:
        h, w = im.shape
        im2 = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        res.append((im2, [tuple(round(v * s) for v in b) for b in boxes]))
    return res


def run(frames_tr, frames_te, s, init, dev, epochs, seed=18):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    tr = crops_at(scaled(frames_tr, s), rng)
    te = crops_at(scaled(frames_te, s), rng)
    xtr = torch.from_numpy(np.stack([c for c, _, _ in tr]).astype(np.float32)[:, None] / 255)
    ytr = torch.tensor([float(l) for _, l, _ in tr])
    xte = torch.from_numpy(np.stack([c for c, _, _ in te]).astype(np.float32)[:, None] / 255)
    yte = np.array([l for _, l, _ in te])
    wte = np.array([bw for _, _, bw in te])
    model = T.build(1, init).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            x = xtr[b]
            if rng.random() < 0.5:
                x = x.flip(3)
            g = torch.empty(len(b), 1, 1, 1).uniform_(0.75, 1.3)
            x = (x * g + torch.empty(len(b), 1, 1, 1).uniform_(-0.1, 0.1)).clamp(0, 1)
            loss = F.binary_cross_entropy_with_logits(model(x.to(dev)).squeeze(1), ytr[b].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        p = torch.cat([model(xte[i:i + 256].to(dev)).squeeze(1).cpu() for i in range(0, len(xte), 256)]).numpy()
    neg, pos = p[yte == 0], p[yte == 1]
    if len(neg) < 20 or len(pos) < 20:          # frames too small for clean negative crops in this fold
        return None
    thr = float(np.quantile(neg, 1 - FPR))
    bins = []
    for lo, hi in zip(WIDTH_BINS, WIDTH_BINS[1:]):
        m = (yte == 1) & (wte >= lo) & (wte < hi)
        if m.sum():
            bins.append({"width_px": [lo, hi if hi < 1e9 else None], "n": int(m.sum()),
                         "recall": round(float((p[m] > thr).mean()), 3)})
    return {"scale": s, "frame_width_px": round(640 * s), "auc": round(T.auc(neg, pos), 3),
            "recall_at_5pct_fpr": round(float((pos > thr).mean()), 3),
            "n_test_pos": int(len(pos)), "n_test_neg": int(len(neg)), "by_width": bins}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    frames = B.load_voc(a.voc)
    groups = scene_groups(frames)
    # whole scenes into folds, largest first, each to the fold with the fewest frames
    sizes = {g: groups.count(g) for g in set(groups)}
    fold_of, load = {}, [0] * a.folds
    for g in sorted(sizes, key=lambda g: (-sizes[g], g)):
        k = load.index(min(load))
        fold_of[g] = k
        load[k] += sizes[g]
    print(f"{len(frames)} frames in {len(sizes)} scenes; {a.folds} folds of {load} frames", flush=True)

    results = []
    for s in SCALES:
        per = []
        for k in range(a.folds):
            tr = [f for f, g in zip(frames, groups) if fold_of[g] != k]
            te = [f for f, g in zip(frames, groups) if fold_of[g] == k]
            per.append(run(tr, te, s, a.init, dev, a.epochs, seed=18 + k))
        per = [r for r in per if r]
        aucs = [r["auc"] for r in per]
        recs = [r["recall_at_5pct_fpr"] for r in per]
        r = {"scale": s, "frame_width_px": round(640 * s), "auc_mean": round(float(np.mean(aucs)), 3),
             "auc_folds": aucs, "recall_mean": round(float(np.mean(recs)), 3), "recall_folds": recs, "folds": per}
        results.append(r)
        print(f"frame {r['frame_width_px']:4d} px wide: crop AUC {r['auc_mean']:.3f} "
              f"(folds {min(aucs):.2f}-{max(aucs):.2f}), recall at 5% FP {r['recall_mean']:.2f} "
              f"(folds {min(recs):.2f}-{max(recs):.2f})", flush=True)
    out = REPO / "results" / "raw" / "xp18c_res_sweep.json"
    out.write_text(json.dumps({"made_by": "experiments/xp18_tower_gate/res_sweep.py", "fpr": FPR,
                               "scenes": len(sizes), "folds": a.folds, "fold_frames": load,
                               "results": results}, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
