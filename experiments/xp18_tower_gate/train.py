#!/usr/bin/env python3
"""XP18: retrain the camera gate on lookout-tower footage (FIgLib), without boxes.

XP17 found the xp15 gate blind on tower footage (frame AUC ~0.5): it learned
D-Fire, whose smoke is close and large and whose negatives are not sky. FIgLib
labels time, not position: frames before the first visible plume are
smoke-free, frames after it hold smoke somewhere. That is a multiple-instance
problem, and the frame is the bag:

  * every tile of a pre-ignition frame is a negative (sky, haze, cloud, ridge:
    exactly what the gate never saw);
  * a post-ignition frame (from +1 min) must have at least one tile that fires:
    the loss is on the highest tile's logit.

Same network as xp15 (so it ports the same way), fine-tuned from the deployed
D-Fire weights. --channels 2 adds a second input plane, the tile's change since
the frame one minute earlier (128 + cur - prev): smoke appears and grows; most
of what fooled XP17 does not change on that timescale.

Splits, by fire date so one fire seen from two cameras never straddles them:
  test   XP17's 60 sequences (experiments/xp17_figlib/sample.txt), and every
         training sequence sharing a date with one of them is dropped
  val    ~12% of the remaining dates, for picking the epoch
  train  the rest

    python train.py --cache ../../data/xp18_cache --channels 1 --init ~/jetson-fire-watch/weights/gate_96px_w1.0.pt
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("xp15", REPO / "experiments" / "xp15_esp32_gate" / "train_gate.py")
xp15 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xp15)

GRID = {"s1": (1, 1), "s3": (3, 2), "s6": (6, 4), "s12": (12, 8)}
POS_FROM = 60          # s after the first visible plume: positive bags (--pos-from)
REF_LAG = 60           # s between a frame and the one its change plane compares with (--ref-lag)
VAL_FRAC = 0.12


def build(channels: int, init: Path | None) -> nn.Module:
    m = xp15.build_model(96, 1.0)
    if init:
        sd = torch.load(init, map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:     # xp15 saves {state_dict, res, width}
            assert sd.get("res", 96) == 96 and float(sd.get("width", 1.0)) == 1.0, sd.keys()
            sd = sd["state_dict"]
        m.load_state_dict(sd)
    if channels == 2:
        old = m[0][0]
        new = nn.Conv2d(2, old.out_channels, 3, old.stride, 1, bias=False)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :1] = old.weight      # the change plane starts silent
        m[0][0] = new
    return m


def split(cache: Path, seed: int = 18):
    test = set((REPO / "experiments" / "xp17_figlib" / "sample.txt").read_text().split())
    test_dates = {s[:8] for s in test}
    seqs = sorted(d.name for d in cache.iterdir() if (d / "off.npy").exists())
    seqs = [s for s in seqs if s not in test and s[:8] not in test_dates]
    dates = sorted({s[:8] for s in seqs})
    rng = random.Random(seed)
    val_dates = set(rng.sample(dates, max(1, round(len(dates) * VAL_FRAC))))
    return ([s for s in seqs if s[:8] not in val_dates],
            [s for s in seqs if s[:8] in val_dates], len(test_dates))


class Seqs:
    """Memory-mapped frames of every sequence, plus the index of each frame's predecessor."""

    def __init__(self, cache: Path, names: list[str], scales=("s1", "s3", "s6"),
                 pos_from: int = POS_FROM, ref_lag: int = REF_LAG):
        self.names, self.off, self.arr, self.prev = names, {}, {}, {}
        for n in names:
            off = np.load(cache / n / "off.npy")
            self.off[n] = off
            self.arr[n] = {k: np.load(cache / n / f"{k}.npy", mmap_mode="r") for k in scales}
            self.prev[n] = ref_index(off, ref_lag)
        self.neg = [(n, i) for n in names for i, o in enumerate(self.off[n]) if o < 0]
        self.pos = [(n, i) for n in names for i, o in enumerate(self.off[n]) if o >= pos_from]


def ref_index(off: np.ndarray, lag: int) -> np.ndarray:
    """Index of the frame ~lag s earlier (within 30 s), else the frame itself (change = 0)."""
    ref = np.arange(len(off))
    for i, o in enumerate(off):
        d = np.abs(off - (o - lag))
        j = int(np.argmin(d))
        if d[j] <= 30 and j != i:
            ref[i] = j
    return ref


def tiles(cur: np.ndarray, prev: np.ndarray, nx: int, ny: int, channels: int,
          dx: int = 0, dy: int = 0) -> np.ndarray:
    """(nx*ny, channels, 96, 96) float32 in [0,1], from one cached frame (and its predecessor).
    dx, dy shift the grid (augmentation): the frame is reflect-padded by 48 px."""
    def cut(im):
        if dx or dy:
            im = np.pad(im, 48, mode="reflect")[dy:dy + 96 * ny, dx:dx + 96 * nx]
        return im.reshape(ny, 96, nx, 96).transpose(0, 2, 1, 3).reshape(ny * nx, 96, 96)
    c = cut(np.asarray(cur)).astype(np.float32)
    if channels == 1:
        return (c / 255.0)[:, None]
    p = cut(np.asarray(prev)).astype(np.float32)
    d = np.clip(128.0 + c - p, 0, 255)
    return np.stack([c, d], 1) / 255.0


def batch(ds: Seqs, items, scale: str, channels: int, aug: bool):
    nx, ny = GRID[scale]
    xs = []
    for n, i in items:
        a = ds.arr[n][scale]
        cur, prev = a[i], a[ds.prev[n][i]]
        if aug:
            dx, dy = (random.randint(0, 96), random.randint(0, 96)) if scale != "s1" else (0, 0)
            t = tiles(cur, prev, nx, ny, channels, dx, dy)
            if random.random() < 0.5:
                t = t[:, :, :, ::-1]
            g, b = random.uniform(0.75, 1.3), random.uniform(-0.12, 0.12)
            t[:, 0] = np.clip(t[:, 0] * g + b, 0, 1)        # brightness/contrast on the image plane
            if channels == 2:
                t[:, 1] = np.clip(0.5 + (t[:, 1] - 0.5) * g, 0, 1)
        else:
            t = tiles(cur, prev, nx, ny, channels)
        xs.append(np.ascontiguousarray(t))
    return torch.from_numpy(np.stack(xs))                    # (B, T, C, 96, 96)


def max_tile_logits(model, x, dev):
    b, t = x.shape[:2]
    lg = model(x.reshape(b * t, *x.shape[2:]).to(dev, non_blocking=True)).reshape(b, t)
    return lg


def auc(neg, pos) -> float:
    neg, pos = np.sort(np.asarray(neg, float)), np.asarray(pos, float)
    lo = np.searchsorted(neg, pos, "left")
    hi = np.searchsorted(neg, pos, "right")
    return float(((lo + hi) / 2).sum() / (len(neg) * len(pos)))


@torch.no_grad()
def validate(model, ds: Seqs, channels: int, dev, scales=("s3", "s6")) -> dict:
    """XP17's separability, per scale: highest tile, smoke-free -28..0 min vs >= +10 min."""
    model.eval()
    out = {}
    for scale in scales:
        neg, pos = [], []
        for n in ds.names:
            off = ds.off[n]
            idx = [i for i, o in enumerate(off) if -28 * 60 <= o < 0 or o >= 600]
            for k in range(0, len(idx), 4):
                chunk = idx[k:k + 4]
                lg = max_tile_logits(model, batch(ds, [(n, i) for i in chunk], scale, channels, False), dev)
                for i, v in zip(chunk, lg.max(1).values.cpu().numpy()):
                    (neg if off[i] < 0 else pos).append(float(v))
        out[scale] = auc(neg, pos)
    model.train()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--channels", type=int, choices=(1, 2), default=1)
    ap.add_argument("--init", type=Path)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--steps", type=int, default=150, help="batches per epoch")
    ap.add_argument("--bags", type=int, default=16, help="frames per batch, half smoke-free, half smoke")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", type=Path, default=REPO / "weights")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--pos-from", type=int, default=POS_FROM, help="s after ignition where smoke bags start")
    ap.add_argument("--ref-lag", type=int, default=REF_LAG, help="s back for the change plane")
    ap.add_argument("--scales", default="s1:0.15,s3:0.35,s6:0.5", help="training scales and their weights")
    a = ap.parse_args()
    tag = a.tag or f"xp18_c{a.channels}"
    random.seed(18); np.random.seed(18); torch.manual_seed(18)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_names, va_names, n_test_dates = split(a.cache)
    mix = {k: float(w) for k, w in (x.split(":") for x in a.scales.split(","))}
    vscales = tuple(k for k in mix if k != "s1")
    tr = Seqs(a.cache, tr_names, tuple(mix), a.pos_from, a.ref_lag)
    va = Seqs(a.cache, va_names, vscales, a.pos_from, a.ref_lag)
    print(f"[{tag}] train {len(tr_names)} seqs ({len(tr.neg)} smoke-free / {len(tr.pos)} smoke frames), "
          f"val {len(va_names)} seqs; {n_test_dates} test dates excluded", flush=True)

    model = build(a.channels, a.init).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * a.steps, pct_start=0.15)
    v0 = validate(model, va, a.channels, dev, vscales)
    print(f"[{tag}] epoch 0 (init) val AUC " + "  ".join(f"{k} {v:.3f}" for k, v in v0.items()), flush=True)
    history, best = [{"epoch": 0, "val": v0}], (-1.0, None)
    half = a.bags // 2
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        tot = 0.0
        for _ in range(a.steps):
            scale = random.choices(list(mix), list(mix.values()))[0]
            items = random.sample(tr.neg, half) + random.sample(tr.pos, half)
            lg = max_tile_logits(model, batch(tr, items, scale, a.channels, True), dev)
            neg_l, pos_l = lg[:half], lg[half:]
            # every tile of a smoke-free frame is a negative; a smoke frame needs one hot tile
            loss_neg = F.binary_cross_entropy_with_logits(neg_l, torch.zeros_like(neg_l))
            loss_neg_hard = F.binary_cross_entropy_with_logits(neg_l.max(1).values, torch.zeros(half, device=dev))
            loss_pos = F.binary_cross_entropy_with_logits(pos_l.max(1).values, torch.ones(half, device=dev))
            loss = loss_pos + 0.5 * (loss_neg + loss_neg_hard)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        v = validate(model, va, a.channels, dev, vscales)
        history.append({"epoch": ep, "loss": tot / a.steps, "val": v})
        score = sum(v.values()) / len(v)
        mark = ""
        if score > best[0]:
            best = (score, ep)
            a.out.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), a.out / f"{tag}.pt")
            mark = "  *saved"
        print(f"[{tag}] epoch {ep} loss {tot / a.steps:.4f} val AUC "
              + "  ".join(f"{k} {x:.3f}" for k, x in v.items()) + f"  ({time.time() - t0:.0f} s){mark}", flush=True)
    (REPO / "results" / "raw").mkdir(parents=True, exist_ok=True)
    (REPO / "results" / "raw" / f"{tag}_train.json").write_text(json.dumps({
        "channels": a.channels, "init": str(a.init), "train_seqs": tr_names, "val_seqs": va_names,
        "best_epoch": best[1], "history": history, "args": {k: str(v) for k, v in vars(a).items()}}, indent=1))
    print(f"[{tag}] best epoch {best[1]} (mean val AUC {best[0]:.3f}) -> {a.out / (tag + '.pt')}")


if __name__ == "__main__":
    main()
