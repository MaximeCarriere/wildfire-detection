#!/usr/bin/env python3
"""XP18d: hard-negative mining against the sky.

XP18b's box-trained gate tells smoke crops from sky crops (AUC 0.95 on unseen
scenes, XP18c) but on whole tower scenes some tile of sky, haze or ridge always
outscores a young plume (frame AUC 0.57). That is a false-positive problem,
and the standard fix is to find the tiles the gate gets wrong and train on them:

  round 0  boxes (AI For Mankind v1.0, all 744 frames) + random pre-ignition FIgLib tiles
  round r  score a pool of pre-ignition tiles from the FIgLib *training* split
           (6x4 and 12x8), add the top-scoring ones as negatives, fine-tune

The epoch/round is picked on the validation fires' frame AUC (XP17's measure),
never on test. Pre-ignition frames are assumed smoke-free (FIgLib's 0 is the
first *visible* plume), so a few mined "negatives" may hold smoke nobody
marked; that would hurt, not flatter, the result.

    python hardneg_train.py --voc <aiformankind_v1> --cache ../../data/xp18_cache --init <gate_96px_w1.0.pt>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
from pathlib import Path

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
GRID = {"s6": (6, 4), "s12": (12, 8)}


def pool(cache: Path, names, rng, n_frames: int):
    """Pre-ignition tiles from n_frames random frames per scale: uint8 (N, 96, 96)."""
    out, opened = [], {}
    for key, (nx, ny) in GRID.items():
        for _ in range(n_frames):
            nm = rng.choice(names)
            if (nm, key) not in opened:
                off = np.load(cache / nm / "off.npy")
                opened[(nm, key)] = ([i for i, o in enumerate(off) if o < 0],
                                     np.load(cache / nm / f"{key}.npy", mmap_mode="r"))
            idx, a = opened[(nm, key)]
            if not idx:
                continue
            f = np.asarray(a[rng.choice(idx)])
            out.append(f.reshape(ny, 96, nx, 96).transpose(0, 2, 1, 3).reshape(-1, 96, 96))
    return np.concatenate(out)


@torch.no_grad()
def score(model, x: np.ndarray, dev) -> np.ndarray:
    model.eval()
    res = []
    for i in range(0, len(x), 512):
        b = torch.from_numpy(x[i:i + 512].astype(np.float32)[:, None] / 255).to(dev)
        res.append(model(b).squeeze(1).cpu().numpy())
    return np.concatenate(res)


def train(model, pos, neg, dev, epochs, rng, lr=3e-4):
    x = np.concatenate([pos, neg])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(np.float32)
    # balance: positives are reweighted to carry as much loss as all negatives together
    w = np.where(y == 1, len(neg) / max(len(pos), 1), 1.0).astype(np.float32)
    xt, yt, wt = torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            xb = xt[b].float()[:, None] / 255
            if rng.random() < 0.5:
                xb = xb.flip(3)
            g = torch.empty(len(b), 1, 1, 1).uniform_(0.75, 1.3)
            xb = (xb * g + torch.empty(len(b), 1, 1, 1).uniform_(-0.1, 0.1)).clamp(0, 1)
            loss = (F.binary_cross_entropy_with_logits(model(xb.to(dev)).squeeze(1), yt[b].to(dev),
                                                       reduction="none") * wt[b].to(dev)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--pool-frames", type=int, default=600, help="frames per scale per round")
    ap.add_argument("--keep", type=int, default=3000, help="hard negatives added per round")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=REPO / "weights" / "xp18d_hardneg.pt")
    a = ap.parse_args()
    rng = random.Random(18)
    torch.manual_seed(18)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    frames = B.load_voc(a.voc)
    pos_l, neg_l = B.crops(frames, rng)
    tr_names, va_names, _ = T.split(a.cache)
    pos = np.stack(pos_l)
    neg = np.concatenate([np.stack(neg_l), pool(a.cache, tr_names, rng, 200)])
    va = T.Seqs(a.cache, va_names, ("s6", "s12"))
    print(f"{len(pos)} smoke crops, {len(neg)} starting negatives; val {len(va_names)} fires", flush=True)

    model = T.build(1, a.init).to(dev)
    history, best = [], (-1.0, None)
    for r in range(a.rounds + 1):
        if r:
            cand = pool(a.cache, tr_names, rng, a.pool_frames)
            s = score(model, cand, dev)
            hard = cand[np.argsort(-s)[:a.keep]]
            neg = np.concatenate([neg, hard])
            print(f"round {r}: mined {len(hard)} of {len(cand)} sky/haze tiles "
                  f"(their scores {1 / (1 + np.exp(-s.max())):.3f}..{1 / (1 + np.exp(-np.sort(s)[-a.keep])):.3f}); "
                  f"{len(neg)} negatives", flush=True)
        train(model, pos, neg, dev, a.epochs, rng)
        v = T.validate(model, va, 1, dev, ("s6", "s12"))
        pos_s = score(model, pos[::7], dev)
        history.append({"round": r, "negatives": int(len(neg)), "val": v})
        mean = (v["s6"] + v["s12"]) / 2
        mark = ""
        if mean > best[0]:
            best = (mean, r)
            a.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), a.out)
            mark = "  *saved"
        print(f"round {r}: val frame AUC 6x4 {v['s6']:.3f}  12x8 {v['s12']:.3f}; "
              f"smoke crops still above 0.5: {(pos_s > 0).mean():.2f}{mark}", flush=True)
    (REPO / "results" / "raw" / "xp18d_hardneg_train.json").write_text(
        json.dumps({"best_round": best[1], "history": history, "args": {k: str(v) for k, v in vars(a).items()}}, indent=1))
    print(f"best round {best[1]} -> {a.out}")


if __name__ == "__main__":
    main()
