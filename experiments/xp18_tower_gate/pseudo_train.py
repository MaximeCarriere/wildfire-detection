#!/usr/bin/env python3
"""XP18e: self-labelling on FIgLib. Let the gate find the plume, then learn from it.

XP18d's gate responds to smoke as a plume grows but has seen only 744 boxed
frames, which look unlike young FIgLib plumes. FIgLib has 258 training fires
with time labels; the missing piece is *where*. Each round:

  1. score every tile of every training fire at 6x4 and 12x8, from -28 min to +40 min;
  2. in each fire, keep tiles that are
       new         below LO in every smoke-free frame (-28..-3 min), so not a
                   roof or a sky patch that always fires (the node's habituated rule),
       confident   at or above HI in at least PERSIST of the frames from +10 to +40 min,
     and take the best one per fire and scale (by its median score after +10 min);
  3. its crops from +5 min on are positives (grid-shifted by up to 24 px);
     smoke-free tiles of the same fires, the hardest first, are negatives;
     the boxed crops stay in as positives;
  4. fine-tune, pick by validation frame AUC, repeat.

A mosaic of the chosen tiles is written each round to check by eye that they
are smoke. The test fires are not touched until the end.

    python pseudo_train.py --cache ../../data/xp18_cache --voc <aiformankind_v1> --init ../../weights/xp18d_hardneg.pt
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

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


T = _load("xp18_train", HERE / "train.py")
B = _load("xp18_box", HERE / "box_train.py")
H = _load("xp18_hardneg", HERE / "hardneg_train.py")
GRID = {"s6": (6, 4), "s12": (12, 8)}
LO, HI, PERSIST = 0.5, 0.8, 0.6


@torch.no_grad()
def tile_scores(model, a, idx, nx, ny, dev):
    """(len(idx), nx*ny) sigmoid scores."""
    out = []
    for k in range(0, len(idx), 4):
        x = np.stack([np.asarray(a[i]).reshape(ny, 96, nx, 96).transpose(0, 2, 1, 3).reshape(-1, 96, 96)
                      for i in idx[k:k + 4]])
        xt = torch.from_numpy(x.astype(np.float32)[:, :, None] / 255).reshape(-1, 1, 96, 96).to(dev)
        out.append(torch.sigmoid(model(xt)).reshape(len(x), -1).cpu().numpy())
    return np.concatenate(out)


def crop(a_frame, tile, nx, dx, dy):
    """The 96x96 crop of `tile`, shifted by (dx, dy), clamped inside the frame."""
    h, w = a_frame.shape
    j, i = divmod(tile, nx)
    x = int(np.clip(i * 96 + dx, 0, w - 96))
    y = int(np.clip(j * 96 + dy, 0, h - 96))
    return np.array(a_frame[y:y + 96, x:x + 96])          # a copy: a view would keep the memmap (and its file) open


def pseudo_label(model, cache, names, dev, rng):
    pos, neg, picks = [], [], []
    for n in names:
        off = np.load(cache / n / "off.npy")
        pre = [i for i, o in enumerate(off) if -1680 <= o < -180]
        late = [i for i, o in enumerate(off) if o >= 600]
        after = [i for i, o in enumerate(off) if o >= 300]
        if len(pre) < 5 or len(late) < 5:
            continue
        for key, (nx, ny) in GRID.items():
            a = np.load(cache / n / f"{key}.npy", mmap_mode="r")
            sp, sl = tile_scores(model, a, pre, nx, ny, dev), tile_scores(model, a, late, nx, ny, dev)
            new = sp.max(0) < LO
            conf = (sl >= HI).mean(0) >= PERSIST
            ok = np.where(new & conf)[0]
            if len(ok):
                t = int(ok[np.argmax(np.median(sl[:, ok], 0))])
                picks.append({"seq": n, "scale": key, "tile": t, "median_late": float(np.median(sl[:, t]))})
                for i in after:
                    pos.append(crop(a[i], t, nx, rng.randint(-24, 24), rng.randint(-24, 24)))
            # negatives: the hardest smoke-free tiles of this fire, plus a few random ones
            hard = np.argsort(-sp.max(0))[:4]
            for i in rng.sample(pre, min(6, len(pre))):
                for t in list(hard) + [rng.randrange(nx * ny) for _ in range(2)]:
                    neg.append(crop(a[i], int(t), nx, 0, 0))
    return pos, neg, picks


def mosaic(cache, picks, path, n=48):
    tiles = []
    for p in picks[:n]:
        off = np.load(cache / p["seq"] / "off.npy")
        a = np.load(cache / p["seq"] / f"{p['scale']}.npy", mmap_mode="r")
        nx = GRID[p["scale"]][0]
        i_pre = int(np.argmin(np.abs(off + 300)))
        i_post = int(np.argmin(np.abs(off - 1200)))
        tiles.append(np.hstack([crop(a[i_pre], p["tile"], nx, 0, 0), np.full((96, 2), 255, np.uint8),
                                crop(a[i_post], p["tile"], nx, 0, 0)]))
    if not tiles:
        return
    cols = 6
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack([np.pad(t, 3, constant_values=128) for t in tiles[r:r + cols]]) for r in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--voc", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--out", type=Path, default=REPO / "weights" / "xp18e_pseudo.pt")
    ap.add_argument("--mosaic-dir", type=Path, default=REPO / "results" / "xp18e")
    a = ap.parse_args()
    rng = random.Random(18)
    torch.manual_seed(18)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.mosaic_dir.mkdir(parents=True, exist_ok=True)

    tr_names, va_names, _ = T.split(a.cache)
    box_pos, box_neg = B.crops(B.load_voc(a.voc), rng)
    va = T.Seqs(a.cache, va_names, ("s6", "s12"))
    model = T.build(1, None)
    model.load_state_dict(torch.load(a.init, map_location="cpu"))
    model.to(dev)
    v = T.validate(model, va, 1, dev, ("s6", "s12"))
    print(f"start ({a.init.name}): val frame AUC 6x4 {v['s6']:.3f}  12x8 {v['s12']:.3f}", flush=True)
    history, best = [{"round": 0, "val": v}], ((v["s6"] + v["s12"]) / 2, 0)
    torch.save(model.state_dict(), a.out)

    for r in range(1, a.rounds + 1):
        pos, neg, picks = pseudo_label(model, a.cache, tr_names, dev, rng)
        fires = len({p["seq"] for p in picks})
        mosaic(a.cache, sorted(picks, key=lambda p: -p["median_late"]), a.mosaic_dir / f"round{r}.png")
        print(f"round {r}: plume tile found in {fires}/{len(tr_names)} training fires "
              f"({len(picks)} fire-scales); {len(pos)} pseudo-positive crops, {len(neg)} negatives", flush=True)
        P = np.concatenate([np.stack(pos), np.stack(box_pos)]) if pos else np.stack(box_pos)
        N = np.concatenate([np.stack(neg), np.stack(box_neg)])
        H.train(model, P, N, dev, a.epochs, rng)
        v = T.validate(model, va, 1, dev, ("s6", "s12"))
        mean = (v["s6"] + v["s12"]) / 2
        mark = ""
        if mean > best[0]:
            best = (mean, r)
            torch.save(model.state_dict(), a.out)
            mark = "  *saved"
        history.append({"round": r, "fires_labelled": fires, "pseudo_pos": len(pos), "neg": len(neg), "val": v})
        print(f"round {r}: val frame AUC 6x4 {v['s6']:.3f}  12x8 {v['s12']:.3f}{mark}", flush=True)
        (a.mosaic_dir / f"round{r}_picks.json").write_text(json.dumps(picks, indent=0))
    (REPO / "results" / "raw" / "xp18e_pseudo_train.json").write_text(
        json.dumps({"best_round": best[1], "LO": LO, "HI": HI, "PERSIST": PERSIST, "history": history}, indent=1))
    print(f"best round {best[1]} -> {a.out}")


if __name__ == "__main__":
    main()
