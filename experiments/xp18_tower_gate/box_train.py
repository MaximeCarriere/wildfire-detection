#!/usr/bin/env python3
"""XP18b: is the time-only label the problem? Train the gate where the smoke is known.

AI For Mankind's HPWREN smoke set v1.0 (744 HPWREN frames, 640x480, smoke
boxes in Pascal VOC; CC BY-NC-SA 4.0, credit AI For Mankind and HPWREN). A
640-wide frame of a 3072-wide HPWREN camera puts a 96x96 crop at about the
field of view of a 6x4 tile, so this is the scale the MIL rounds failed at.

  positives  96x96 crops whose centre region holds a box centre (jittered)
  negatives  crops of the same frames that touch no box, plus pre-ignition
             tiles of FIgLib training sequences (sky, haze, ridges)

Fine-tuned from the xp15 weights, plain BCE. Scored with evaluate.py on XP17's
test sequences. The set dates from October 2019 and its file names do not say
which fire a frame shows, so test fires before 2020 may overlap it: results
are reported for all test fires and for the 2020+ ones separately.

    python box_train.py --voc <dir with images/ and xmls/> --cache ../../data/xp18_cache --init <gate_96px_w1.0.pt>
"""
from __future__ import annotations

import argparse
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import importlib.util

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("xp18_train", HERE / "train.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)


def load_voc(root: Path):
    out = []
    for x in sorted((root / "xmls").glob("*.xml")):
        r = ET.parse(x).getroot()
        im = cv2.imread(str(root / "images" / r.findtext("filename")), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        boxes = [tuple(int(float(o.find("bndbox").findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))
                 for o in r.iter("object") if o.findtext("name") == "smoke"]
        if boxes:
            out.append((im, boxes))
    return out


def crops(frames, rng, n_pos_per_box=6, n_neg_per_frame=6):
    pos, neg = [], []
    for im, boxes in frames:
        h, w = im.shape
        for (x0, y0, x1, y1) in boxes:
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            for _ in range(n_pos_per_box):
                x = int(np.clip(cx - 48 + rng.randint(-24, 24), 0, w - 96))
                y = int(np.clip(cy - 48 + rng.randint(-24, 24), 0, h - 96))
                pos.append(im[y:y + 96, x:x + 96])
        got = 0
        for _ in range(60):                    # crops of the same frame that touch no box
            if got == n_neg_per_frame:
                break
            x, y = rng.randint(0, w - 96), rng.randint(0, h - 96)
            if any(not (x + 96 < b[0] or x > b[2] or y + 96 < b[1] or y > b[3]) for b in boxes):
                continue
            neg.append(im[y:y + 96, x:x + 96])
            got += 1
    return pos, neg


def figlib_negatives(cache: Path, names, rng, n):
    out, opened = [], {}
    while len(out) < n:
        nm = rng.choice(names)
        if nm not in opened:                   # one memmap per sequence: each holds a file open
            off = np.load(cache / nm / "off.npy")
            opened[nm] = ([i for i, o in enumerate(off) if o < 0], np.load(cache / nm / "s6.npy", mmap_mode="r"))
        idx, a = opened[nm]
        f = np.asarray(a[rng.choice(idx)])
        j, i = rng.randrange(4), rng.randrange(6)
        out.append(f[j * 96:(j + 1) * 96, i * 96:(i + 1) * 96])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--out", type=Path, default=HERE.parents[1] / "weights" / "xp18b_box.pt")
    a = ap.parse_args()
    rng = random.Random(18)
    torch.manual_seed(18)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    frames = load_voc(a.voc)
    rng.shuffle(frames)
    k = len(frames) // 5                       # 20% of frames held out (frames of one fire may straddle)
    va_f, tr_f = frames[:k], frames[k:]
    tr_pos, tr_neg = crops(tr_f, rng)
    va_pos, va_neg = crops(va_f, rng)
    tr_names, va_names, _ = T.split(a.cache)
    tr_neg += figlib_negatives(a.cache, tr_names, rng, len(tr_pos))
    va_neg += figlib_negatives(a.cache, va_names, rng, len(va_pos))
    print(f"{len(frames)} boxed frames; train {len(tr_pos)} smoke / {len(tr_neg)} other crops, "
          f"val {len(va_pos)} / {len(va_neg)}", flush=True)

    def tensor(lst):
        return torch.from_numpy(np.stack(lst).astype(np.float32)[:, None] / 255.0)

    xtr = torch.cat([tensor(tr_pos), tensor(tr_neg)])
    ytr = torch.cat([torch.ones(len(tr_pos)), torch.zeros(len(tr_neg))])
    xva = torch.cat([tensor(va_pos), tensor(va_neg)])
    yva = np.r_[np.ones(len(va_pos)), np.zeros(len(va_neg))]

    model = T.build(1, a.init).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    best = -1
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            x = xtr[b].clone()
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
            p = torch.cat([model(xva[i:i + 256].to(dev)).squeeze(1).cpu() for i in range(0, len(xva), 256)]).numpy()
        auc = T.auc(p[yva == 0], p[yva == 1])
        mark = ""
        if auc > best:
            best = auc
            a.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), a.out)
            mark = "  *saved"
        print(f"epoch {ep} loss {loss.item():.3f}  val crop AUC {auc:.3f}{mark}", flush=True)


if __name__ == "__main__":
    main()
