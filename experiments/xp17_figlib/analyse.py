#!/usr/bin/env python3
"""XP17 analysis: false alarms before ignition, time to detection after.

Frames are one a minute; offset 0 is FIgLib's "first visible plume".
Negative frames (offset < 0) are taken as smoke-free: FIgLib's curation puts
the first visible plume at 0, so a few early frames may already hold smoke
nobody marked; that would count against the gate, not for it.

Two decision rules, both needing 2 consecutive firing frames (one frame a
minute; the XIAO's Layer 1 also wants persistence):
  raw         any tile >= threshold
  habituated  a tile >= threshold that was below it in every frame from
              12 to 3 minutes earlier. A tile that always fires (a white
              roof, sun glint at that hour) is background to that tile. The
              node can do this: it is 96 bytes of state per tile scale.
Both rules are scored only from offset -28 min on, so the habituated rule
has its 10-minute history and both see the same frames.

    python analyse.py            # prints the tables, writes results/raw/xp17_figlib.json
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "results" / "raw" / "xp17_figlib_scores.json"
OUT = REPO / "results" / "raw" / "xp17_figlib.json"
THRESHOLDS = (0.9, 0.97, 0.99, 0.999)
START = -28 * 60          # first scored offset (s)
HIST = (12 * 60, 3 * 60)  # habituation window: 12..3 min before


def firing(frames: dict, scale: str, thr: float, rule: str) -> dict[int, bool]:
    """offset -> does the frame fire (before the 2-consecutive rule)."""
    offs = sorted(frames)
    out = {}
    for o in offs:
        tiles = frames[o][scale]
        hot = [i for i, s in enumerate(tiles) if s >= thr]
        if rule == "habituated" and hot:
            past = [frames[p][scale] for p in offs if o - HIST[0] <= p <= o - HIST[1]]
            hot = [i for i in hot if all(f[i] < thr for f in past)]
        out[o] = bool(hot)
    return out


def persist(fire: dict[int, bool]) -> dict[int, bool]:
    """2 consecutive firing frames (<= 90 s apart); the decision lands on the second."""
    offs = sorted(fire)
    return {b: fire[a] and fire[b] and b - a <= 90 for a, b in zip(offs, offs[1:])}


def score(seqs: dict, scale: str, thr: float, rule: str) -> dict:
    neg_frames = neg_hits = 0
    false_seqs, ttd, n = 0, [], 0
    for s in seqs.values():
        fr = {int(k): v for k, v in s["frames"].items()}
        if not fr or min(fr) > START or max(fr) < 0:
            continue
        n += 1
        dec = persist(firing(fr, scale, thr, rule))
        neg = [o for o in dec if START <= o < 0]
        neg_frames += len(neg)
        hits = [o for o in neg if dec[o]]
        neg_hits += len(hits)
        false_seqs += bool(hits)
        pos = [o for o in sorted(dec) if o >= 0 and dec[o]]
        if pos:
            ttd.append(pos[0] / 60)
    return {
        "sequences": n,
        "false_alarm_rate_per_frame": neg_hits / max(neg_frames, 1),
        "sequences_with_false_alarm": false_seqs,
        "false_alarms_per_hour": neg_hits / max(neg_frames, 1) * 60,
        "detected": len(ttd),
        "detected_10min": sum(t <= 10 for t in ttd),
        "detected_20min": sum(t <= 20 for t in ttd),
        "median_ttd_min": statistics.median(ttd) if ttd else None,
    }


def auc(neg, pos) -> float:
    """P(a smoke frame outscores a smoke-free one), ties half: 0.5 is blind."""
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def separability(seqs: dict, scale: str) -> dict:
    """Frame-level AUC, smoke-free (-28..0 min) against smoke (>= +10 min,
    when the plume has had time to grow), on two scores: the highest tile,
    and the highest tile's rise over its own 3-12 min history (novelty)."""
    neg, pos, nneg, npos = [], [], [], []
    for s in seqs.values():
        fr = {int(k): np.array(v[scale]) for k, v in s["frames"].items()}
        offs = sorted(fr)
        for o in offs:
            past = [fr[p] for p in offs if o - HIST[0] <= p <= o - HIST[1]]
            nov = float((fr[o] - np.max(past, axis=0)).max()) if past else None
            if START <= o < 0:
                neg.append(fr[o].max())
                nneg.append(nov)
            elif o >= 600:
                pos.append(fr[o].max())
                npos.append(nov)
    return {"auc_max_tile": auc(neg, pos),
            "auc_novelty": auc([x for x in nneg if x is not None], [x for x in npos if x is not None]),
            "neg_frames": len(neg), "pos_frames": len(pos)}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RAW, help="tile scores (run.py, or XP18's evaluate.py)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    data = json.loads(a.raw.read_text())
    seqs = data["sequences"]
    res = {}
    print(f"{len(seqs)} FIgLib sequences, frames from -28 to +40 min, 2 consecutive frames to decide")
    print(f"{'scale':6s} {'rule':11s} {'thr':>6s} {'FA/frame':>9s} {'FA seqs':>8s} "
          f"{'found':>6s} {'<=10m':>6s} {'<=20m':>6s} {'median':>7s}")
    for scale in data["scales"]:
        for rule in ("raw", "habituated"):
            for thr in THRESHOLDS:
                r = score(seqs, scale, thr, rule)
                res[f"{scale}/{rule}/{thr}"] = r
                med = "-" if r["median_ttd_min"] is None else f"{r['median_ttd_min']:.0f} min"
                print(f"{scale:6s} {rule:11s} {thr:6.3f} {r['false_alarm_rate_per_frame']:9.3f} "
                      f"{r['sequences_with_false_alarm']:4d}/{r['sequences']:<3d} "
                      f"{r['detected']:3d}/{r['sequences']:<3d}{r['detected_10min']:5d} "
                      f"{r['detected_20min']:6d} {med:>7s}")
    print("\nseparability (frame AUC, smoke-free -28..0 min vs smoke >= +10 min; 0.5 = blind)")
    sep = {}
    for scale in data["scales"]:
        sep[scale] = separability(seqs, scale)
        print(f"{scale:6s} max tile {sep[scale]['auc_max_tile']:.3f}   novelty {sep[scale]['auc_novelty']:.3f}")
    a.out.write_text(json.dumps({"made_by": "experiments/xp17_figlib/analyse.py", "raw": a.raw.name,
                               "start_offset_s": START, "excluded": data.get("excluded", []),
                               "separability": sep, "results": res}, indent=1))


if __name__ == "__main__":
    main()
