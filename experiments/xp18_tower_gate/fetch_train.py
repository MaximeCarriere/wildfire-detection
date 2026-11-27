#!/usr/bin/env python3
"""Fetch every FIgLib sequence that is not in XP17's test sample, for training XP18.

XP17's 60 sequences (experiments/xp17_figlib/sample.txt) stay test-only. The
training list is frozen in train.txt on first run, so the split is the same
on any machine even as HPWREN publishes more sequences.

    python fetch_train.py            # ~400 sequences, ~28 GB, 4 at a time
"""
from __future__ import annotations

import argparse
import importlib.util
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
XP17 = HERE.parent / "xp17_figlib"
_spec = importlib.util.spec_from_file_location("xp17_fetch", XP17 / "fetch.py")
fetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    test = set((XP17 / "sample.txt").read_text().split())
    frozen = HERE / "train.txt"
    if frozen.exists():
        train = frozen.read_text().split()
    else:
        train = [n for n in fetch.listing() if n not in test]
        frozen.write_text("\n".join(train) + "\n")
    assert not test & set(train), "train/test overlap"
    print(f"{len(train)} training sequences ({len(test)} held out for test)", flush=True)
    done = failed = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(fetch.download, n): n for n in train}
        for f in as_completed(futs):
            try:
                k = f.result()
                done += 1
                print(f"[{done + failed}/{len(train)}] {futs[f]}: {k} frames", flush=True)
            except Exception as e:  # keep going; a rerun retries what failed
                failed += 1
                print(f"[{done + failed}/{len(train)}] {futs[f]}: FAILED {e}", flush=True)
    print(f"done: {done} ok, {failed} failed")


if __name__ == "__main__":
    main()
