# XP18 — Retrain the gate on lookout-tower footage

> **Axis:** domain &nbsp;·&nbsp; **Asks:** XP17 found the xp15 gate blind on real tower footage (frame AUC ~0.5). Trained on FIgLib's own scenes, with only time labels, can the same 96×96 network see a distant plume? And does giving it the change since the previous minute help? &nbsp;·&nbsp; **Answer:** no, not at this resolution. Two rounds of training (12 and 6 epochs, 1- and 2-channel, change against 1 or 10 minutes earlier, tiles down to 12×8) never got validation AUC off chance (0.45–0.55). Two model-free checks show why: around ignition, a young plume is rarely the largest change in a 96-pixel tile. Seeing a 10–30 km plume needs more pixels on it (a narrower lens, or native-resolution tiles), not a different 96×96 classifier.

## Decision rule (written before the run)

On XP17's 60 held-out test sequences, with XP17's protocol (`experiments/xp17_figlib/analyse.py`, unchanged):

1. **The gate sees smoke** if the frame AUC (highest tile; smoke-free −28..0 min vs smoke ≥ +10 min) is **≥ 0.80** at 3×2 or 6×4. XP17's control is 0.48–0.51.
2. **It is usable** if there is a threshold where **≤ 10% of test sequences raise a false alarm before ignition** while **≥ 50% are detected within 10 minutes** of the first visible plume (2 consecutive frames, raw or habituated rule).
3. **The change channel earns its place** (and its firmware cost: one 9 KB reference frame on the XIAO) only if the 2-channel model beats the 1-channel one by **≥ 0.03 AUC** at the chosen scale.

The epoch is picked on a validation split, never on test.

## Data and splits

[HPWREN FIgLib](https://www.hpwren.ucsd.edu/) (CC BY-NC 4.0, © The Regents of the University of California; data courtesy of HPWREN, University of California San Diego). Cite Dewangan et al., *Remote Sensing* 14(4):1007, 2022. HPWREN data are not intended to be used as a decision-making tool, or as a replacement for such tools.

- **Test:** XP17's 60 sequences (`../xp17_figlib/sample.txt`), untouched.
- **Train/val pool:** the other 400 published sequences (`train.txt`, frozen). Every sequence that shares a **date** with a test sequence is dropped, so one fire filmed by two cameras can't sit on both sides.
- **Val:** ~12% of the remaining dates, for choosing the epoch.

**Licence consequence:** a model trained here is a derivative of CC BY-NC data. It is fine for research and for the contest. Using it in a product needs a licence from UC San Diego.

## Method

- **Labels are times, not boxes.** This is multiple-instance learning with the frame as the bag:
  - every tile of a pre-ignition frame is a negative;
  - a frame from +1 min on must have at least one tile that fires (the loss is on the highest tile's logit);
  - the hardest tile of each smoke-free frame gets extra weight.
- **Network:** the xp15 gate unchanged (depthwise-separable CNN, 96×96, width 1.0), fine-tuned from the deployed D-Fire weights. It ports the same way (`../xp15_esp32_gate/to_tflite.py`).
- **Scales:** each batch is cut at 1×1, 3×2 or 6×4 tiles. The grid is shifted at random, and the brightness and contrast are jittered.
- **Two variants:**
  - `--channels 1`: one greyscale frame, as deployed;
  - `--channels 2`: plus a plane of `128 + this frame − the frame one minute earlier`.

```bash
python fetch_train.py                                   # 400 sequences
python prepare.py --src ../../data/figlib --out ../../data/xp18_cache
python prepare.py --src ../../data/figlib_test --out ../../data/xp18_cache_test --s12
python train.py --cache ../../data/xp18_cache --channels 1 --init <xp15 gate_96px_w1.0.pt>
python train.py --cache ../../data/xp18_cache --channels 2 --init <xp15 gate_96px_w1.0.pt>
python evaluate.py --weights ../../weights/xp18_c1.pt --channels 1 --cache ../../data/xp18_cache_test --tag xp18_c1
python ../xp17_figlib/analyse.py --raw ../../results/raw/xp18_c1_scores.json --out ../../results/raw/xp18_c1.json
```

## Results

### Control

The xp15 weights through this pipeline (float32, cached tiles) give test AUC 0.473 / 0.481 / 0.512 / 0.528 at 1×1 / 3×2 / 6×4 / 12×8. XP17 measured 0.471 / 0.483 / 0.514 / 0.513 in int8. So the caching and the evaluation reproduce XP17.

### Round 1: positives from +1 min, change since the previous minute — learned nothing

Split: 258 training sequences (10,092 smoke-free and 10,086 smoke frames), 40 for validation, about 100 dropped for sharing a date with a test fire.

| epoch | val AUC 3×2, 1 channel | 6×4 | 3×2, 2 channels | 6×4 |
|---:|---:|---:|---:|---:|
| 0 (xp15 weights) | 0.489 | 0.496 | 0.489 | 0.496 |
| 4 | 0.533 | 0.535 | 0.546 | 0.518 |
| 5 | 0.521 | 0.496 | 0.548 | 0.510 |

Stopped at epoch 5–6. The loss settled near 1.25, the value of a model that gives every frame's best tile about 0.5: it found nothing that separates the classes.

### Is there a signal to learn? Two checks without any model

1. **A pixel-change detector** scores each tile by its strongest change (95th percentile of |Δ| minus the frame's median change) against the frame 1, 5 or 10 minutes earlier. On the validation fires it reaches AUC 0.49–0.52 at 3×2 and 6×4, at every lag.
2. **Each fire against itself.** Is the change from −5 to +20 min larger than the change from −35 to −10 min (the same 25-minute gap, before ignition)?

| scale | fires where the change around ignition is larger | median ratio |
|---|---:|---:|
| 1×1 (training fires) | 123 / 217 | 1.06 |
| 3×2 | 120 / 217 | 1.06 |
| 6×4 | 118 / 217 | 1.04 |
| 6×4 (test fires) | 18 / 29 | 1.05 |
| 12×8 (test fires) | 17 / 29 | 1.01 |

At these resolutions a growing plume is rarely the largest change in the picture: light, haze, cloud and wind in the foreground move as much. Looking at frames confirms the range. Some plumes are obvious at 6×4. Many are a few pixels on a bright horizon, and some are invisible.

For scale: SmokeyNet (the FIgLib paper's model) sees its tiles about 1.6× below native resolution. A 96-pixel tile at 6×4 is about 5× below, and at 12×8 about 2.7× below.

### Round 2: positives from +10 min, change against 10 minutes earlier, 12×8 tiles — learned nothing

Positives only from +10 min (7,800 smoke frames), the change plane against the frame 10 minutes earlier, batches drawn at 6×4 and 12×8.

| epoch | val AUC 6×4, 2 channels | 12×8 |
|---:|---:|---:|
| 1 | 0.470 | 0.482 |
| 2 | 0.526 | 0.472 |
| 3 | 0.482 | 0.520 |
| 6 | 0.482 | 0.526 |

Stopped at epoch 6, with the loss settled at 1.11 (the same collapse to "every best tile about 0.5"). The 1-channel run was stopped before its first epoch: with the 2-channel run, which sees strictly more, at chance, it could not change the answer.

## What this means

- **The decision rule fails on its first line.** No model reached validation AUC 0.80, so nothing was scored on test or quantized. The test set is still untouched by any trained model.
- **The bottleneck is pixels, not the classifier.** At 96 pixels per tile, even at 12×8 (2.7× below native resolution), the plume is smaller than the ordinary changes of light, haze, cloud and foreground in the same tile. SmokeyNet works at about 1.6× below native resolution, with a far larger model and temporal context.
- **For the camera node this means:**
  - **optics:** a XIAO watching for 10–30 km plumes needs a narrow lens (≈ 15° or less) aimed at the horizon band, so a plume covers tens of pixels;
  - **or tiling at native resolution:** the node captures at full resolution and runs the 96×96 gate on many crops of the horizon band, not one shrunken frame. That costs one inference per crop, which is affordable at one frame a minute.
- XIAO-scale detection of close smoke (D-Fire's domain: the edge of a property, a valley a few kilometres away) is unaffected by this result.

## Limits

- Two training configurations, not a search. A different loss, a longer schedule or a larger network might do better. The model-free checks suggest that whatever helps will have to come from resolution.
- Time labels only. Hand-drawn boxes exist for part of FIgLib, and they would turn this into a supervised problem at native resolution, which is the natural next experiment.
