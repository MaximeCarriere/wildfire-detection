# XP18 — Retrain the gate on lookout-tower footage

> **Axis:** domain &nbsp;·&nbsp; **Asks:** XP17 found the xp15 gate blind on real tower footage (frame AUC ~0.5). Trained on FIgLib's own scenes, with only time labels, can the same 96×96 network see a distant plume? And does giving it the change since the previous minute help? &nbsp;·&nbsp; **Answer:** not with time labels alone. Two rounds of training (1- and 2-channel, change against 1 or 10 minutes earlier, tiles down to 12×8) never got validation AUC off chance (0.45–0.55), and the training loss never left the "every tile 0.5" value: the model did not even fit its training data. Resolution is not the whole story. Some plumes are plainly visible in the 6×4 tiles the model was given, so the open question is whether the gate can learn smoke when it is told where the smoke is (boxes), which this experiment did not test.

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
- **This is a failure of the training signal at least as much as of resolution.** The model-free checks show that a plume is rarely the *largest* change in a tile, so "which tile is new" does not point to the smoke. But some plumes are clearly visible at 6×4 (checked by eye, full-resolution crops against the same crop from the 6×4 tile), and the network did not even fit the training set. Multiple-instance learning from "smoke somewhere in this frame" did not find where to look.
- **What would settle it:** train on tiles where the smoke's position is known (hand-drawn boxes exist for part of FIgLib and for other HPWREN images), at native resolution as well as at 6×4 and 12×8, and test on held-out fires. If a 96×96 gate separates smoke tiles from sky tiles there, the node can work by cropping its full-resolution frame. SmokeyNet's results (about 1.6× below native resolution, larger model, temporal context) say the information is in the images.
- XIAO-scale detection of close smoke (D-Fire's domain: the edge of a property, a valley a few kilometres away) is unaffected by this result.

## XP18b: told where the smoke is — better, still not usable

To separate "the label is too weak" from "the pixels are too few", the gate was trained with boxes. The data is AI For Mankind's HPWREN smoke set v1.0: 744 HPWREN frames at 640×480 with hand-drawn smoke boxes (CC BY-NC-SA 4.0; credit AI For Mankind and HPWREN).
- At 640 px wide, a 96×96 crop covers about the field of view of a 6×4 tile.
- Positives are crops around box centres; negatives are crops that touch no box, plus pre-ignition FIgLib tiles from the training split.
- Fine-tuned from xp15 for 12 epochs (`box_train.py`).

**Held-out crops:** AUC 0.991. This is optimistic: the set's file names do not say which fire a frame shows, so frames of one fire can sit on both sides of the 80/20 split.

**XP17's test fires** (float32, unchanged protocol). The set dates from October 2019, so only the test fires from 2020 on are certainly not in it.

| scale | frame AUC, all 59 | frame AUC, 32 fires from 2020 on | xp15 (XP17) |
|---|---:|---:|---:|
| 1×1 | 0.498 | 0.477 | 0.471 |
| 3×2 | 0.510 | 0.503 | 0.483 |
| 6×4 | 0.571 | 0.586 | 0.514 |
| 12×8 | 0.574 | 0.566 | 0.513 |

| scale, rule, threshold | false-alarm fires before ignition | found ≤ 10 min | found ≤ 20 min |
|---|---:|---:|---:|
| 6×4 habituated 0.97 | 10/57 | 7 | 12 |
| 6×4 habituated 0.999 | 5/57 | 2 | 2 |
| 12×8 habituated 0.97 | 17/57 | 23 | 29 |
| 12×8 habituated 0.999 | 11/57 | 13 | 19 |

- **Location labels help, but not enough.** Frame AUC moves from 0.51 to 0.57–0.59 at 6×4 and 12×8, and that holds on the post-2019 fires. On crops the gate tells smoke from sky almost perfectly. On whole scenes it does not, because across 24–96 tiles of sky, haze and ridge some tile always looks more like smoke than a young plume does.
- **Neither rule of the decision is met:** no AUC reaches 0.80, and no threshold keeps false alarms to 10% of fires while finding half of them within 10 minutes.
- **The next test is native resolution with boxes.** The v1.0 frames are already shrunk to 640×480, so they cannot say whether full-resolution crops (what a XIAO gets at about 24 px per degree) would work. That needs boxes on full-resolution frames.

## XP18c: how much detail does the gate need?

`res_sweep.py` shrinks the boxed frames step by step and fine-tunes and scores the gate at each size. It uses 5-fold cross-validation over **scenes**: the 744 frames fall into 22 scenes (grouped by a 16×12 thumbnail, so the same camera and view stay together), and each fold tests on scenes it never trained on. It scores single 96×96 crops (smoke vs no smoke), not whole scenes.

| frame width | crop AUC, mean (fold range) | recall at 5% false positives, mean (fold range) |
|---:|---:|---:|
| 640 px | 0.946 (0.90–0.97) | 0.72 (0.45–0.85) |
| 480 px | 0.943 (0.90–0.96) | 0.69 (0.53–0.80) |
| 320 px | 0.876 (0.76–0.95) | 0.45 (0.15–0.72) |
| 240 px | 0.756 (0.65–0.87) | 0.29 (0.11–0.51) |
| 160 px | 0.638 (0.47–0.87) | 0.24 (0.05–0.45) |
| 128 px | 0.42 (one fold) | 0.09 (one fold) |

At 128 px wide (96 px tall) most folds had no crop free of smoke boxes to test against, so only one held-out split is reported.

- **The gate recognises a plume down to about half of 640 px; below about 240 px it fails.** On the same camera, that is the difference between a 6×4 tile (above the cliff) and a 1×1 or 3×2 frame (below it). This matches XP17 and XP18b, where 1×1 and 3×2 never left chance.
- So at 6×4 and 12×8, recognising smoke is not what limits the whole-scene result. What limits it is false positives: a scene has 24–96 tiles of sky, haze and ridge, and one of them is enough.

## XP18d: hard-negative mining against the sky — best so far, still not usable

`hardneg_train.py` starts from the box-trained gate and runs four rounds. Each round scores 48,000 pre-ignition 6×4 and 12×8 tiles from the FIgLib training split, adds the 3,000 that look most like smoke as negatives, and fine-tunes. The round is chosen on the validation fires.

| round | 3,000th hardest sky tile scored | val frame AUC 6×4 | 12×8 |
|---:|---:|---:|---:|
| 0 (boxes + random sky) | – | 0.532 | 0.572 |
| 1 | 0.572 | 0.515 | 0.579 |
| 2 | 0.146 | 0.546 | 0.602 |
| 3 (chosen) | 0.048 | 0.576 | 0.580 |
| 4 | 0.044 | 0.569 | 0.556 |

The mining does what it targets: on the training scenes the sky stops looking like smoke. On the **validation** fires, the best tile of each frame tells the rest of the story:

| frames | best tile > 0.5 | best tile > 0.9 | median best tile |
|---|---:|---:|---:|
| smoke-free (−28..0 min) | 38% | 14% | 0.35 |
| +0..+10 min | 43% | 17% | 0.42 |
| +10..+20 min | 48% | 18% | 0.47 |
| +20..+40 min | 52% | 20% | 0.53 |

The gate now responds to smoke as the plume grows, but it still fires on the sky of scenes it has not seen.

**Test fires** (XP17 protocol, float32):

| scale | frame AUC | habituated, 0.97: false-alarm fires | found ≤ 10 min | found ≤ 20 min |
|---|---:|---:|---:|---:|
| 6×4 | 0.559 | 3/57 | 3 | 4 |
| 12×8 | **0.600** | 5/57 | 9 | 13 |

At 12×8 the false-alarm half of the decision rule now holds: 5 of 57 fires (≤ 10%), against 17 for XP18b at the same setting. The detection half does not: 9 of 57 within 10 minutes, where the rule needs 29.

## XP18e: self-labelling on FIgLib — best so far

`pseudo_train.py` lets the XP18d gate find the plume in the 258 training fires and learns from what it finds. A tile becomes a smoke label for its fire if all three hold:
- **new:** below 0.5 in every smoke-free frame from −28 to −3 min, so it is not a roof or a sky patch that always fires (the node's habituated rule);
- **confident:** at or above 0.8;
- **persistent:** above 0.8 in at least 60% of the frames from +10 to +40 min.

Its crops from +5 min on become positives. The hardest smoke-free tiles of the same fires become negatives, and the boxed crops stay in.

| round | fires with a plume tile found | pseudo-positive crops | val frame AUC 6×4 | 12×8 |
|---:|---:|---:|---:|---:|
| 0 (XP18d) | – | – | 0.576 | 0.580 |
| 1 | 34 / 258 | 1,364 | 0.610 | 0.606 |
| 2 | 50 / 258 | 2,137 | 0.600 | 0.630 |
| 3 (chosen) | 47 / 258 | 1,982 | 0.616 | 0.638 |

**Are the labels smoke?** The round-1 mosaic (`results/xp18e/pseudo_labels_round1.png`) pairs each chosen tile 5 min before and 20 min after ignition. About 36 of 39 show a plume appearing. The rest are doubtful: one is a tower structure. The gate picks plumes it can already half-see, which biases the labels towards larger plumes.

**Test fires** (XP17 protocol, float32):

| scale | frame AUC | rule, threshold | false-alarm fires | found ≤ 10 min | found ≤ 20 min | found by +40 min |
|---|---:|---|---:|---:|---:|---:|
| 6×4 | 0.610 | habituated 0.90 | 5/57 | 7 | 13 | 18 |
| 12×8 | **0.660** | habituated 0.97 | **5/57** | **15** | **22** | **27** |
| 12×8 | | raw 0.97 | 6/57 | 16 | 25 | 29 |

The frame AUC is up from 0.51 (xp15) through 0.57 (boxes) and 0.60 (hard negatives) to 0.66. At the 10% false-alarm limit the gate now finds 15 of 57 fires within 10 minutes and 27 by +40. The decision rule needs 29 within 10 minutes, so it is still not met.

**Four more rounds**, starting from XP18e (`--init xp18e_pseudo.pt --rounds 4`), raise validation AUC at 12×8 to 0.677 (round 3). On test that becomes AUC 0.673, but at the 5-false-alarm-fire limit it finds 13 fires within 10 minutes (habituated 0.99), against XP18e's 15. A higher AUC with no gain where the threshold sits, so XP18e stays the model carried forward (`results/raw/xp18e2_pseudo.json`).

### XP18e in int8: what the XIAO would run

`export.py` builds the int8 model, calibrating on tiles of 30 training fires, then scores all 59 test fires in int8:
- **Model:** `weights/xp18e_pseudo_int8.tflite`, 180 KB.
- **int8 against float on test tiles:** mean |Δ| 0.033.

| precision | frame AUC 12×8 | habituated 0.97: false-alarm fires | found ≤ 10 min | found ≤ 20 min |
|---|---:|---:|---:|---:|
| float32 | 0.660 | 5/57 | 15 | 22 |
| int8 | 0.658 | 6/57 | 13 | 19 |

**Edge Impulse** (bring-your-own-model, project 1176116). Profile results: `results/raw/ei_profile_xp18e_*.json`.

| target | time per 96×96 inference | RAM (EON) | ROM (EON) |
|---|---:|---:|---:|
| Edge Impulse `espressif-esp32` | 1,701 ms | 324 KB | 192 KB |
| Edge Impulse `arduino-unoq` | 21 ms | – | – |
| XIAO ESP32-S3 with ESP-NN, measured on the board (xp15) | 340 ms | – | – |

- At the board's measured 340 ms, a 12×8 scan (96 tiles) takes about 33 s, which fits a frame a minute.
- The UNO Q scans a whole frame in about 2 s, so it could also run the gate on a frame from a USB camera.
- Edge Impulse built an Arduino library from the int8 model (Regression output, which is the logit; image input 0..1). It is not in git: it is regenerated from the `.tflite` with `ei.model.deploy`.

## Limits

- Two training configurations, not a search. A different loss, a longer schedule, location labels or a larger network might do better.
- Time labels only. Hand-drawn boxes exist for part of FIgLib, and they would turn this into a supervised problem at native resolution, which is the natural next experiment.
