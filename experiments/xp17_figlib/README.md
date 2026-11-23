# XP17 — Does the gate see smoke from a lookout tower? No: on real tower footage it is blind

> **Axis:** domain &nbsp;·&nbsp; **Asks:** does the xp15 gate, trained and scored on D-Fire, detect early smoke in real fixed-camera lookout footage? &nbsp;·&nbsp; **Answer:** no. On 57 HPWREN ignition sequences, a frame with smoke 10 to 40 minutes after ignition scores no higher than a smoke-free frame from before it (AUC 0.47–0.51 at every tile scale). At xp15's threshold, the gate fires on 10% of smoke-free whole frames and on 84–98% of smoke-free frames once they are cut into tiles.

**Why it was worth asking.** Every number about the gate so far was measured on D-Fire. D-Fire's smoke is mostly close and large, and its negatives are not sky. A lookout camera's job is the opposite: a plume a few pixels wide on a hazy horizon 10–30 km away, with sky, cloud and haze making up most of every frame. The README of [wildfire-edge](https://github.com/MaximeCarriere/wildfire-edge) listed "not scored on real tower footage" as an open gap. This experiment closes it.

## Data

[HPWREN FIgLib](https://hpwren.ucsd.edu/FIgLib/) (Fire Ignition images Library, UC San Diego; data provided as-is). Each sequence comes from one fixed HPWREN camera and has one frame a minute, from 40 minutes before to 40 minutes after the first visible plume. File names carry the offset from that moment.

- 60 sequences drawn with a fixed seed from the 460 that parse from the published list (`fetch.py --n 60 --seed 17`, frozen in `sample.txt`: `fetch.py` re-downloads exactly these). They span 2016–2026: 24 camera sites, 45 distinct cameras.
- One sequence was excluded because its file names carry no offsets: `20200831_FIRE_wc-n-mobo-c`.
- 4,634 frames in total; 57 sequences cover the whole scored window.
- The top 3% of each frame is dropped, because HPWREN stamps a text banner there that a deployed camera would not have.

## Method

- **Model.** The int8 flatbuffer from the camera firmware (`model_data.h`), the bytes the XIAO runs, through XP16's LiteRT harness. XP16 validated that harness against xp15's per-frame scores: 4 decisions out of 4,306 differ.
- **Preprocessing** is the firmware's: greyscale, `INTER_AREA` to 96×96.
- **Lens as a variable.** A 96×96 input covers whatever the lens puts in it, so every frame is scored whole and as 3×2, 6×4 and 12×8 tiles. Those stand in for lenses of about 30°, 15° and 7°, or for several nodes per tower. A frame fires if any of its tiles does.
- **Decisions** need 2 consecutive firing frames (one frame a minute). Frames from −28 to 0 minutes are smoke-free; the first visible plume is at 0.
- **Habituated rule.** The same, except a tile only counts if it was below threshold in every frame from 12 to 3 minutes earlier. A tile that always fires, such as a white roof, becomes background. The node could afford this: one bit of history per tile.
- **Separability** is a frame-level AUC of the highest tile score: smoke-free frames (−28 to 0 min) against frames from +10 min on, when the plume has had time to grow. 0.5 means blind.

`run.py` scores every tile (`results/raw/xp17_figlib_scores.json`). `analyse.py` makes the tables (`results/raw/xp17_figlib.json`).

## Results

**Separability** (0.5 = blind):

| scale | AUC, highest tile | AUC, rise over the tile's own history |
|---|---:|---:|
| whole frame | 0.471 | 0.519 |
| 3×2 tiles | 0.483 | 0.504 |
| 6×4 tiles | 0.514 | 0.516 |
| 12×8 tiles | 0.513 | 0.492 |

**At xp15's threshold (0.97), 2 consecutive frames:**

| scale | rule | smoke-free frames firing | sequences with a false alarm before ignition | sequences fired after ignition |
|---|---|---:|---:|---:|
| whole frame | raw | 10.4% | 14/57 | 20/57 |
| whole frame | habituated | 0.1% | 1/57 | 1/57 |
| 3×2 | raw | 84.4% | 55/57 | 54/57 |
| 3×2 | habituated | 0.5% | 6/57 | 17/57 |
| 6×4 | raw | 96.4% | 56/57 | 55/57 |
| 6×4 | habituated | 7.4% | 42/57 | 42/57 |

The "fired after ignition" column cannot be read as detection: with AUC at 0.5, a sequence fires after ignition about as often as it does before.

- **The gate is blind here, at every scale.** This isn't a matter of the threshold, because the ranking itself is at chance.
- **Tiles make it worse, for the reason XP16 found with strips.** A tile of sky or haze is an input the gate never saw. On those tiles it is confidently wrong: at 0.97, 84–98% of smoke-free frames have at least one tile that fires.
- **Habituation removes the false alarms but not the blindness.** Static false-positive tiles go quiet, so the false-alarm rate falls from 84% to 0.5% at 3×2. Detection stays at chance, because the gate's score barely moves when a plume appears.

## What this means

- The xp15 gate is a **D-Fire classifier**. On D-Fire (close, large smoke; negatives that aren't sky) it is good: 82.8% small-plume recall at 5% false wakes. It does not transfer to long-range lookout footage. The compression study's conclusions about cost and speed stand. Its accuracy numbers describe D-Fire, not towers.
- The fusion layer ([wildfire-edge](https://github.com/MaximeCarriere/wildfire-edge)) was evaluated on simulated detections whose quality was assumed. This result says the camera-side detector has to be trained for the scene it will watch before those assumptions hold.
- **What it needs is clear from the failure:** sky, haze and cloud tiles as negatives, and faint distant plumes as positives. FIgLib supplies both. Its smoke frames are labelled by time, and public bounding boxes exist for part of it. The same 96×96 int8 budget may also benefit from a second input channel holding the tile's change since the previous minute. Smoke appears and grows; a cloud bank does neither on that timescale.

## Limits

- 57 sequences from one camera network in Southern California. HPWREN's cameras are mostly 3 MP, wide angle, on mountain tops. A XIAO's OV2640 behind a different lens is a different sensor, so the tile scales are stand-ins for lenses, not measurements of them.
- The −28 to 0 minute frames are assumed smoke-free. If some held smoke nobody marked, that would count against the gate, but it can't explain an AUC of 0.5.
- One frame a minute. The XIAO runs every 10 s, and Layer 1 integrates over more frames than the 2-frame rule here. More frames would not help a score that does not change when smoke appears.
