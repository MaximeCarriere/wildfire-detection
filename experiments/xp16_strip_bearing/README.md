# XP16 — Can the gate give a bearing by classifying strips? No, not without retraining

> **Axis:** where in the frame &nbsp;·&nbsp; **Asks:** does the xp15 gate, run on three vertical strips, still detect, and does the strip that fires point at the smoke? &nbsp;·&nbsp; **Answer:** no. Recall falls from 78% to 15% at the same false-wake rate, and the firing strip is right no more often than a random one.

**Why it was worth asking.** The gate answers "is there smoke in this frame". With three strips it would answer "in which third", turning a $30 classifier into a bearing sensor: about ±6° instead of ±19° on a 66° lens. The integrator's bearing study ([wildfire-edge](https://github.com/MaximeCarriere/wildfire-edge) `eval/bearing_study.py`) puts the cost cliff between ±10° and ±30°, so this would be worth roughly 5× in false alarms if it held.

## Method

- **Model.** The int8 flatbuffer parsed out of the camera firmware's `model_data.h`, the bytes the XIAO runs, executed with LiteRT. Preprocessing is the firmware's: greyscale, `INTER_AREA` to 96×96, `px/255`, quantised with the model's scale and zero point.
- **Validated first** against xp15's recorded per-frame scores on all 4,306 test frames. Mean |Δ| = 0.001, and 4 decisions differ at 0.97. At 0.97: 5.04% false wakes, 82.7% small and 75.8% tiny recall, against xp15's 4.99%, 82.75% and 75.84%. The differences come from the JPEG decoder or runtime, not the model.
- **Strips** are the firmware's: three full-height thirds, each area-resized to 96×96.
- **A frame wakes** if any strip reaches the threshold. Because three strips have three chances to false-alarm, both modes are compared at **matched false-wake rates**, never at the same threshold.
- **Bearing.** For woken positive frames: does the highest-scoring strip overlap a labelled box? Chance is the share of strips that overlap a box on positive frames.

## Results

| at 5% false wakes | threshold | recall all | small | tiny | small-only frames |
|---|---:|---:|---:|---:|---:|
| whole frame | 0.971 | **0.775** | 0.818 | 0.748 | 0.819 |
| 3 strips | 1.000 | 0.149 | 0.181 | 0.124 | 0.181 |

| at 10% false wakes | threshold | recall all | small | tiny | small-only frames |
|---|---:|---:|---:|---:|---:|
| whole frame | 0.683 | **0.907** | 0.928 | 0.899 | 0.933 |
| 3 strips | 0.9998 | 0.246 | 0.273 | 0.198 | 0.271 |

**Bearing.** The best strip overlaps a box in 74.3% of woken positives, against **70.1% by chance**. When every box is small it is 45.7% (n=94), *below* chance.

- **Strips make confident false alarms.** Holding 5% false wakes takes a threshold of 1.0000: some empty-scene strips score at the top of the int8 range. A strip is the frame squashed 2.25× sideways, an input the gate never saw in training.
- **The firing strip is noise.** It is the strip most unlike the training data, not the one with the smoke.

## Conclusion

**The whole-frame gate does not transfer to strips.** The camera node keeps `N_STRIPS 1`, and wildfire-edge claims no strip bearings. A strip-level gate needs **training on strips**: the same D-Fire frames, cut the same way, labelled by box overlap, through `train_gate.py`. Whether that keeps xp15's accuracy is the next experiment, and the only honest way to get the ±6°.

## Running it

```bash
python run.py --model <wildfire-edge>/camera-node/firmware/camera_node/model_data.h   # ~25 s on an M-series Mac
```
Needs `ai-edge-litert` (Python ≤3.12) and the D-Fire test split under `data/dfire/test`. Writes `results/raw/xp16_strip_bearing.json`, with per-frame whole and strip scores.
