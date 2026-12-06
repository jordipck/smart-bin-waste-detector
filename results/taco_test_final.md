# Locked TACO-test reading (Step 4, `--final`)

Source: the six Pi 5 prediction files `results/runs/*__test.json`
(`yolov8n_pre_s0`, `yolov8s_pre_s0`, `yolov8m_pre_s0` × `onnx_fp32_pi5cpu` and
`hailo_int8_pi5`). Every file has `split: test`, 225 prediction stems that match
`splits/test.txt`, and image sizes that match the on-disk 1280 px-max-side JPEGs
(223 images have max-side 1280; two were already smaller: `batch_1_000004`
1241×751 and `batch_14_000048` 842×474). Each file records
`settings.deploy_conf = 0.912` and the same `eval` block as
`configs/benchmark.yaml`. Test JSONs do not include a new latency timing block;
ms/FPS figures on Slide 12 stay the val timings (timed_runs = 500).

Scoring used the official evaluator `eval.metrics.evaluate` and
`python -m eval.collect_results` (which fills `taco_test_mAP50` only from
`--final` run files). The 5-to-1 threshold was **not** retuned:
`conf = 0.912` and `conf_f1 = 0.207` were read from `results/operating_point.json`
(`chosen_on: val`, selected run `yolov8m_pre_s0`). Image-level bootstrap 95% CIs
use 1,000 resamples, seed 0. `eval.lecture14_summary` remains val-only and was
not pointed at `taco_test`. No Colab PyTorch or trivial/COCO-baseline
`--split test --final` files were uploaded. `station_test/` is still unread.

Test set size: **225 images / 795 boxes** (Recycle 171, Waste-to-Energy 290,
General 316, Refused 18 boxes on 13 images).

## mAP (does not depend on the operating threshold)

| model | runtime | mAP@0.5 (95% CI) | mAP@0.5:0.95 | Δ vs Pi ONNX FP32 |
|---|---|---|---:|---|
| YOLOv8n | ONNX FP32 (Pi 5 CPU) | 0.2095 [0.1849, 0.2488] | 0.1507 | (reference) |
| YOLOv8n | Hailo INT8 (Pi 5) | 0.2212 [0.1954, 0.2568] | 0.1609 | +0.0117 (CIs overlap) |
| YOLOv8s | ONNX FP32 (Pi 5 CPU) | 0.2234 [0.1945, 0.2708] | 0.1651 | (reference) |
| YOLOv8s | Hailo INT8 (Pi 5) | 0.2370 [0.2074, 0.2825] | 0.1742 | +0.0137 (CIs overlap) |
| YOLOv8m | ONNX FP32 (Pi 5 CPU) | 0.2677 [0.2385, 0.3167] | 0.2058 | (reference) |
| YOLOv8m | Hailo INT8 (Pi 5) | 0.2816 [0.2500, 0.3305] | 0.2199 | +0.0139 (CIs overlap) |

None of the INT8 − ONNX mAP gaps on `taco_test` survive uncertainty (all three
pairs have overlapping 95% CIs). Point estimates are written to four decimals
in `results/benchmark.csv` (`taco_test_mAP50`, `taco_test_mAP50_95`) and agree
with this table.

## Station cost at the frozen thresholds (selected run `yolov8m_pre_s0`)

| conf | runtime | wrong_bin | fall_through | cost | ask rate (item) | ask rate (image) |
|---:|---|---:|---:|---:|---|---|
| 0.912 (5-to-1, frozen on val) | ONNX FP32 | 15 | 722 | 797 | 90.8% (722/795; 95% CI [87.9%, 93.2%]) | 91.1% (205/225; [87.1%, 94.2%]) |
| 0.912 (5-to-1, frozen on val) | Hailo INT8 | 17 | 718 | 803 | 90.3% (718/795; [87.5%, 92.9%]) | 91.6% (206/225; [87.6%, 95.1%]) |
| 0.207 (`conf_f1`, comparison only) | ONNX FP32 | 372 | 421 | 2281 | 53.0% (421/795) | 54.7% (123/225) |
| 0.207 (`conf_f1`, comparison only) | Hailo INT8 | 343 | 421 | 2136 | 53.0% (421/795) | 54.7% (123/225) |

Hailo INT8 YOLOv8n and YOLOv8s at the same frozen 0.912 threshold: 0 wrong-bin,
795 fall-through, cost 795, ask rate 100% of items (795/795) and 100% of images
(225/225). No detection on those two HEFs scored ≥ 0.912 (same calibration
shift observed on val).

ONNX FP32 at 0.912, for completeness:

- YOLOv8n: 8 wrong-bin, 758 fall-through, cost 798; 95.3% of items (758/795;
  [93.5%, 96.8%]) and 94.7% of images (213/225; [91.6%, 97.3%]).
- YOLOv8s: 19 wrong-bin, 731 fall-through, cost 826; 91.9% of items (731/795;
  [89.4%, 94.2%]) and 93.3% of images (210/225; [89.8%, 96.4%]).

## Per-class recall at frozen `conf = 0.912` for `yolov8m_pre_s0`

| class | n_gt | ONNX FP32 recall (95% CI) | Hailo INT8 recall (95% CI) |
|---|---:|---|---|
| Recycle | 171 | 0.129 [0.076, 0.199] | 0.152 [0.097, 0.222] |
| Waste-to-Energy | 290 | 0.107 [0.063, 0.168] | 0.103 [0.063, 0.164] |
| General | 316 | 0.019 [0.003, 0.042] | 0.019 [0.003, 0.042] |
| Refused | 18 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |

## Val vs test for the frozen winner `yolov8m_pre_s0`

Val figures below are the published 1280 px numbers from
`results/lecture14_summary.md` (1,000 bootstraps, seed 0). Test figures are
this locked reading. The threshold and the run were not changed.

| runtime | val mAP@0.5 (95% CI) | test mAP@0.5 (95% CI) | val ask @ 0.912 (item / image) | test ask @ 0.912 (item / image) | val wrong_bin / cost | test wrong_bin / cost |
|---|---|---|---|---|---|---|
| ONNX FP32 (Pi 5) | 0.2441 [0.2224, 0.3127] | 0.2677 [0.2385, 0.3167] | 92.0% / 89.4% | 90.8% / 91.1% | 10 / 651 | 15 / 797 |
| Hailo INT8 (Pi 5) | 0.2450 [0.2216, 0.2798] | 0.2816 [0.2500, 0.3305] | 90.4% / 88.1% | 90.3% / 91.6% | 17 / 675 | 17 / 803 |

Test mAP is higher than val (ONNX +0.0236, INT8 +0.0366). That is a property of
this split, not a retune: the val estimates 0.2441 / 0.2450 held up, and there
is no evidence of overfit collapse. Cost is not comparable in the raw totals
because the test set has more boxes (795 vs 653). Ask rates at the frozen
threshold stay in the same high-90% band. The like-for-like INT8 − ONNX gap is
larger on test as a point estimate (+0.0139 vs +0.0010) but still has
overlapping 95% CIs, so it still does not survive uncertainty.
