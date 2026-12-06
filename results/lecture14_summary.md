# Lecture 14 summary (validation only)

All numbers below are from the **val** split. The TACO test split and `station_test/` have not been read. Image-level bootstrap 95% CIs use the configured number of resamples. A difference is said to 'survive uncertainty' only when the bootstrap 95% CIs are disjoint (and, for 3-seed arms, the mean gap also exceeds an informal 2·SE). That is a reporting heuristic, not a formal hypothesis test.

## Operating point (chosen on val)

- Best fine-tuned run by val mAP@0.5: `yolov8m_pre_s0` (mAP@0.5 = 0.2443).
- **5-to-1 threshold `conf` = 0.912** (cost = 651.0: 10 wrong-bin events, 601 fall-throughs; ask rate 92.0% of items, 89.4% of images).
- Max-mean-F1 threshold `conf_f1` = 0.207 (cost 2008.0: 336 wrong-bin, 328 fall-through; ask rate 50.2% of items, 52.9% of images).
- Cost weights: 5 × wrong bin + 1 × fall-through. Tie-break: lowest cost, then fewer wrong_bin, then higher confidence.
- Refused handling: Unmatched Refused detections do not open a lid, so they are not counted as wrong_bin. A non-Refused ground-truth box matched to a Refused detection is counted as fall_through (the station does not open a lid and the user is asked or stopped), not as wrong_bin. A Refused ground-truth box matched to a lid-opening class (Recycle, Waste-to-Energy, General) is counted as wrong_bin.
- Split sizes at this operating point: n_images = 227, n_gt = 653.

## Headline metric, n, 95% CI, seed spread, baseline floor

| arm | n images | n boxes | mAP@0.5 | 95% CI | 3-seed mean ± std (min–max) | ask rate (item) | ask rate (image) |
|---|---:|---:|---:|---|---|---:|---:|
| trivial baseline | 227 | 653 | 0.0000 | [0.0000, 0.0000] | single seed | 99.7% | 99.6% |
| COCO zero-shot YOLOv8n | 227 | 653 | 0.0929 | [0.0735, 0.1202] | single seed | 99.7% | 100.0% |
| YOLOv8n pretrained (seed 0) | 227 | 653 | 0.2207 | [0.1949, 0.2554] | 0.2182 ± 0.0075 (0.2098–0.2240) | 96.6% | 96.9% |
| YOLOv8n random-init (seed 0) | 227 | 653 | 0.1223 | [0.1126, 0.1441] | 0.1215 ± 0.0015 (0.1198–0.1225) | 100.0% | 100.0% |
| YOLOv8s pretrained (seed 0) | 227 | 653 | 0.2302 | [0.1996, 0.2667] | single seed | 92.3% | 89.9% |
| YOLOv8m pretrained (seed 0) [selected run] | 227 | 653 | 0.2443 | [0.2225, 0.3137] | single seed | 92.0% | 89.4% |
| yolov8m_pre_s0 FP32 x86 PyTorch | 227 | 653 | 0.2443 | [0.2225, 0.3137] | single seed | 92.0% | 89.4% |
| yolov8m_pre_s0 INT8 Pi 5 + Hailo-8L | 227 | 653 | 0.2450 | [0.2216, 0.2798] | single seed | 90.4% | 88.1% |

Baseline floor: the trivial constant predictor and the COCO YOLOv8n zero-shot model (no fine-tuning). Any claim about a trained model has to sit above this floor and outside its interval.

## Per-class recall at the 5-to-1 threshold (val)

### yolov8m_pre_s0

| class | n_gt | tp | fp | fn | recall | recall 95% CI | precision | AP@0.5 |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Recycle | 143 | 10 | 2 | 133 | 0.0699 | [0.0305, 0.1135] | 0.8333 | 0.4046 |
| Waste-to-Energy (RDF) | 263 | 29 | 4 | 234 | 0.1103 | [0.0750, 0.1498] | 0.8788 | 0.4339 |
| General | 214 | 3 | 4 | 211 | 0.0140 | [0.0000, 0.0338] | 0.4286 | 0.1265 |
| Refused | 33 | 0 | 0 | 33 | 0.0000 | [0.0000, 0.0000] | pending | 0.0123 |

### yolov8n_pre_s0

| class | n_gt | tp | fp | fn | recall | recall 95% CI | precision | AP@0.5 |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Recycle | 143 | 12 | 2 | 131 | 0.0839 | [0.0408, 0.1349] | 0.8571 | 0.3746 |
| Waste-to-Energy (RDF) | 263 | 7 | 1 | 256 | 0.0266 | [0.0103, 0.0490] | 0.8750 | 0.4046 |
| General | 214 | 1 | 0 | 213 | 0.0047 | [0.0000, 0.0168] | 1.0000 | 0.1023 |
| Refused | 33 | 0 | 0 | 33 | 0.0000 | [0.0000, 0.0000] | pending | 0.0012 |

### yolov8n_scratch_s0

| class | n_gt | tp | fp | fn | recall | recall 95% CI | precision | AP@0.5 |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Recycle | 143 | 0 | 0 | 143 | 0.0000 | [0.0000, 0.0000] | pending | 0.1666 |
| Waste-to-Energy (RDF) | 263 | 0 | 0 | 263 | 0.0000 | [0.0000, 0.0000] | pending | 0.2501 |
| General | 214 | 0 | 0 | 214 | 0.0000 | [0.0000, 0.0000] | pending | 0.0725 |
| Refused | 33 | 0 | 0 | 33 | 0.0000 | [0.0000, 0.0000] | pending | 0.0000 |

### yolov8s_pre_s0

| class | n_gt | tp | fp | fn | recall | recall 95% CI | precision | AP@0.5 |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Recycle | 143 | 13 | 2 | 130 | 0.0909 | [0.0479, 0.1385] | 0.8667 | 0.3826 |
| Waste-to-Energy (RDF) | 263 | 22 | 9 | 241 | 0.0837 | [0.0517, 0.1261] | 0.7097 | 0.4189 |
| General | 214 | 3 | 4 | 211 | 0.0140 | [0.0000, 0.0388] | 0.4286 | 0.1177 |
| Refused | 33 | 0 | 0 | 33 | 0.0000 | [0.0000, 0.0000] | pending | 0.0018 |

### baseline_coco

| class | n_gt | tp | fp | fn | recall | recall 95% CI | precision | AP@0.5 |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Recycle | 143 | 2 | 0 | 141 | 0.0140 | [0.0000, 0.0331] | 1.0000 | 0.2621 |
| Waste-to-Energy (RDF) | 263 | 0 | 0 | 263 | 0.0000 | [0.0000, 0.0000] | pending | 0.1094 |
| General | 214 | 0 | 0 | 214 | 0.0000 | [0.0000, 0.0000] | pending | 0.0000 |
| Refused | 33 | 0 | 0 | 33 | 0.0000 | [0.0000, 0.0000] | pending | 0.0000 |

### baseline_trivial

| class | n_gt | tp | fp | fn | recall | recall 95% CI | precision | AP@0.5 |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Recycle | 143 | 0 | 0 | 143 | 0.0000 | [0.0000, 0.0000] | pending | 0.0000 |
| Waste-to-Energy (RDF) | 263 | 0 | 0 | 263 | 0.0000 | [0.0000, 0.0000] | pending | 0.0000 |
| General | 214 | 0 | 227 | 214 | 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.0000 |
| Refused | 33 | 0 | 0 | 33 | 0.0000 | [0.0000, 0.0000] | pending | 0.0000 |

## Which differences survive uncertainty (val)

| comparison | Δ mAP@0.5 | verdict | reason |
|---|---:|---|---|
| pretrained vs random-init (YOLOv8n, seed 0, val) | +0.0984 | survives uncertainty | Δ mAP@0.5 = +0.0984 (yolov8n_pre_s0 0.2207 vs yolov8n_scratch_s0 0.1223); 95% CI yolov8n_pre_s0 [0.1949, 0.2554], yolov8n_scratch_s0 [0.1126, 0.1441]; CIs are disjoint; yolov8n_pre_s0 3-seed mean 0.2182 ± 0.0075 (min 0.2098, max 0.2240); yolov8n_scratch_s0 3-seed mean 0.1215 ± 0.0015 (min 0.1198, max 0.1225); 3-seed mean gap +0.0966, informal 2·SE=0.0088 (exceeds 2·SE) |
| YOLOv8s vs YOLOv8n (pretrained, seed 0, val) | +0.0096 | does not survive uncertainty (CIs overlap or gap inside seed noise) | Δ mAP@0.5 = +0.0096 (yolov8s_pre_s0 0.2302 vs yolov8n_pre_s0 0.2207); 95% CI yolov8s_pre_s0 [0.1996, 0.2667], yolov8n_pre_s0 [0.1949, 0.2554]; CIs overlap |
| YOLOv8m vs YOLOv8n (pretrained, seed 0, val) | +0.0236 | does not survive uncertainty (CIs overlap or gap inside seed noise) | Δ mAP@0.5 = +0.0236 (yolov8m_pre_s0 0.2443 vs yolov8n_pre_s0 0.2207); 95% CI yolov8m_pre_s0 [0.2225, 0.3137], yolov8n_pre_s0 [0.1949, 0.2554]; CIs overlap |
| YOLOv8m vs YOLOv8s (pretrained, seed 0, val) | +0.0141 | does not survive uncertainty (CIs overlap or gap inside seed noise) | Δ mAP@0.5 = +0.0141 (yolov8m_pre_s0 0.2443 vs yolov8s_pre_s0 0.2302); 95% CI yolov8m_pre_s0 [0.2225, 0.3137], yolov8s_pre_s0 [0.1996, 0.2667]; CIs overlap |
| pretrained YOLOv8n vs COCO zero-shot baseline (val) | +0.1278 | survives uncertainty | Δ mAP@0.5 = +0.1278 (yolov8n_pre mean or s0 0.2207 vs baseline_coco 0.0929); 95% CI yolov8n_pre mean or s0 [0.1949, 0.2554], baseline_coco [0.0735, 0.1202]; CIs are disjoint; yolov8n_pre mean or s0 3-seed mean 0.2182 ± 0.0075 (min 0.2098, max 0.2240) |
| pretrained YOLOv8n vs trivial baseline (val) | +0.2207 | survives uncertainty | Δ mAP@0.5 = +0.2207 (yolov8n_pre_s0 0.2207 vs baseline_trivial 0.0000); 95% CI yolov8n_pre_s0 [0.1949, 0.2554], baseline_trivial [0.0000, 0.0000]; CIs are disjoint; yolov8n_pre_s0 3-seed mean 0.2182 ± 0.0075 (min 0.2098, max 0.2240) |
| FP32 (x86 PyTorch) vs INT8 (Pi 5 + Hailo-8L), same run / threshold, val | -0.0007 | does not survive uncertainty (CIs overlap or gap inside seed noise) | Δ mAP@0.5 = -0.0007 (pytorch_fp32_x86 0.2443 vs hailo_int8_pi5 0.2450); 95% CI pytorch_fp32_x86 [0.2225, 0.3137], hailo_int8_pi5 [0.2216, 0.2798]; CIs overlap |

## Training compute (Tesla T4)

Total training-loop wall-clock: **3.244 hours** (11678.46 s) summed over 8 Ultralytics `*_results.csv` files. Hardware: Tesla T4.

| run | epochs | seconds | hours | status |
|---|---:|---:|---:|---|
| yolov8m_pre_s0 | 60 | 2841.19 | 0.7892 | measured |
| yolov8n_pre_s0 | 60 | 1231.78 | 0.3422 | measured |
| yolov8n_pre_s1 | 60 | 1198.70 | 0.3330 | measured |
| yolov8n_pre_s2 | 60 | 1232.27 | 0.3423 | measured |
| yolov8n_scratch_s0 | 60 | 1216.24 | 0.3378 | measured |
| yolov8n_scratch_s1 | 60 | 1225.30 | 0.3404 | measured |
| yolov8n_scratch_s2 | 60 | 1246.74 | 0.3463 | measured |
| yolov8s_pre_s0 | 60 | 1486.24 | 0.4128 | measured |

Ultralytics results.csv `time` column is cumulative training-loop wall-clock seconds (not including dataset download, remapping, evaluation-only jobs, or export).

## Deployment package and monitoring

- Target device: Raspberry Pi 5, FP32 ONNX Runtime on CPU vs. INT8 Hailo-8L.
- Pi 5 CPU FP32 latency: mean 1072.96 ms, p95 1075.94 ms, 0.9 FPS, end-to-end 1073.83 ms (device Pi5-CPU).
- Pi 5 + Hailo-8L INT8 latency: mean 32.55 ms, p95 32.58 ms, 30.7 FPS, end-to-end 37.41 ms (device Pi5-Hailo8L).
- Package contents: compiled INT8 `.hef` for the selected run, the 4-class class-to-bin rules in configs/classes.yaml, and the fixed 5-to-1 confidence written in results/operating_point.json
- What a monitor should watch: spike in ask / fall-through rate, class-distribution drift versus the val prior, a rise in low-confidence frames, and camera or lighting faults (including a stuck or dark frame). A monitor must not silently open a lid when the model is unsure.

## Pi 5 val measurement notes (1280 px re-run)

These facts are taken from the saved 1280 px Pi 5 val run JSONs, `results/hailo_compile_info.json`, and the scoring above (1,000 image-level bootstrap resamples, seed 0, frozen `conf = 0.912`). They are not estimated. The earlier 320 px Pi 5 val JSONs are stored in `results/runs_320_bak/` and were not used for these numbers.

- All six Pi 5 run files are `split: val` (227 images). Image sizes in every JSON have max-side **1280 px** and match the Colab PyTorch val JSONs exactly. The TACO test split and `station_test/` have not been read.
- Like-for-like mAP@0.5 on the same 1280 px val images for `yolov8m_pre_s0`: Colab PyTorch FP32 **0.2443** [0.2225, 0.3137]; Pi 5 ONNX FP32 **0.2441** [0.2224, 0.3127]; Pi 5 Hailo INT8 **0.2450** [0.2216, 0.2798]. The INT8 − ONNX gap is **+0.0010**; CIs overlap (does not survive uncertainty). The same holds for YOLOv8n (0.2207 / 0.2205 / 0.2184) and YOLOv8s (0.2302 / 0.2305 / 0.2446).
- At the frozen 5-to-1 threshold `conf = 0.912`, Pi 5 ONNX FP32 ask rates, wrong-bin counts and cost match Colab PyTorch exactly for n, s and m. Hailo INT8 YOLOv8n and YOLOv8s ask on **100%** of items and images (no detection is above 0.912), so the PyTorch-tuned threshold is not score-calibrated for those two HEFs. Hailo YOLOv8m asks on 90.4% of items / 88.1% of images, with 17 wrong-bin events and cost 675 (PyTorch/ONNX: 10 wrong-bin, cost 651).
- Pi 5 environment in the Hailo val JSONs: Raspberry Pi 5 Model B Rev 1.1, Debian GNU/Linux 13 (trixie), kernel 6.18.50+rpt-rpi-2712, HailoRT-CLI 4.23.0, hailo_platform 4.23.0, firmware 4.23.0, device architecture HAILO8L, `throttled=0x0` at start. `pcie_lnksta` was empty, so `pcie_gen` is recorded as unknown. HEFs were compiled with DFC 3.34.0 + Model Zoo 2.19.1 (compile log: optimization level reduced to 0, no GPU).
