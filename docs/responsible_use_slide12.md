# Slide 12, Section 6, and Slide 15 Q&A — draft

Source of every **validation** number: `results/lecture14_summary.md` and `results/operating_point.json`,
computed from the saved Colab val predictions (`results/runs/*__pytorch_fp32_x86__val.json`) plus
the six Pi 5 **1280 px** val run files (`*__onnx_fp32_pi5cpu__val.json` and `*__hailo_int8_pi5__val.json`
for `yolov8n_pre_s0`, `yolov8s_pre_s0`, `yolov8m_pre_s0`), and val-only labels rematerialised from the
official TACO `annotations.json` (SHA-256 matches `configs/benchmark.yaml`). Image sizes in every
Pi 5 val JSON have max-side 1280 px and match the Colab PyTorch val JSONs exactly. The earlier
320 px Pi 5 val JSONs are in `results/runs_320_bak/` and were not used.

Source of every **locked TACO-test** number: `results/taco_test_final.md` /
`results/taco_test_final.json`, scored with the official `eval.metrics.evaluate` and
`python -m eval.collect_results` from the six Pi 5 `--final` files
(`*__onnx_fp32_pi5cpu__test.json` and `*__hailo_int8_pi5__test.json` for `n`, `s`, and `m`).
Each file has `split: test`, 225 images matching `splits/test.txt`, and on-disk 1280 px-max-side
sizes (223 at 1280; two already smaller). `eval.lecture14_summary` is val-only and was not pointed
at `taco_test`. The 5-to-1 operating point was **not retuned**: `yolov8m_pre_s0`, `conf = 0.912`,
`conf_f1 = 0.207`, all from `results/operating_point.json` (`chosen_on: val`). Image-level
bootstrap on both splits uses 1,000 resamples, seed 0. No Colab PyTorch or baseline
`--split test --final` file was uploaded. **`station_test/` has not been read.**

mAP point estimates on val agree with `results/lecture14_summary.md` (selected run 0.2443).
Test mAP point estimates agree with `results/benchmark.csv` (`taco_test_mAP50`).

---

## Slide 12 — Responsible use (one slide, five lines + the project question)

Suggested wording (English, as in Lecture 14). Tighten to five short lines on the slide itself;
keep the numbers exactly as written. The selected run is `yolov8m_pre_s0` (single seed).

**1. The number.** Val mAP@0.5 of YOLOv8m (COCO-init, seed 0) is **0.2443** (*n* = 227 images,
653 boxes; image-level bootstrap 95% CI **[0.2225, 0.3137]**). YOLOv8n pretrained 3-seed mean is
**0.2182 ± 0.0075** (min 0.2098, max 0.2240). Baseline floor: trivial **0.0000**; COCO YOLOv8n
zero-shot **0.0929** [0.0735, 0.1202]. Pretraining vs random-init, and vs both baselines, **survives**
uncertainty (disjoint CIs; 3-seed mean gap +0.0966 exceeds informal 2·SE). YOLOv8n vs s vs m
(**+0.01 to +0.02** mAP) **does not**: their 95% CIs overlap. Like-for-like FP32 vs INT8 on the Pi 5,
now on the same 1280 px val images as Colab, **does not** survive uncertainty (CIs overlap): for
`yolov8m_pre_s0`, Colab PyTorch FP32 is **0.2443** [0.2225, 0.3137], Pi 5 ONNX FP32 is **0.2441**
[0.2224, 0.3127], and Hailo INT8 is **0.2450** [0.2216, 0.2798] (INT8 − ONNX **+0.0010**).
The locked TACO-test reading (*n* = 225 images, 795 boxes; frozen `yolov8m_pre_s0` and
`conf = 0.912`, not retuned) is Pi 5 ONNX FP32 **0.2677** [0.2385, 0.3167] and Hailo INT8
**0.2816** [0.2500, 0.3305] (INT8 − ONNX **+0.0139**; CIs overlap, **does not** survive
uncertainty). The val figures 0.2441 / 0.2450 held up on test (no collapse).

**2. The data.** TACO (Proença & Simões, 2020, CC BY 4.0), 1,500 official images, remapped 60→4 bins,
one grouped-by-upload-session split. Val has only **7 images / 33 boxes** of Refused (~89% broken glass
in the earlier count). In the photos: crowdsourced litter in many outdoor scenes. Not in the photos:
Gewertz Square top-down trays, local Thai packaging, or the contents of opaque cups. Could not be
checked: whether a container is empty or clean; items hidden behind another object.

**3. The mistakes.** Cost rule used on val: **5 × wrong bin + 1 × fall-through** (wrong class or a
spurious lid opening vs asking the user to pick manually). Who bears the cost: a confident wrong lid
is paid by downstream waste workers and a contaminated stream; a fall-through is paid as user friction;
if the station asks too often, the team pays in abandonment. Threshold and split: **conf = 0.912**,
chosen on **val** for `yolov8m_pre_s0` (the max-F1 point was 0.207 and is kept only as `conf_f1`).
Per-class recall at 0.912 (val, 95% CI, PyTorch FP32 `yolov8m_pre_s0`): Recycle **0.070** [0.031, 0.113] (*n*_gt=143);
Waste-to-Energy **0.110** [0.075, 0.150] (*n*_gt=263); General **0.014** [0.000, 0.034] (*n*_gt=214);
Refused **0.000** [0.000, 0.000] (*n*_gt=33, 7 images).

**4. The deployment.** Target: Raspberry Pi 5, FP32 ONNX on CPU vs INT8 Hailo-8L. Package: compiled
`.hef`, the 4-class rules in `configs/classes.yaml`, and the fixed 5-to-1 threshold in
`operating_point.json`. Monitor: a spike in ask / fall-through rate, class-distribution drift versus
the val prior, a rise in low-confidence frames, and camera or lighting faults; never open a lid
silently when the model is unsure. ms/output on Pi 5 for selected run `yolov8m_pre_s0` (inference,
timed_runs = 500, 1280 px val images letterboxed to 640): CPU FP32 ONNX mean **1072.96 ms**
(p50 1072.78, p95 1075.94, **0.93 FPS**; end-to-end mean 1073.83 ms); Hailo-8L INT8 mean
**32.55 ms** (p50 32.55, p95 32.58, **30.7 FPS**; end-to-end mean 37.41 ms). `hailortcli benchmark`
on the same HEF: **31.07 FPS** hw-only / **31.07 FPS** streaming, hw latency 30.41 ms. Device
recorded in the Hailo val JSONs: Raspberry Pi 5 Model B Rev 1.1, Debian 13 (trixie), kernel
6.18.50+rpt-rpi-2712, HailoRT **4.23.0** (CLI, Python, and firmware 4.23.0), architecture HAILO8L,
`throttled=0x0` at start; PCIe generation was **not recorded** (`pcie_lnksta` was empty). HEFs were
compiled with DFC **3.34.0** + Model Zoo **2.19.1** (compile log: optimization level reduced to 0,
no GPU). Training compute: **3.244 hours** (11,678.46 s) summed from the Ultralytics `time` column
over all 8 trained runs, Tesla T4 (training-loop wall-clock only; excludes download, remapping,
and eval-only jobs).

**5. The output.** The model can invent a box or assign a confident wrong class to an unseen item
(10 wrong-bin events remain even at conf 0.912). The user knows because a detection below the
threshold falls through to a manual picker / on-screen prompt, and Refused never opens a lid.
Must not be used for: enforcement, a hazardous-waste safety guarantee, or judging liquid or food
inside an opaque container.

**Project-specific question (on the same slide).**
“mAP of FP32 vs 8-bit at one threshold; at the 5-to-1 threshold, how often is a person asked?”

- FP32 vs INT8 mAP at one threshold (val, `yolov8m_pre_s0`, 1280 px images; mAP itself does not
  depend on the operating threshold):
  - Colab PyTorch FP32: **0.2443** [0.2225, 0.3137]; mAP@0.5:0.95 **0.1811**.
  - Pi 5 ONNX FP32: **0.2441** [0.2224, 0.3127]; mAP@0.5:0.95 **0.1809**.
  - Pi 5 Hailo INT8: **0.2450** [0.2216, 0.2798]; mAP@0.5:0.95 **0.1809**.
  Like-for-like INT8 − ONNX FP32 on the Pi is **+0.0010** mAP@0.5 (CIs overlap; does not survive
  uncertainty). Pi 5 ONNX FP32 matches Colab PyTorch FP32 to about 0.0003 mAP. The true INT8
  quantization drop on this val set is consistent with zero.
- Locked TACO-test, same frozen threshold (Pi 5, 1280 px, *n* = 225 images / 795 boxes; no retuning;
  no Colab PyTorch `--final` test file was uploaded):
  - Pi 5 ONNX FP32: **0.2677** [0.2385, 0.3167]; mAP@0.5:0.95 **0.2058**.
  - Pi 5 Hailo INT8: **0.2816** [0.2500, 0.3305]; mAP@0.5:0.95 **0.2199**.
  Like-for-like INT8 − ONNX FP32 on test is **+0.0139** mAP@0.5 (CIs overlap; does not survive
  uncertainty). Val 0.2441 / 0.2450 held up (test is slightly higher, not a collapse).
- At the 5-to-1 threshold **conf = 0.912** on **val** (not retuned):
  - PyTorch FP32 (Colab) and ONNX FP32 (Pi 5) are identical: a person is asked for **92.0% of
    items** (601/653; 95% CI **[89.6%, 94.2%]**) and on **89.4% of images** (203/227; 95% CI
    **[85.5%, 93.4%]**). That point has 10 wrong-bin events and cost 651. For comparison, the
    older max-F1 threshold **0.207** asks less often (50.2% of items, 52.9% of images) but
    incurs 336 wrong-bin events and cost 2,008.
  - Hailo INT8 (Pi 5, YOLOv8m): **90.4% of items** (590/653; **[87.5%, 92.7%]**) and **88.1% of
    images** (200/227; **[84.1%, 92.1%]**); 17 wrong-bin events, cost 675.
  - Hailo INT8 YOLOv8n and YOLOv8s ask on **100%** of items and images at this same frozen
    threshold (no detection scores above 0.912), even though their mAP matches FP32. The 5-to-1
    threshold was chosen on PyTorch scores and is not score-calibrated for those two HEFs.
- At the same frozen 5-to-1 threshold **conf = 0.912** on **test** (not retuned; *n* = 225 / 795):
  - ONNX FP32 (Pi 5, YOLOv8m): a person is asked for **90.8% of items** (722/795; 95% CI
    **[87.9%, 93.2%]**) and on **91.1% of images** (205/225; 95% CI **[87.1%, 94.2%]**);
    15 wrong-bin events, cost 797. For comparison, `conf_f1 = 0.207` asks less often
    (53.0% of items, 54.7% of images) but incurs 372 wrong-bin events and cost 2,281.
  - Hailo INT8 (Pi 5, YOLOv8m): **90.3% of items** (718/795; **[87.5%, 92.9%]**) and
    **91.6% of images** (206/225; **[87.6%, 95.1%]**); 17 wrong-bin events, cost 803.
    At 0.207: 53.0% of items, 54.7% of images, 343 wrong-bin events, cost 2,136.
  - Hailo INT8 YOLOv8n and YOLOv8s again ask on **100%** of items and images at 0.912
    (no detection scores above 0.912), the same calibration issue as on val.

---

## Section 6 — Responsible use and AI-tool declaration (report outline)

Use the five headings below. Copy val numbers only from `results/lecture14_summary.md` after any
later val re-run (Pi 5 / Hailo). The locked `--final` TACO-test block is below; copy those numbers
only from `results/taco_test_final.md`. Do not retune the threshold or the model on test.

### 6.1 The number
- Headline: 4-class mAP@0.5, *n* images and boxes, image-level bootstrap 95% CI, 3-seed mean ± std
  and min–max where 3 seeds exist, baseline floor (trivial and COCO zero-shot).
- State which gaps survive uncertainty and which do not (see `lecture14_summary.md` § “Which
  differences survive uncertainty”). Say that “survives” is a reporting heuristic (disjoint 95% CIs,
  plus informal 2·SE on 3-seed means), not a formal hypothesis test.
- Model-selection caveat already in the progress report: each trained row uses Ultralytics `best.pt`
  (best val fitness), so val numbers are slightly optimistic. The unbiased reading is the single
  locked TACO-test pass below: for `yolov8m_pre_s0`, Pi 5 ONNX FP32 is **0.2677** [0.2385, 0.3167]
  and Hailo INT8 is **0.2816** [0.2500, 0.3305] (INT8 − ONNX **+0.0139**; CIs overlap). Val
  0.2441 / 0.2450 held up (test is slightly higher; no overfit collapse).

### 6.2 The data
- TACO official annotations, CC BY 4.0, 60→4 mapping in `configs/classes.yaml`, grouped split in
  `splits/` (1,048 / 227 / 225). Flag: Metal bottle cap and Metal lid stay in Waste-to-Energy by
  owner decision (14 Nov 2026) even though metal does not burn.
- What is in the photos vs what is not (Gewertz Square trays, Thai packaging, hidden contents).
- Refused is a small-sample class (val: 7 images, 33 boxes; test: 13 images, 18 boxes — test counts
  may be cited from the already-published dataset table, not from a test evaluation).

### 6.3 The mistakes
- Define wrong_bin and fall_through, including the Refused rule (no lid opens; a non-Refused GT
  matched to Refused is a fall-through; a Refused GT sent to a lid class is a wrong bin; unmatched
  Refused FPs are ignored).
- 5-to-1 is a **policy choice**. Report both `conf_5to1 = 0.912` and `conf_f1 = 0.207` and the
  cost / ask-rate trade-off (table below). Do not claim that 5-to-1 “settles” the threshold.
- Per-class recall + 95% CI at the frozen 5-to-1 threshold.

Val trade-off for `yolov8m_pre_s0` (IoU 0.5, class-agnostic station matching):

| conf | rule | wrong_bin | fall_through | cost | ask rate (item) | ask rate (image) |
|---:|---|---:|---:|---:|---:|---:|
| 0.207 | max mean F1 | 336 | 328 | 2008 | 50.2% | 52.9% |
| 0.500 | intermediate | 133 | 405 | 1070 | 62.0% | 62.6% |
| 0.800 | intermediate | 45 | 517 | 742 | 79.2% | 78.0% |
| 0.912 | 5-to-1 minimum | 10 | 601 | 651 | 92.0% | 89.4% |
| 0.990 | almost never act | 0 | 653 | 653 | 100% | 100% |

(Cost at 0.990 is 653, slightly *above* the 0.912 minimum, because 10 remaining wrong bins at 0.912
cost 50, which is less than asking on the 52 extra items that 0.912 still accepts.)

Locked TACO-test trade-off for the same frozen points (`yolov8m_pre_s0`, *n* = 225 / 795; not retuned):

| conf | runtime | wrong_bin | fall_through | cost | ask rate (item) | ask rate (image) |
|---:|---|---:|---:|---:|---:|---:|
| 0.207 | ONNX FP32 (`conf_f1`) | 372 | 421 | 2281 | 53.0% (421/795) | 54.7% (123/225) |
| 0.207 | Hailo INT8 (`conf_f1`) | 343 | 421 | 2136 | 53.0% (421/795) | 54.7% (123/225) |
| 0.912 | ONNX FP32 (5-to-1, frozen) | 15 | 722 | 797 | 90.8% (722/795) [87.9%, 93.2%] | 91.1% (205/225) [87.1%, 94.2%] |
| 0.912 | Hailo INT8 (5-to-1, frozen) | 17 | 718 | 803 | 90.3% (718/795) [87.5%, 92.9%] | 91.6% (206/225) [87.6%, 95.1%] |

Per-class recall at frozen conf 0.912 on **test** for `yolov8m_pre_s0` (95% CI):

| class | n_gt | ONNX FP32 | Hailo INT8 |
|---|---:|---|---|
| Recycle | 171 | 0.129 [0.076, 0.199] | 0.152 [0.097, 0.222] |
| Waste-to-Energy | 290 | 0.107 [0.063, 0.168] | 0.103 [0.063, 0.164] |
| General | 316 | 0.019 [0.003, 0.042] | 0.019 [0.003, 0.042] |
| Refused | 18 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |

### 6.4 The deployment
- Package contents and monitor list as in Slide 12 item 4. T4 training hours 3.244 h as above.
- Device: Raspberry Pi 5 Model B Rev 1.1, Debian 13 (trixie), kernel 6.18.50+rpt-rpi-2712,
  HailoRT 4.23.0 (CLI / Python / firmware), HAILO8L, `throttled=0x0`. PCIe Gen was not recorded
  (`pcie_lnksta` empty in the val JSONs). HEFs compiled with DFC 3.34.0 + Model Zoo 2.19.1
  (optimization level reduced to 0; no GPU at compile time).
- All rows below are on the same 1280 px val images (227 images / 653 boxes). mAP and ask rates
  from `results/lecture14_summary.md` (1,000 bootstraps, seed 0, frozen `conf = 0.912`). Latency
  from the val run JSONs (timed_runs = 500, e2e n = 222).

| model | runtime | mAP@0.5 (95% CI) | mAP@0.5:0.95 | Δ vs ONNX FP32 | Δ vs Colab PyTorch | ask rate at conf 0.912 (item / image) | wrong_bin / cost | mean / p50 / p95 ms | FPS | e2e mean ms | hailortcli FPS (hw / stream) |
|---|---|---|---:|---:|---:|---|---|---|---:|---:|---|
| YOLOv8n | PyTorch FP32 (Colab) | 0.2207 [0.1949, 0.2554] | 0.1555 | — | — | 96.6% (631/653) / 96.9% (220/227) | 3 / 646 | 7.38 / 7.04 / 10.26 (Colab T4) | 135.44 | 14.93 | — |
| YOLOv8n | ONNX FP32 (Pi 5 CPU) | 0.2205 [0.1951, 0.2558] | 0.1556 | (reference) | −0.0001 | 96.6% (631/653) / 96.9% (220/227) | 3 / 646 | 161.15 / 161.12 / 161.80 | 6.21 | 165.78 | — |
| YOLOv8n | Hailo INT8 (Pi 5) | 0.2184 [0.1923, 0.2522] | 0.1536 | −0.0021 (CIs overlap) | −0.0022 | 100% (653/653) / 100% (227/227) | 0 / 653 | 9.60 / 9.59 / 9.63 | 104.21 | 14.76 | 106.42 / 106.17 (hw 8.08 ms) |
| YOLOv8s | PyTorch FP32 (Colab) | 0.2302 [0.1996, 0.2667] | 0.1669 | — | — | 92.3% (603/653) / 89.9% (204/227) | 15 / 678 | 11.10 / 11.09 / 11.41 (Colab T4) | 90.05 | 18.28 | — |
| YOLOv8s | ONNX FP32 (Pi 5 CPU) | 0.2305 [0.1997, 0.2669] | 0.1669 | (reference) | +0.0003 | 92.3% (603/653) / 89.9% (204/227) | 15 / 678 | 448.44 / 448.30 / 450.47 | 2.23 | 452.33 | — |
| YOLOv8s | Hailo INT8 (Pi 5) | 0.2446 [0.2133, 0.2777] | 0.1812 | +0.0141 (CIs overlap) | +0.0144 | 100% (653/653) / 100% (227/227) | 0 / 653 | 18.72 / 18.73 / 18.76 | 53.43 | 22.64 | 53.82 / 53.82 (hw 16.77 ms) |
| YOLOv8m | PyTorch FP32 (Colab) | 0.2443 [0.2225, 0.3137] | 0.1811 | — | — | 92.0% (601/653) / 89.4% (203/227) | 10 / 651 | 27.43 / 27.38 / 28.37 (Colab T4) | 36.46 | 25.44 | — |
| YOLOv8m | ONNX FP32 (Pi 5 CPU) | 0.2441 [0.2224, 0.3127] | 0.1809 | (reference) | −0.0003 | 92.0% (601/653) / 89.4% (203/227) | 10 / 651 | 1072.96 / 1072.78 / 1075.94 | 0.93 | 1073.83 | — |
| YOLOv8m | Hailo INT8 (Pi 5) | 0.2450 [0.2216, 0.2798] | 0.1809 | +0.0010 (CIs overlap) | +0.0007 | 90.4% (590/653) / 88.1% (200/227) | 17 / 675 | 32.55 / 32.55 / 32.58 | 30.72 | 37.41 | 31.07 / 31.07 (hw 30.41 ms) |

- Say this honestly: after the 1280 px re-run, Pi 5 ONNX FP32 matches Colab PyTorch FP32, and the
  like-for-like INT8 vs ONNX FP32 gap **does not** survive uncertainty on val (it is consistent
  with zero for YOLOv8m). The locked test reading does not change that conclusion (INT8 − ONNX
  **+0.0139**, CIs still overlap). Do not retune `conf`. A remaining deployment issue, not an
  mAP issue: at the frozen PyTorch-tuned threshold 0.912, Hailo YOLOv8n and YOLOv8s ask on 100%
  of items on both val and test because no detection exceeds 0.912 (Hailo NMS scores are not on
  the same scale).

Locked TACO-test table (Pi 5, 1280 px, *n* = 225 images / 795 boxes; frozen `conf = 0.912`;
latency is still the val timing, because the test JSONs did not re-record `timed_runs`):

| model | runtime | test mAP@0.5 (95% CI) | test mAP@0.5:0.95 | Δ vs ONNX FP32 | ask rate at conf 0.912 (item / image) | wrong_bin / cost |
|---|---|---|---:|---|---|---|
| YOLOv8n | ONNX FP32 (Pi 5 CPU) | 0.2095 [0.1849, 0.2488] | 0.1507 | (reference) | 95.3% (758/795) / 94.7% (213/225) | 8 / 798 |
| YOLOv8n | Hailo INT8 (Pi 5) | 0.2212 [0.1954, 0.2568] | 0.1609 | +0.0117 (CIs overlap) | 100% (795/795) / 100% (225/225) | 0 / 795 |
| YOLOv8s | ONNX FP32 (Pi 5 CPU) | 0.2234 [0.1945, 0.2708] | 0.1651 | (reference) | 91.9% (731/795) / 93.3% (210/225) | 19 / 826 |
| YOLOv8s | Hailo INT8 (Pi 5) | 0.2370 [0.2074, 0.2825] | 0.1742 | +0.0137 (CIs overlap) | 100% (795/795) / 100% (225/225) | 0 / 795 |
| YOLOv8m | ONNX FP32 (Pi 5 CPU) | **0.2677** [0.2385, 0.3167] | 0.2058 | (reference) | **90.8%** (722/795) / **91.1%** (205/225) | 15 / 797 |
| YOLOv8m | Hailo INT8 (Pi 5) | **0.2816** [0.2500, 0.3305] | 0.2199 | +0.0139 (CIs overlap) | **90.3%** (718/795) / **91.6%** (206/225) | 17 / 803 |

### 6.5 The output, limits of use, and AI-tool declaration
- What the model can invent (false-positive boxes, confident misclassifications) and how the user
  is told (confidence-gated fall-through + on-screen manual picker; Refused does not open a lid).
- Must not be used for enforcement, a hazardous-waste safety guarantee, or “is it empty / clean?”
  judgements on opaque containers.
- AI-tool declaration: list tools actually used (e.g. this repository’s evaluation scripts, any
  coding assistants, Colab). Do not claim a tool ran an experiment that a person or script ran.

---

## Slide 15 — three Q&A talking points

Be ready to say these in Thai or English. Do not inflate what the current system can do.

### 1. Where should the threshold sit — and does the 5-to-1 cost rule actually settle it?

**No.** 5-to-1 is a policy weight, not a law of nature. On val it does have a clear mathematical
minimum at **conf = 0.912** (cost 651; 10 wrong bins, 601 fall-throughs), but that point asks the
user on **92% of items / 89% of images**. At the older F1 point 0.207 the station asks about half
the time, but it would open the wrong lid 336 times on this val set (cost 2,008). If the ask rate
is this high, people will get annoyed and ignore the station, which defeats the 5-to-1 rule in
practice. Threshold choice is a trade-off between contamination cost and user friction; a
deployed value may sit between 0.207 and 0.912 if the team (or the advisor) accepts more wrong
bins to keep the ask rate usable. Whatever is chosen must be frozen on val before the one test
reading.

ภาษาไทย (พูด): “กฎ 5-ต่อ-1 เป็นนโยบาย ไม่ใช่กฎธรรมชาติ บน val มันเลือก threshold 0.912 ซึ่งถามผู้ใช้ถึง
ประมาณ 92% ของชิ้นขยะ ถ้าถามบ่อยขนาดนี้คนจะเลิกใช้ เราจึงต้องบอกชัดว่านี่คือ trade-off ระหว่างขยะปนกัน
กับความรำคาญของผู้ใช้ ไม่ได้มีค่าเดียวที่ถูกต้อง”

### 2. Who bears the cost on each side?

- **Wrong bin (confident, wrong lid):** downstream recycling / janitorial staff and the waste
  stream (contamination, extra sorting, and for Refused→lid, a possible safety problem).
- **Fall-through (ask the user):** the person at the station (time, friction, social pressure).
- **Asking too often:** the project team (the station is abandoned and the system is not used).
  At conf 0.912 that last risk is already visible in the val ask rate.

ภาษาไทย (พูด): “เปิดฝาผิด คนที่ต้องรับคือคนคัดขยะและสายรีไซเคิล ส่วนถ้าโมเดลไม่มั่นใจแล้วถาม
ผู้ใช้ที่สถานีเป็นคนจ่ายด้วยความรำคาญ ถ้าถามบ่อยจนเลิกใช้ ทีมเราเป็นคนเสีย”

### 3. What must the screen tell the user when the model is unsure — and is “Is it empty?” the right question?

When unsure (score below the frozen threshold, or a Refused / no-lid decision), the screen must
**not fake certainty**. Show a clear manual-picker prompt: name the item classes the user can
choose, and do not open a lid until the user confirms. “Is it empty?” or “Is it clean?” is the
**right question only for opaque containers** (cups, bottles, food boxes), because a top-down RGB
camera cannot see inside; it is **not** a general substitute for every unsure frame. For a
visible object that is simply low-confidence, ask the user to pick the bin (or skip), not whether
it is empty.

ภาษาไทย (พูด): “ตอนโมเดลไม่มั่นใจ หน้าจอต้องไม่ทำเป็นแน่ใจ ต้องให้ผู้ใช้เลือกถังเอง ส่วนคำถาม
‘ว่างไหม / สะอาดไหม’ เหมาะเฉพาะภาชนะทึบที่กล้องมองไม่เข้าไปข้างใน ไม่ใช่คำถามสำหรับทุกกรณีที่โมเดลไม่แน่ใจ”

---

## What is done, and what is still open, after the locked TACO-test reading

The 5-to-1 threshold and the selected run stay frozen. Do not retune `conf` or pick a different
model from test numbers.

1. Optional last training change on val only (e.g. a Refused-focused pass). If skipped, keep the
   current weights and state the small-sample limitation honestly. (Still optional; skipped.)
2. **Done (with a version difference to record).** HEFs were compiled on train-split calibration
   images with Hailo Dataflow Compiler **3.34.0** + Model Zoo **2.19.1** (not the older 3.33.1 /
   2.18 pin). The compile log recorded that optimization level was reduced to 0 because no GPU
   was available. Record those actual versions; do not write 3.33.1 / 2.18.
3. **Done, on val only, and re-run at 1280 px.** `predict_onnx --run all` and `predict_hailo --run all`
   were first run on 320 px thumbnails (those JSONs are in `results/runs_320_bak/`) and then
   re-run on the official 1280 px val images. The six current `*__val.json` files in
   `results/runs/` are the 1280 px val runs (HailoRT 4.23.0). Image sizes match the Colab
   PyTorch val JSONs. Optional `eval.pi_e2e_camera` has not been run.
4. **Done, on val only.** The 1280 px val JSON files were scored with
   `python -m eval.lecture14_summary --labels-dir data/taco4/labels --curves-dir results/curves --bootstrap 1000`
   and `python -m eval.collect_results && python -m eval.make_charts`. The operating point was
   **not** retuned (`yolov8m_pre_s0`, `conf = 0.912`).
5. Decide on `station_test/` (capture and label a small real-station set, or write it as deferred).
   Still open: **`station_test/` has not been read.**
6. **Done, for the Pi 5 ONNX FP32 and Hailo INT8 rows only (the Step 4 locked reading).**
   `predict_hailo --run all --split test --final` and `predict_onnx --run all --split test --final`
   were run once on the 225 full-res `taco_test` images. The six `*__test.json` files were scored
   with `eval.metrics.evaluate` (1,000 bootstraps, seed 0, frozen `conf = 0.912`) and
   `python -m eval.collect_results`. Numbers are in `results/taco_test_final.md`. Do not retune.
   Still optional / not uploaded: `python -m eval.baselines --split test --final` and
   `python -m eval.predict_pytorch --run all --split test --final` (Colab PyTorch and the two
   baselines have no test JSON yet). After those, if ever run, add them to the test table;
   still do not retune.
