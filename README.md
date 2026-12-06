# Bin-level waste detection for a guided-sorting station: YOLOv8 on TACO, FP32 vs Hailo-8L INT8

A person shows an item to a top-down camera and the station says which bin to use. This repository
trains and evaluates the detector (YOLOv8, 4 bin-level classes) and benchmarks it on a
Raspberry Pi 5 + AI HAT+ (Hailo-8L). It is the completed **2102666** term-project code and
locked results. All headline numbers below are copied from files in `results/`; none are estimates.

## Frozen deployment choice and locked test (2102666)

- **Frozen model:** `yolov8m_pre_s0` (best COCO-initialised run by val mAP@0.5).
- **Frozen 5-to-1 threshold:** `conf = 0.912`, chosen once on **val** (`results/operating_point.json`).
  Cost is `5 × wrong_bin + 1 × fall_through`. The older max-mean-F1 threshold `conf_f1 = 0.207` is
  stored for comparison only and was not used to retune test.
- **Tool versions actually used:** Hailo Dataflow Compiler **3.34.0**, Hailo Model Zoo **2.19.1**
  (`results/hailo_compile_info.json`); HailoRT **4.23.0** (CLI, `hailo_platform`, and firmware) on a
  Raspberry Pi 5 Model B Rev 1.1 + Hailo-8L, `throttled=0x0` (`results/lecture14_summary.md`).

### Locked `taco_test` reading (225 images / 795 boxes, 1280 px, `--split test --final`)

Source: `results/taco_test_final.md` and the `taco_test_mAP50` columns of `results/benchmark.csv`.
The 5-to-1 threshold was **not** retuned on test. Latency/FPS below are the 1280 px **val** timings
(50 warm-up + 500 timed runs, batch 1) in `results/lecture14_summary.md` / `results/benchmark.csv`;
the test JSONs do not include a new timing block.

| Runtime (YOLOv8m) | mAP@0.5 (95% CI) | Item ask rate @ 0.912 | Image ask rate @ 0.912 | Wrong-bin / cost |
|---|---|---|---|---|
| Pi 5 ONNX FP32 | **0.2677** [0.2385, 0.3167] | **90.8%** (722/795) | 91.1% (205/225) | 15 / 797 |
| Pi 5 Hailo INT8 | **0.2816** [0.2500, 0.3305] | **90.3%** (718/795) | 91.6% (206/225) | 17 / 803 |

The INT8 − ONNX mAP gap is **+0.0139**; the 95% CIs overlap, so the gap does not survive uncertainty.
YOLOv8n and YOLOv8s test rows are in `results/taco_test_final.md` (same locked threshold; INT8 n and s
ask on 100% of items because no detection on those two HEFs scored ≥ 0.912).

### Pi 5 1280 px val latency (same frozen model)

| Runtime | Mean latency | FPS | End-to-end |
|---|---:|---:|---:|
| Pi 5 CPU, ONNX FP32 | 1072.96 ms | **0.9** (0.932 as 1000/mean) | 1073.83 ms |
| Pi 5 + Hailo-8L, INT8 | 32.55 ms | **30.7** | 37.41 ms |

Like-for-like val mAP@0.5 on the same 1280 px images (`results/lecture14_summary.md`): Colab PyTorch
FP32 **0.2443**, Pi 5 ONNX FP32 **0.2441**, Pi 5 Hailo INT8 **0.2450** (INT8 − ONNX **+0.0010**, CIs overlap).

Slide 12 write-up: [`docs/responsible_use_slide12.md`](docs/responsible_use_slide12.md).

## Scope: what this repo is, and what is deferred

**In scope for 2102666 (this repository):** the 4-class YOLOv8 detector, val experiments
(baselines, pretrained vs random-init, model size, FP32 vs INT8), the Pi 5 + Hailo-8L deployment
benchmark, and the single locked `taco_test` reading.

**Deferred to the senior project (not scored here):** `station_test/` (own station-camera photos)
is a placeholder only (`README.md` + empty `images/` and `labels/` `.gitkeep` files). Station
columns in `results/benchmark.csv` are left empty. No `--split station --final` reading has been
run, and no kiosk / `station-ui` code lives in this repo.

## Trained weights

The trained YOLOv8 weights from the Colab progress runs (`models.zip`, 134.6 MB) are attached to the
[v0.1-progress release](https://github.com/jordipck/smart-bin-waste-detector/releases/tag/v0.1-progress).

```
gh release download v0.1-progress -R jordipck/smart-bin-waste-detector -p models.zip
```

Validation results from those Colab runs are also in [`colab_results/`](colab_results/).
ONNX (`.onnx`) and Hailo (`.hef`) binaries are **not** committed: YOLOv8m ONNX is ~99 MiB
(over GitHub's 50 MB warning). Compile them with the steps below, or copy them onto the Pi 5
alongside this repo.

## Experiments

| # | Experiment | Runs | How |
|---|---|---|---|
| 1 | Trivial baseline | `baseline_trivial` | One box per image: the mean training box (normalised xywh), majority training class, confidence 1 |
| 2 | Simple baseline | `baseline_coco` | COCO-pretrained YOLOv8n, no fine-tuning; bottle, wine glass → Recycle; cup, fork, knife, spoon → Waste-to-Energy; cell phone → Refused; all else dropped |
| 3 | Comparison 1 (main): pretrained vs random init | `yolov8n_pre_s0..2`, `yolov8n_scratch_s0..2` | Same data, recipe and epoch budget; seeds 0, 1, 2; mean and sample std reported |
| 4 | Comparison 2: FP32 vs INT8 | frozen run `yolov8m_pre_s0` | PyTorch x86 and ONNX on Pi 5 CPU vs Hailo-8L INT8, same 1280 px images, same `conf = 0.912` chosen on val |
| 5 | Comparison 3: model size | `yolov8{n,s,m}_pre_s0` | Same recipe; FP32 first, then Hailo INT8; val mAP@0.5, latency and FPS on Pi 5 + Hailo-8L, model size |

Training recipe (one for every trained run, `configs/benchmark.yaml`): imgsz 640, **60 epochs**, early stopping off,
batch 16, SGD with momentum 0.937, lr0 0.01, cosine schedule to 1% of lr0, 3 warm-up epochs, weight decay 0.0005.
Lighting augmentation: HSV (h 0.015, s 0.7, v 0.6), random brightness/contrast (limits 0.4, p 0.5), random gamma
(50–150, p 0.3), CLAHE (p 0.1); geometric augmentation at Ultralytics defaults.

Total training-loop wall-clock on a Tesla T4: **3.244 hours** summed over the eight `*_results.csv` files
(`results/lecture14_summary.md`).

**Model selection:** each trained row uses `best.pt` (Ultralytics picks the epoch with the best val fitness), so val
numbers are slightly optimistic; the same rule holds for every arm. The unbiased number is the locked TACO-test
reading above.

## Data

TACO: 1,500 images, 4,784 boxes, 60 categories (official `annotations.json`, pinned commit and SHA-256 in
`configs/benchmark.yaml`). **Mapping** (`configs/classes.yaml`; owner decision, 14 Nov 2026): all 60 TACO
categories are mapped to 4 bins, so nothing is dropped. `Food Can` (capital C) and TACO's own `Plastic glooves`
are the spellings in the file.

| Bin class | Boxes (all splits) | Largest sources |
|---|---|---|
| Recycle | 996 | Clear plastic bottle 285, Drink can 229, Glass bottle 104, Pop tab 99, ... Scrap metal 20, Glass cup 6, Toilet tube 5 |
| Waste-to-Energy (RDF) | 1,775 | Plastic film 451, Other plastic wrapper 260, Plastic bottle cap 209, Plastic straw 157, ... Polypropylene bag 3 |
| General | 1,848 | Cigarette 667, Unlabeled litter 517, Other plastic 273, Styrofoam piece 112, Aluminium foil 62, ... |
| Refused | 165 | Broken glass 138, Aerosol 10, Food waste 8, Aluminium blister pack 6, Battery 2, Carded blister pack 1 |

**Flag:** Metal bottle cap (80) and Metal lid (10) stay in Waste-to-Energy although metal does not burn (owner decision).
General is 36% Cigarette (667 of 1,848) and 28% Unlabeled litter (517); its median box is about 13 px at 640.

**Split** (`splits/*.txt`, made once with `tools.make_split_grouped`). Whole **upload sessions** are assigned to
one split. `splits/groups.json` records the session of every image, and a unit test checks that no session spans
two splits. Counts after download: `results/dataset_counts.md`.

| | train | val | TACO test | total |
|---|---|---|---|---|
| Images | 1,048 | 227 | 225 | 1,500 |
| Recycle boxes / images | 682 / 380 | 143 / 88 | 171 / 93 | 996 / 561 |
| Waste-to-Energy boxes / images | 1,222 / 687 | 263 / 151 | 290 / 142 | 1,775 / 980 |
| General boxes / images | 1,318 / 519 | 214 / 102 | 316 / 117 | 1,848 / 738 |
| Refused boxes / images | 114 / 19 | 33 / 7 | 18 / 13 | 165 / 39 |
| All boxes | 3,336 | 653 | 795 | 4,784 |

**Refused** is kept as a class. The headline metric is the 4-class mAP@0.5; `val_mAP50_3cls` (Recycle,
Waste-to-Energy, General) is reported alongside. Only 7 val images contain Refused, and 138 of its 165 boxes
are broken glass in 15 photos, so its AP is very noisy.

Images are stored upright (EXIF rotation applied, EXIF removed) and downscaled to **1280 px** on the longer side
(training is at 640). Labels are normalised, so this does not change them. An earlier Pi 5 pass on 320 px
thumbnails is kept only as a backup in `results/runs_320_bak/` (gitignored) and is **not** used in any table.

## Protected test sets

- `--split` defaults to `val` in every evaluation script. `--split test` (TACO test) and `--split station`
  refuse to run without `--final`, and each final reading is appended to `results/final_reads.log`. A second
  reading of the same split by the same script is refused unless `ALLOW_REREAD=1` is set, which must be reported.
- The trainer is given train and val only (the generated Ultralytics data file has no test entry).
- The Hailo calibration set is sampled from train; the script aborts if any calibration image also occurs
  in val or test (by name or by file content).
- The locked `taco_test` reading is already done (see above). `station_test/` stays unread.

## Layout

```
configs/    benchmark.yaml (all settings, run list)   classes.yaml (class names, TACO mapping, COCO mapping)
splits/     train.txt val.txt test.txt split_meta.json groups.json   (committed; never regenerate)
notebooks/  progress_runs.ipynb                       Colab, top to bottom
tools/      download_taco.py  remap_labels.py  make_split_grouped.py  count_table.py  pack_for_pi.py
train/      train_runs.py
eval/       common.py  metrics.py  baselines.py  hailo_engine.py
            predict_pytorch.py  predict_onnx.py  predict_hailo.py  pi_e2e_camera.py
            select_operating_point.py  lecture14_summary.py  collect_results.py  make_charts.py  make_report.py
export/     export_onnx.py
hailo/      make_calib_set.py  compile_hef.py
station_test/  placeholder only (deferred to the senior project)
results/    benchmark.csv  lecture14_summary.*  taco_test_final.*  operating_point.json
            progress_table.csv/.md  progress_report.md  dataset_counts.*  chart_a..d_*.png
            hailo_compile_info.json  curves/  (raw results/runs/ are gitignored)
docs/       responsible_use_slide12.md  A_pi_smoke_test.md
            final_report/2102666_Final_Report_6630261121.md
tests/      test_pipeline.py  test_lecture14.py
```

## Live demo

`demo/` is a Gradio web app (CPU, ONNX FP32) for the presentation: give it any photo (upload, webcam, URL, text search) and it
draws the boxes, shows the station decision (bin or UNSURE at the 0.912 threshold, slider and a 0.207 button), the raw top
detection and the inference time. Start it with `python demo/app.py` (prints a public link). Setup for a Mac, Colab and the
Pi 5 + Hailo-8L (optional): [`demo/README.md`](demo/README.md). Scripts to record the backup presentation video (not the MP4 itself) are in [`demo/backup-video/`](demo/backup-video/).

## Reproduction

Unit tests (no Hailo hardware required):

```bash
pip install -r requirements-x86.txt   # or use an env that already has pytest, numpy, PyYAML
python -m pytest tests -q             # 33 tests
```

### 0. Validation mAP without a Pi or Hailo (Colab CPU runtime or any PC, about 15 minutes)

Re-scores the three deployed models (YOLOv8n/s/m, seed 0) on the 227 validation images with the same ONNX files,
letterbox, NMS and evaluator as the Pi 5 ONNX FP32 row. Weights come from the `v0.1-progress` release. The test split
is not read. In a Colab cell (prefix each line with `!`, and `%cd` for the cd) or a shell:

```bash
git clone https://github.com/jordipck/smart-bin-waste-detector.git && cd smart-bin-waste-detector
pip install -r requirements.txt
python -m tools.download_taco                 # TACO images and annotations; re-run if some images fail
sed -i 's/confirmed: false/confirmed: true/' configs/classes.yaml   # the mapping in the file is the final one
python -m tools.remap_labels --write          # 4-class labels and the committed split lists
python -m eval.reproduce_val --run all --fetch-weights
```

Expected output (bootstrap CI over images, 1,000 resamples; the last digit can differ on another CPU):

```text
[val] yolov8n_pre_s0 ONNX FP32 mAP@0.5 = 0.2205 ... | reference (Pi 5) 0.2205
[val] yolov8s_pre_s0 ONNX FP32 mAP@0.5 = 0.2305 ... | reference (Pi 5) 0.2305
[val] yolov8m_pre_s0 ONNX FP32 mAP@0.5 = 0.2440 ... | reference (Pi 5) 0.2441
```

Predictions go to `results/repro/` (gitignored), so the Pi 5 run files are never overwritten.

### Extra seeds and learning-rate sweep (validation only), and the report figures

**Status (6 Dec 2026).** Only YOLOv8s seeds 1 and 2 finished (validation only, Colab Tesla T4, resumed from checkpoints after preemptions). YOLOv8m seeds 1 and 2 and the YOLOv8n learning-rate sweep were not completed because free Colab GPU sessions kept being preempted, so no results from them exist and the report does not use any. `python -m tools.ingest_extra_runs --src extra_outputs --no-report` ingests what exists.

`notebooks/extra_runs_colab.ipynb` trains seeds 1 and 2 of YOLOv8s and YOLOv8m, then a YOLOv8n learning-rate sweep
(lr0 0.003 and 0.03, pretrained and random init, `sweep_runs` in `configs/benchmark.yaml`), and saves each run to Drive.
It never reads the test split or re-runs `eval.select_operating_point`; runs marked `post_selection` cannot change
the frozen choice. Bring the downloaded `extra_outputs.zip` into the tables and rebuild the report with
`python -m tools.ingest_extra_runs --src extra_outputs.zip`. `notebooks/report_figures.ipynb` (executed) redraws the
report figures and the Table 6 breakdown from saved validation results.

### 1. Colab (T4) — training and PyTorch val

Upload the repo to Drive, open `notebooks/progress_runs.ipynb`, run top to bottom.
It stops once, after the mapping report, until you set `CONFIRM_MAPPING = True`. The same steps by hand:

```bash
pip install -r requirements-colab.txt && python -m pytest tests -q
python -m tools.download_taco                 # resumable; re-run if some images fail
python -m tools.remap_labels                  # dry run: mapping check and counts. Read it.
#   set remap.confirmed: true in configs/classes.yaml
python -m tools.remap_labels --write
python -m tools.count_table                   # results/dataset_counts.csv / .md
python -m eval.baselines                      # experiment 1
python -m eval.predict_pytorch --run baseline_coco      # experiment 2
python -m train.train_runs --run yolov8n_pre_s0
python -m eval.predict_pytorch --run yolov8n_pre_s0
python -m eval.collect_results
# then train + predict + collect for:
#   yolov8n_scratch_s0, yolov8n_pre_s1, yolov8n_scratch_s1, yolov8n_pre_s2, yolov8n_scratch_s2,
#   yolov8s_pre_s0, yolov8m_pre_s0
python -m eval.select_operating_point         # writes conf = 0.912 (5-to-1) and conf_f1 = 0.207
python -m eval.lecture14_summary              # val only; refuses --split test
python -m export.export_onnx --run all
python -m eval.collect_results && python -m eval.make_charts && python -m eval.make_report
```

If `data/taco4` labels are not built, `lecture14_summary` can prepare them from the official annotations:

```bash
python -m eval.lecture14_summary --prepare-labels \
  --annotations data/taco4/annotations.json --labels-dir data/taco4/labels
python -m eval.select_operating_point --labels-dir data/taco4/labels --runs-dir results/runs
python -m eval.lecture14_summary --labels-dir data/taco4/labels --curves-dir results/curves --bootstrap 1000
```

### 2. Hailo conversion (x86 Linux with Dataflow Compiler 3.34.0 + Model Zoo 2.19.1)

These are the versions that produced `models/hef/*.hef` and `results/hailo_compile_info.json`.
(Do not use the 5.x DFC branch, which targets Hailo-10H.)

```bash
# Model Zoo 2.19.1, used with DFC 3.34.0
python -m hailo.make_calib_set                # train images only (1,024 files)
python -m hailo.compile_hef --run all         # models/hef/<run>.hef
```

The Model Zoo `.alls` scripts were used unchanged. The compile log records that **optimization level was
reduced to 0 because no GPU was available** on the compile machine; that is a real limitation of this
build, not a hidden setting. The zoo's YOLOv8m script also enables post-quantization fine-tuning;
YOLOv8n and YOLOv8s use the default flow.

### 3. Raspberry Pi 5 + Hailo-8L (val, then the locked test)

First time: `docs/A_pi_smoke_test.md` (OS choice, `hailo-all`, live demo).

`eval/hailo_engine.py` already contains the HailoRT **4.23.0** `activate()` / `deactivate()` fix:
`InferModel.configure()` only loads the HEF; `activate()` opens the PCIe DMA streams in place and
returns `None` (it is not a context manager). `close()` calls `deactivate()` before exiting the
configure context. Without `activate()`, `run()` fails with `HAILO_STREAM_NOT_ACTIVATED`.

```bash
# on the PC
python -m tools.pack_for_pi                   # code, configs, ONNX + HEF, val images (no test images)
scp pi_bundle.tar pi@<address>:~
# on the Pi
tar -xf pi_bundle.tar && cd wastebin-hailo-bench
sudo apt install python3-opencv python3-yaml python3-picamera2 python3-numpy
python3 -m venv --system-site-packages ~/venv-bench && source ~/venv-bench/bin/activate
pip install -r requirements-pi.txt
python -m eval.predict_hailo --run all        # INT8 on the Hailo-8L (~2 min)
python -m eval.predict_onnx --run all         # FP32 on the Pi CPU (YOLOv8m is ~10–12 min)
# copy results/runs/* back to the PC, then
python -m eval.collect_results && python -m eval.lecture14_summary
python -m eval.make_charts && python -m eval.make_report
```

Use **1280 px** val images (max-side), matching Colab. Do not score the 320 px thumbnail backup.

Locked test (already run once; a second `--final` is refused):

```bash
# after packing test images onto the Pi (tools.pack_for_pi --final)
python -m eval.predict_hailo --run all --split test --final
python -m eval.predict_onnx --run all --split test --final
# copy *.__test.json back; then on the PC, collect_results fills taco_test_* columns
```

## Outputs

- `results/benchmark.csv`: every row (baselines, YOLOv8n seeds, s, m, and ONNX / Hailo deploy rows)
  with val, TACO-test and station-test columns, latency, FPS, model size, `status` and `notes`.
- `results/lecture14_summary.md` / `.json`: Lecture 14 responsible-use numbers on **val only**
  (mAP with n and 95% CI, 3-seed spread, baseline floor, which gaps survive uncertainty, per-class
  recall, 5-to-1 ask rate, T4 training hours, Pi 5 latency). Do not point it at test or station.
- `results/taco_test_final.md` / `.json`: locked test-set reading (mAP, ask rates, val vs test).
- `results/operating_point.json`: selected run, 5-to-1 `conf` / `conf_5to1`, ask rates, and `conf_f1`.
- `results/hailo_compile_info.json`: DFC / Model Zoo versions and compile-log warnings per HEF.
- `results/chart_a..d_*.png`: baselines and pretrained vs random; FP32 vs INT8 by size; latency by device; mAP vs latency.
- `results/progress_table.csv` / `.md` and `results/progress_report.md`: assembled val tables and recipe text.
- `results/dataset_counts.csv` / `.md`: images and boxes per class per split.
- `docs/responsible_use_slide12.md`: Slide 12, Section 6 outline, and Q&A talking points.
- `docs/final_report/2102666_Final_Report_6630261121.md`: 2102666 final term-project report.

Column notes: `precision` is FP32/INT8; the detection metrics are `val_precision` and `val_recall`, measured at
`conf_threshold` (the frozen 5-to-1 point). mAP uses score threshold 0.001. `latency_*` and `fps` are inference
only (50 warm-up + 500 timed runs, batch 1); on Hailo this includes the Hailo NMS that HailoRT runs on the Pi CPU.
`e2e_latency_ms` adds pre- and post-processing.

## How comparability is enforced

- One evaluator (`eval/metrics.py`, Ultralytics/COCO conventions) scores every row inside `collect_results`,
  including both baselines. A run file made with different eval settings, or missing any image, is rejected.
- One pre/post-processing path: every runtime uses the same letterbox and the same per-class NMS rule
  (IoU 0.7); the Hailo NMS thresholds are set at run time from the same config.
- Image-level bootstrap 95% CIs use 1,000 resamples, seed 0. A difference is said to “survive uncertainty”
  only when the CIs are disjoint (and, for 3-seed arms, the mean gap also exceeds an informal 2·SE). That is
  a reporting heuristic, not a formal hypothesis test.

## Versions

| Component | Version |
|---|---|
| Ultralytics | 8.4.14 |
| PyTorch | Colab's build (saved to `colab_results/results/colab_pip_freeze.txt`); 2.9.1 in `requirements-x86.txt` |
| ONNX / onnxslim / ONNX Runtime | 1.20.1 / 0.1.85 / 1.24.1, opset 11 |
| albumentations | 2.0.8 |
| Hailo Model Zoo / Dataflow Compiler | **2.19.1 / 3.34.0** (used; not the 5.x branch, which targets Hailo-10H) |
| HailoRT on the Pi | **4.23.0** (CLI, Python package, and firmware), recorded in every Hailo run file |
| TACO annotations | commit 70479ad, SHA-256 in `configs/benchmark.yaml` |

## Quantization, stated correctly

Post-training quantization converts FP32 weights and activations to 8-bit integers using value ranges measured on
a calibration set from the training split. It removes no neurons (that is pruning). The accuracy change comes from
rounding and clipping error.

## Citations and licences

- Proença, P. F., & Simões, P. (2020). *TACO: Trash Annotations in Context for Litter Detection.* arXiv:2003.06975.
  Dataset: http://tacodataset.org, licence CC BY 4.0. Images are downloaded from the URLs in the official annotations.
- Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8* (software, AGPL-3.0). https://github.com/ultralytics/ultralytics
- Hailo Model Zoo v2.19.1 and Hailo Dataflow Compiler v3.34.0. https://github.com/hailo-ai/hailo_model_zoo
