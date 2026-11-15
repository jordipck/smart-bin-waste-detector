# Bin-level waste detection for a guided-sorting station: YOLOv8 on TACO, FP32 vs Hailo-8L INT8

## Trained weights

The trained YOLOv8 weights from the Colab progress runs (`models.zip`, 134.6 MB) are attached to the
[v0.1-progress release](https://github.com/jordipck/smart-bin-waste-detector/releases/tag/v0.1-progress).
Download them with:

```
gh release download v0.1-progress -R jordipck/smart-bin-waste-detector -p models.zip
```

Validation results from those runs are in [`colab_results/`](colab_results/).


A person shows an item to a top-down camera and the station says which bin to use. This repository trains
and evaluates the detector (YOLOv8, 4 bin-level classes) and benchmarks it on a Raspberry Pi 5 + AI HAT+
(Hailo-8L, 13 TOPS).

**Current state: no model has been trained and no accuracy or latency number exists yet.**
`results/benchmark.csv` and `results/progress_table.csv` list every row as `pending` with what it needs.
The only real numbers so far are dataset counts, taken from the TACO annotations file (section "Data").

## Scope

- Task: object detection, **YOLOv8 only** (n, s, m).
- Classes: 0 Recycle, 1 Waste-to-Energy (RDF), 2 General, 3 Refused (food waste, hazardous/e-waste; no lid opens).
- Train/val data: TACO official annotations, remapped to the 4 classes.
- Progress numbers come from **val**. The TACO test split and the optional station test set are protected.

## Experiments

| # | Experiment | Runs | How |
|---|---|---|---|
| 1 | Trivial baseline | `baseline_trivial` | One box per image: the mean training box (normalised xywh), majority training class, confidence 1 |
| 2 | Simple baseline | `baseline_coco` | COCO-pretrained YOLOv8n, no fine-tuning; bottle, wine glass -> Recycle; cup, fork, knife, spoon -> Waste-to-Energy; cell phone -> Refused; all else dropped |
| 3 | Comparison 1 (main): pretrained vs random init | `yolov8n_pre_s0..2`, `yolov8n_scratch_s0..2` | Same data, recipe and epoch budget; seeds 0, 1, 2; mean and sample std reported |
| 4 | Comparison 2: FP32 vs INT8 | best fine-tuned run | PyTorch x86 and ONNX on Pi 5 CPU vs Hailo-8L INT8, same images, same confidence threshold chosen on val |
| 5 | Comparison 3: model size | `yolov8{n,s,m}_pre_s0` | Same recipe; FP32 first, then Hailo INT8; val mAP@0.5, latency and FPS on Pi 5 + Hailo-8L, model size. Single-seed unless the commented seeds in the config are enabled |

Training recipe (one for every trained run, `configs/benchmark.yaml`): imgsz 640, **60 epochs**, early stopping off,
batch 16, SGD with momentum 0.937, lr0 0.01, cosine schedule to 1% of lr0, 3 warm-up epochs, weight decay 0.0005.
Lighting augmentation: HSV (h 0.015, s 0.7, v 0.6), random brightness/contrast (limits 0.4, p 0.5), random gamma
(50-150, p 0.3), CLAHE (p 0.1); geometric augmentation at Ultralytics defaults.

**About the 60 epochs.** The limit is 2 hours per run on a free Colab T4 and the same budget must hold for
n, s and m. 60 is an estimate sized for YOLOv8m with about 1,030 training images; it was not timed on a T4.
After 3 epochs every run prints a `[timing]` line with its measured s/epoch and projected run time. If YOLOv8m would exceed 2 hours, lower `train.epochs` and retrain **all**
runs, because the epoch budget must be equal across the comparisons.

**If training is too slow** (the `[timing]` line says `[WARNING]`; limits in `train.timing_check`): stop, delete
`runs/train/<run>/`, lower `train.epochs` (and `patience` to the same value) in `configs/benchmark.yaml` for **all** runs,
and start again. Never mix epoch budgets inside one comparison.

**Speed settings (review fixes F4, F5):** `cache: disk` stores decoded images as .npy next to them (about 5 GB on
/content; deterministic, unlike `ram`). The numpy NMS keeps the 3,000 best candidates before NMS (as Ultralytics does with
max_nms), for every FP32 row alike.

**Model selection:** each trained row uses `best.pt` (Ultralytics picks the epoch with the best val fitness), so val numbers
are slightly optimistic; the same rule holds for every arm. The unbiased number is the one TACO-test reading at the end.

## Data

TACO: 1,500 images, 4,784 boxes, 60 categories (official `annotations.json`, pinned commit and SHA-256 in the config).

**Mapping** (`configs/classes.yaml`; decided by the owner on 14 Nov 2026, review fix F3). All 60 TACO categories
are mapped, so nothing is dropped and no image is left out. (Before F3, 132 boxes were dropped, but those objects
stayed in the photos without a box and would have been learned as background.) `Food Can` (capital C) and TACO's own
`Plastic glooves` are the spellings in the file.

| Bin class | Boxes (all splits) | Largest sources |
|---|---|---|
| Recycle | 996 | Clear plastic bottle 285, Drink can 229, Glass bottle 104, Pop tab 99, ... Scrap metal 20, Glass cup 6, Toilet tube 5 |
| Waste-to-Energy (RDF) | 1,775 | Plastic film 451, Other plastic wrapper 260, Plastic bottle cap 209, Plastic straw 157, ... Polypropylene bag 3 |
| General | 1,848 | Cigarette 667, Unlabeled litter 517, Other plastic 273, Styrofoam piece 112, Aluminium foil 62, ... |
| Refused | 165 | Broken glass 138, Aerosol 10, Food waste 8, Aluminium blister pack 6, Battery 2, Carded blister pack 1 |

**Flag:** Metal bottle cap (80) and Metal lid (10) stay in Waste-to-Energy although metal does not burn (owner decision).
General is 36% Cigarette (667 of 1,848) and 28% Unlabeled litter (517); its median box is about 13 px at 640.

**Split** (`splits/*.txt`, made once with `tools.make_split_grouped`, review fix F1). Whole **upload sessions** are
assigned to one split: Flickr-hosted images are grouped by Flickr photo id (a gap of more than 10,000 starts a new
session), OpenLitterMap images by their upload folder. In a split by image, 89% of val/test images shared a session
(same street, wall or table) with train images. `splits/groups.json` records the session of every image, and a unit
test checks that no session spans two splits. Counts assume every image downloads; `tools.count_table` writes the
real table (`results/dataset_counts.md`) after the download.

| | train | val | TACO test | total |
|---|---|---|---|---|
| Images | 1,048 | 227 | 225 | 1,500 |
| Recycle boxes / images | 682 / 380 | 143 / 88 | 171 / 93 | 996 / 561 |
| Waste-to-Energy boxes / images | 1,222 / 687 | 263 / 151 | 290 / 142 | 1,775 / 980 |
| General boxes / images | 1,318 / 519 | 214 / 102 | 316 / 117 | 1,848 / 738 |
| Refused boxes / images | 114 / 19 | 33 / 7 | 18 / 13 | 165 / 39 |
| All boxes | 3,336 | 653 | 795 | 4,784 |

**Refused** (owner decision F2): kept as a class. The headline metric is the 4-class mAP@0.5; `val_mAP50_3cls`
(Recycle, Waste-to-Energy, General) is reported alongside, from the same runs. Only 7 val images contain Refused, and
138 of its 165 boxes are broken glass in 15 photos, so its AP is very noisy.

Images are stored upright (EXIF rotation applied, EXIF removed) and downscaled to 1280 px on the longer side
(originals are about 3,000 px; training is at 640). Labels are normalised, so this does not change them.

## Protected test sets

- `--split` defaults to `val` in every evaluation script. `--split test` (TACO test) and `--split station`
  refuse to run without `--final`, and each final reading is appended to `results/final_reads.log`. A second
  reading of the same split by the same script is refused (review fix F6) unless `ALLOW_REREAD=1` is set, which must be reported.
- The trainer is given train and val only (the generated Ultralytics data file has no test entry).
- The Hailo calibration set is sampled from train; the script aborts if any calibration image also occurs
  in val or test (by name or by file content).
- `station_test/` is optional. While it is empty, station columns stay `pending`.

## Layout

```
configs/    benchmark.yaml (all settings, run list)   classes.yaml (class names, TACO mapping, COCO mapping)
splits/     train.txt val.txt test.txt split_meta.json groups.json   (committed; never regenerate)
notebooks/  progress_runs.ipynb                       Colab, top to bottom
tools/      download_taco.py  remap_labels.py  make_split_grouped.py (make_split.py: old, by image, unused)  count_table.py  pack_for_pi.py
train/      train_runs.py
eval/       common.py (shared pre/post-processing)  metrics.py (the one evaluator)  baselines.py
            predict_pytorch.py  predict_onnx.py  predict_hailo.py  pi_e2e_camera.py
            select_operating_point.py  collect_results.py  make_charts.py  make_report.py
export/     export_onnx.py
hailo/      make_calib_set.py  compile_hef.py
station_test/  images/ labels/                        optional own photos
results/    benchmark.csv  progress_table.csv/.md  dataset_counts.csv/.md  charts  curves/  runs/
docs/       A_pi_smoke_test.md
tests/      test_pipeline.py
```

## This weekend: order of commands

### 1. Colab (T4)

Upload `wastebin-hailo-bench-patched.zip` (not unzipped) to `MyDrive/wastebin_v2/`, open `notebooks/progress_runs.ipynb`
in Colab, run top to bottom.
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
python -m train.train_runs --run yolov8n_pre_s0         # first real run
python -m eval.predict_pytorch --run yolov8n_pre_s0
python -m eval.collect_results                # results/progress_table.csv, benchmark.csv
# then, in this order, train + predict + collect for each:
#   yolov8n_scratch_s0, yolov8n_pre_s1, yolov8n_scratch_s1, yolov8n_pre_s2, yolov8n_scratch_s2,
#   yolov8s_pre_s0, yolov8m_pre_s0
python -m eval.select_operating_point         # best fine-tuned run + confidence threshold, on val
python -m export.export_onnx --run all
python -m eval.collect_results && python -m eval.make_charts && python -m eval.make_report
```

Training curves: `results/curves/<run>_results.png` (the notebook also copies seed 0 to `results/results.png`).

### 2. Hailo conversion (x86 Linux with Dataflow Compiler 3.33.1 + Model Zoo 2.18)

```bash
git clone -b v2.18 https://github.com/hailo-ai/hailo_model_zoo.git && pip install -e hailo_model_zoo
python -m hailo.make_calib_set                # train images only
python -m hailo.compile_hef --run all         # models/hef/<run>.hef, results/hailo_compile_info.json
```

The Model Zoo scripts are used unchanged. Note for the report: the zoo's YOLOv8m script adds post-quantization
fine-tuning, YOLOv8n and YOLOv8s use the default flow; the level and method actually used are recorded per model.

### 3. Raspberry Pi 5 + Hailo-8L

First time: `docs/A_pi_smoke_test.md` (OS choice, `hailo-all`, live demo).

```bash
# on the PC
python -m tools.pack_for_pi                   # code, configs, ONNX + HEF, val images (no test images)
scp pi_bundle.tar pi@<address>:~
# on the Pi
tar -xf pi_bundle.tar && cd wastebin-hailo-bench
sudo apt install python3-opencv python3-yaml python3-picamera2 python3-numpy
python3 -m venv --system-site-packages ~/venv-bench && source ~/venv-bench/bin/activate
pip install -r requirements-pi.txt
python -m eval.predict_onnx --run all         # FP32 on the Pi CPU (YOLOv8m takes several minutes)
python -m eval.predict_hailo --run all        # INT8 on the Hailo-8L
python -m eval.pi_e2e_camera --run yolov8n_pre_s0     # optional: 5-minute live run with capture, CPU, temperature
# copy results/runs/* back to the PC, then
python -m eval.collect_results && python -m eval.make_charts && python -m eval.make_report
```

### 4. Final report only (not this weekend)

```bash
python -m eval.baselines --split test --final
python -m eval.predict_pytorch --run all --split test --final
python -m tools.pack_for_pi --final           # then predict_onnx / predict_hailo with --split test --final on the Pi
# same with --split station once station_test/ has images
```

## Outputs

- `results/progress_table.csv` / `.md`: val results per run (mAP@0.5, mAP@0.5:0.95, AP@0.5 per class, precision, recall),
  followed by mean and sample std over seeds per group, with the number of seeds stated.
- `results/benchmark.csv`: every row (baselines, 6 YOLOv8n runs, s, m, and ONNX / Hailo rows for the deploy runs)
  with val, TACO test and station test columns, latency, FPS, model size, `status` and `notes`.
- `results/dataset_counts.csv` / `.md`: images and boxes per class per split.
- `results/chart_a..d_*.png`: baselines and pretrained vs random; FP32 vs INT8 by size; latency by device; mAP vs latency.
- `results/progress_report.md`: the tables and recipe text assembled for the report.

Column notes: `precision` is FP32/INT8; the detection metrics are `val_precision` and `val_recall`, measured at
`conf_threshold`. That threshold is the one chosen on val by `select_operating_point` and is then the same for every
row; before it is chosen each row uses its own best-F1 confidence and says so in `notes`. mAP uses score threshold
0.001. `latency_*` and `fps` are inference only (50 warm-up + 500 timed runs, batch 1); on Hailo this includes the
Hailo NMS that HailoRT runs on the Pi CPU. `e2e_latency_ms` adds pre- and post-processing, and camera capture once
`pi_e2e_camera` has been run.

## How comparability is enforced

- One evaluator (`eval/metrics.py`, Ultralytics/COCO conventions) scores every row inside `collect_results`,
  including both baselines. A run file made with different eval settings, or missing any image, is rejected.
- One pre/post-processing path: every runtime uses the same letterbox and the same per-class NMS rule
  (IoU 0.7); the Hailo NMS thresholds are set at run time from the same config.
- Sanity check: `yolo val model=runs/train/yolov8n_pre_s0/weights/best.pt data=data/taco4/data.generated.yaml`
  should be close to the PyTorch val row (not identical: Ultralytics validates with rectangular batches).

## What has and has not been run

| Part | State |
|---|---|
| Mapping check, split, dataset counts | Run on the real TACO annotations file |
| Evaluator, NMS, decoders, baselines, split guard, split maker, mapping check | 12 unit tests pass |
| Label writing, counts table, trivial baseline, operating point, collect, charts, report | Run end to end on placeholder images and synthetic predictions (not shipped) |
| Image download | Logic tested on a local file; the TACO image servers were not reachable from the build environment |
| Training, COCO baseline, ONNX export, PyTorch / ONNX prediction, the notebook | Written against Ultralytics 8.4.14 source; **not executed** |
| Hailo compile, HailoRT prediction, camera run | Written against Model Zoo v2.18 and the HailoRT API; **not executed** |

## Versions

| Component | Version |
|---|---|
| Ultralytics | 8.4.14 |
| PyTorch | Colab's build (saved to `results/colab_pip_freeze.txt`); 2.9.1 in `requirements-x86.txt` |
| ONNX / onnxslim / ONNX Runtime | 1.20.1 / 0.1.85 / 1.24.1, opset 11 |
| albumentations | 2.0.8 |
| Hailo Model Zoo / Dataflow Compiler | v2.18 / 3.33.1 (not the 5.x branch, which targets Hailo-10H) |
| HailoRT on the Pi | 4.23.x; the actual version is stored in every Hailo run file |
| TACO annotations | commit 70479ad, SHA-256 in `configs/benchmark.yaml` |

## Quantization, stated correctly

Post-training quantization converts FP32 weights and activations to 8-bit integers using value ranges measured on
a calibration set from the training split. It removes no neurons (that is pruning). The accuracy change comes from
rounding and clipping error.

## Citations and licences

- Proença, P. F., & Simões, P. (2020). *TACO: Trash Annotations in Context for Litter Detection.* arXiv:2003.06975.
  Dataset: http://tacodataset.org, licence CC BY 4.0. Images are downloaded from the URLs in the official annotations.
- Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8* (software, AGPL-3.0). https://github.com/ultralytics/ultralytics
- Hailo Model Zoo v2.18 and Hailo Dataflow Compiler v3.33.1. https://github.com/hailo-ai/hailo_model_zoo
