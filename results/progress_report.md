# Progress report tables: bin-level waste detection (YOLOv8, TACO)

Status: **16 of 16 rows measured on val**. All numbers below are from the val split; the TACO test split and the station test set are reserved for the final report.

## Data

TACO official annotations (Proença & Simões, 2020, CC BY 4.0), remapped to 4 bin classes (Recycle, Waste-to-Energy (RDF), General, Refused); every TACO category is mapped (none dropped). One fixed split made once, grouped by upload session so that photos from the same photographer / place never sit in two splits (lists in splits/, method in splits/split_meta.json). Flag: Metal bottle cap and Metal lid are mapped to Waste-to-Energy although metal does not burn (owner decision); they are 90 of the Waste-to-Energy boxes.

| split | images | Recycle boxes | Waste-to-Energy (RDF) boxes | General boxes | Refused boxes | total boxes | Recycle images | Waste-to-Energy (RDF) images | General images | Refused images |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 1048 | 682 | 1222 | 1318 | 114 | 3336 | 380 | 687 | 519 | 19 |
| val | 227 | 143 | 263 | 214 | 33 | 653 | 88 | 151 | 102 | 7 |
| TACO test | 225 | 171 | 290 | 316 | 18 | 795 | 93 | 142 | 117 | 13 |
| TACO total (train+val+test) | 1500 | 996 | 1775 | 1848 | 165 | 4784 | 561 | 980 | 738 | 39 |
| station_test | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |

"<class> images" = number of images containing at least one box of that class.
Source: TACO official annotations (Proença & Simões, 2020, CC BY 4.0), remapped with configs/classes.yaml.

Computed on 14 Nov 2026 from the pinned annotations.json with the committed grouped split, assuming all 1,500 images download. The notebook rewrites this file from the real label files after the download.

## Training recipe (identical for every trained run)

- Ultralytics YOLOv8, imgsz 640, 60 epochs (no early stopping), batch 16.
- SGD with momentum 0.937, lr0 0.01, cosine schedule to lr0 x 0.01, 3 warm-up epochs, weight decay 0.0005.
- Lighting augmentation: HSV (h 0.015, s 0.7, v 0.6), random brightness/contrast (limits 0.4/0.4, p 0.5), random gamma [50, 150] (p 0.3), CLAHE (p 0.1); Ultralytics default geometric augmentation.
- Pretrained arm: COCO weights, all layers fine-tuned. Random-init arm: same architecture, same recipe, no pretrained weights.

## Results on val

| experiment | run | init | seed | epochs | val_mAP50 | val_mAP50_95 | val_mAP50_3cls | val_AP50_Recycle | val_AP50_Waste-to-Energy (RDF) | val_AP50_General | val_AP50_Refused | val_recall_Recycle | val_recall_Waste-to-Energy (RDF) | val_recall_General | val_recall_Refused | val_precision | val_recall | val_ask_rate_item | val_ask_rate_image | conf_threshold | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 trivial baseline | baseline_trivial | n/a |  | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.9969 | 0.9956 | 0.912 | measured |
| 2 simple baseline (COCO YOLOv8n, no fine-tuning) | baseline_coco | coco (no fine-tuning) |  | 0 | 0.0929 | 0.0730 | 0.1239 | 0.2621 | 0.1096 | 0.0000 | 0.0000 | 0.0140 | 0.0000 | 0.0000 | 0.0000 | 0.7500 | 0.0043 | 0.9969 | 1.0000 | 0.912 | measured |
| cmp1 pretrained; cmp3 size n | yolov8n_pre_s0 | coco | 0 | 60 | 0.2207 | 0.1555 | 0.2938 | 0.3746 | 0.4046 | 0.1023 | 0.0012 | 0.0839 | 0.0266 | 0.0047 | 0.0000 | 0.9207 | 0.0295 | 0.9663 | 0.9692 | 0.912 | measured |
| cmp1 random init | yolov8n_scratch_s0 | random | 0 | 60 | 0.1223 | 0.0756 | 0.1631 | 0.1666 | 0.2501 | 0.0725 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.912 | measured |
| cmp1 pretrained | yolov8n_pre_s1 | coco | 1 | 60 | 0.2098 | 0.1471 | 0.2794 | 0.3732 | 0.3756 | 0.0893 | 0.0009 | 0.1259 | 0.0228 | 0.0047 | 0.0000 | 0.6991 | 0.0386 | 0.9479 | 0.9427 | 0.912 | measured |
| cmp1 random init | yolov8n_scratch_s1 | random | 1 | 60 | 0.1225 | 0.0779 | 0.1630 | 0.1640 | 0.2557 | 0.0694 | 0.0007 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.912 | measured |
| cmp1 pretrained | yolov8n_pre_s2 | coco | 2 | 60 | 0.2241 | 0.1589 | 0.2985 | 0.3901 | 0.3815 | 0.1240 | 0.0007 | 0.1049 | 0.0570 | 0.0187 | 0.0000 | 0.8661 | 0.0465 | 0.9403 | 0.9207 | 0.912 | measured |
| cmp1 random init | yolov8n_scratch_s2 | random | 2 | 60 | 0.1198 | 0.0777 | 0.1595 | 0.1566 | 0.2534 | 0.0684 | 0.0008 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.912 | measured |
| cmp3 size s | yolov8s_pre_s0 | coco | 0 | 60 | 0.2303 | 0.1669 | 0.3064 | 0.3828 | 0.4189 | 0.1177 | 0.0018 | 0.0909 | 0.0837 | 0.0140 | 0.0000 | 0.7422 | 0.0482 | 0.9234 | 0.8987 | 0.912 | measured |
| cmp3 size m | yolov8m_pre_s0 | coco | 0 | 60 | 0.2443 | 0.1811 | 0.3217 | 0.4047 | 0.4339 | 0.1265 | 0.0123 | 0.0699 | 0.1103 | 0.0140 | 0.0000 | 0.7898 | 0.0509 | 0.9204 | 0.8943 | 0.912 | measured |
| mean over seeds | yolov8n_pre (n=3 of 3 seeds) | coco | 0,1,2 | 60 | 0.2182 | 0.1538 | 0.2906 | 0.3793 | 0.3872 | 0.1052 | 0.0009 | 0.1049 | 0.0355 | 0.0094 | 0.0000 | 0.8286 | 0.0382 | 0.9515 | 0.9442 |  | measured |
| sample std over seeds | yolov8n_pre (n=3 of 3 seeds) | coco | 0,1,2 | 60 | 0.0075 | 0.0061 | 0.0100 | 0.0094 | 0.0153 | 0.0175 | 0.0003 | 0.0210 | 0.0187 | 0.0081 | 0.0000 | 0.1155 | 0.0085 | 0.0134 | 0.0243 |  | measured |
| mean over seeds | yolov8n_scratch (n=3 of 3 seeds) | random | 0,1,2 | 60 | 0.1215 | 0.0771 | 0.1619 | 0.1624 | 0.2531 | 0.0701 | 0.0005 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |  | measured |
| sample std over seeds | yolov8n_scratch (n=3 of 3 seeds) | random | 0,1,2 | 60 | 0.0015 | 0.0013 | 0.0021 | 0.0052 | 0.0028 | 0.0021 | 0.0004 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |  | measured |
| mean over seeds | yolov8s_pre (n=1 of 1 seeds) | coco | 0 | 60 | 0.2303 | 0.1669 | 0.3064 | 0.3828 | 0.4189 | 0.1177 | 0.0018 | 0.0909 | 0.0837 | 0.0140 | 0.0000 | 0.7422 | 0.0482 | 0.9234 | 0.8987 |  | measured |
| sample std over seeds | yolov8s_pre (n=1 of 1 seeds) | coco | 0 | 60 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | single seed: no spread |
| mean over seeds | yolov8m_pre (n=1 of 1 seeds) | coco | 0 | 60 | 0.2443 | 0.1811 | 0.3217 | 0.4047 | 0.4339 | 0.1265 | 0.0123 | 0.0699 | 0.1103 | 0.0140 | 0.0000 | 0.7898 | 0.0509 | 0.9204 | 0.8943 |  | measured |
| sample std over seeds | yolov8m_pre (n=1 of 1 seeds) | coco | 0 | 60 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | single seed: no spread |

Evaluator: mAP at IoU 0.50 and 0.50:0.95, score threshold 0.001, NMS IoU 0.7, max 300 detections. Precision/recall at confidence 0.912, chosen on val for yolov8m_pre_s0.

Headline metric: 4-class mAP@0.5 (val_mAP50). val_mAP50_3cls is the same runs scored over Recycle, Waste-to-Energy and General only, reported alongside because Refused has very few val images (see the counts table); per-class AP columns show each class.

Model selection note: each trained row uses Ultralytics' best.pt, the epoch with the best val fitness, so val numbers are slightly optimistic. The same rule applies to every arm, so comparisons stay like-for-like; the unbiased number is the single TACO-test reading in the final report.

## Model size and precision (comparisons 2 and 3)

| model | runtime | precision | val mAP@0.5 | val mAP@0.5:0.95 | inference ms (mean) | end-to-end ms | FPS | size MB |
|---|---|---|---|---|---|---|---|---|
| YOLOv8n | PyTorch | FP32 | 0.221 | 0.156 | 7.4 | 14.9 | 135.4 | 6.2 |
| YOLOv8n | ONNX Runtime | FP32 | 0.221 | 0.156 | 161.2 | 165.8 | 6.2 | 12.3 |
| YOLOv8n | HailoRT | INT8 | 0.218 | 0.154 | 9.6 | 14.8 | 104.2 | 9.3 |
| YOLOv8s | PyTorch | FP32 | 0.230 | 0.167 | 11.1 | 18.3 | 90.1 | 22.5 |
| YOLOv8s | ONNX Runtime | FP32 | 0.231 | 0.167 | 448.4 | 452.3 | 2.2 | 44.8 |
| YOLOv8s | HailoRT | INT8 | 0.245 | 0.181 | 18.7 | 22.6 | 53.4 | 23.2 |
| YOLOv8m | PyTorch | FP32 | 0.244 | 0.181 | 27.4 | 25.4 | 36.5 | 52.0 |
| YOLOv8m | ONNX Runtime | FP32 | 0.244 | 0.181 | 1073.0 | 1073.8 | 0.9 | 103.6 |
| YOLOv8m | HailoRT | INT8 | 0.245 | 0.181 | 32.6 | 37.4 | 30.7 | 45.4 |

The s and m rows are single-seed (seed 0) unless the extra seeds in configs/benchmark.yaml were run.

**Pi 5 val, 1280 px (re-run).** The ONNX Runtime and HailoRT rows above are from the 1280 px max-side val re-run; every run JSON records the same image sizes as the Colab PyTorch val JSONs. Precise 4-decimal mAP@0.5 and 95% CIs are in `results/lecture14_summary.md` (1,000 bootstraps, seed 0). For YOLOv8m, Pi 5 ONNX FP32 (0.2441) matches Colab PyTorch FP32 (0.2443); Hailo INT8 is 0.2450. The INT8 vs ONNX gap does not survive uncertainty. HEFs were compiled with DFC 3.34.0 + Model Zoo 2.19.1; the Pi ran HailoRT 4.23.0; `throttled=0x0`. Earlier 320 px Pi 5 JSONs are in `results/runs_320_bak/`.

Hailo conversion as recorded:
- yolov8n_pre_s0: ok; hailo-dataflow-compiler      3.34.0, hailo_model_zoo              2.19.1     /workspace/hailo-dfc/hailo_model_zoo; hw_arch hailo8l; optimization level not set (DFC default: 2 with GPU and >=1024 calibration images, otherwise lower); post-quantization none; calibration images from train.
- yolov8s_pre_s0: ok; hailo-dataflow-compiler      3.34.0, hailo_model_zoo              2.19.1     /workspace/hailo-dfc/hailo_model_zoo; hw_arch hailo8l; optimization level not set (DFC default: 2 with GPU and >=1024 calibration images, otherwise lower); post-quantization none; calibration images from train.
- yolov8m_pre_s0: ok; hailo-dataflow-compiler      3.34.0, hailo_model_zoo              2.19.1     /workspace/hailo-dfc/hailo_model_zoo; hw_arch hailo8l; optimization level not set (DFC default: 2 with GPU and >=1024 calibration images, otherwise lower); post-quantization ['finetune']; calibration images from train.

## Quantization

Post-training quantization keeps every layer and neuron; it maps FP32 weights and activations to 8-bit integers using value ranges measured on calibration images from the training split. The accuracy change comes from rounding and clipping error. Removing neurons is pruning, which is not used here.

![chart_a_baselines_pretrained_vs_random](chart_a_baselines_pretrained_vs_random.png)
![chart_b_fp32_vs_int8_by_size](chart_b_fp32_vs_int8_by_size.png)
![chart_c_latency_by_device](chart_c_latency_by_device.png)
![chart_d_map_vs_latency](chart_d_map_vs_latency.png)
