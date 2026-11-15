# Progress report tables: bin-level waste detection (YOLOv8, TACO)

Status: **10 of 16 rows measured on val**. All numbers below are from the val split; the TACO test split and the station test set are reserved for the final report.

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

## Training recipe (identical for every trained run)

- Ultralytics YOLOv8, imgsz 640, 60 epochs (no early stopping), batch 16.
- SGD with momentum 0.937, lr0 0.01, cosine schedule to lr0 x 0.01, 3 warm-up epochs, weight decay 0.0005.
- Lighting augmentation: HSV (h 0.015, s 0.7, v 0.6), random brightness/contrast (limits 0.4/0.4, p 0.5), random gamma [50, 150] (p 0.3), CLAHE (p 0.1); Ultralytics default geometric augmentation.
- Pretrained arm: COCO weights, all layers fine-tuned. Random-init arm: same architecture, same recipe, no pretrained weights.

## Results on val

| experiment | run | init | seed | epochs | val_mAP50 | val_mAP50_95 | val_mAP50_3cls | val_AP50_Recycle | val_AP50_Waste-to-Energy (RDF) | val_AP50_General | val_AP50_Refused | val_precision | val_recall | conf_threshold | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 trivial baseline | baseline_trivial | n/a |  | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.207 | measured |
| 2 simple baseline (COCO YOLOv8n, no fine-tuning) | baseline_coco | coco (no fine-tuning) |  | 0 | 0.0929 | 0.0730 | 0.1239 | 0.2621 | 0.1096 | 0.0000 | 0.0000 | 0.2467 | 0.0319 | 0.207 | measured |
| cmp1 pretrained; cmp3 size n | yolov8n_pre_s0 | coco | 0 | 60 | 0.2207 | 0.1555 | 0.2938 | 0.3746 | 0.4046 | 0.1023 | 0.0012 | 0.5197 | 0.2477 | 0.207 | measured |
| cmp1 random init | yolov8n_scratch_s0 | random | 0 | 60 | 0.1223 | 0.0756 | 0.1631 | 0.1666 | 0.2501 | 0.0725 | 0.0000 | 0.4860 | 0.1372 | 0.207 | measured |
| cmp1 pretrained | yolov8n_pre_s1 | coco | 1 | 60 | 0.2098 | 0.1471 | 0.2794 | 0.3732 | 0.3756 | 0.0893 | 0.0009 | 0.4961 | 0.2496 | 0.207 | measured |
| cmp1 random init | yolov8n_scratch_s1 | random | 1 | 60 | 0.1225 | 0.0779 | 0.1630 | 0.1640 | 0.2557 | 0.0694 | 0.0007 | 0.4647 | 0.1490 | 0.207 | measured |
| cmp1 pretrained | yolov8n_pre_s2 | coco | 2 | 60 | 0.2241 | 0.1589 | 0.2985 | 0.3901 | 0.3815 | 0.1240 | 0.0007 | 0.5311 | 0.2686 | 0.207 | measured |
| cmp1 random init | yolov8n_scratch_s2 | random | 2 | 60 | 0.1198 | 0.0777 | 0.1595 | 0.1566 | 0.2534 | 0.0684 | 0.0008 | 0.4602 | 0.1573 | 0.207 | measured |
| cmp3 size s | yolov8s_pre_s0 | coco | 0 | 60 | 0.2303 | 0.1669 | 0.3064 | 0.3828 | 0.4189 | 0.1177 | 0.0018 | 0.2756 | 0.2885 | 0.207 | measured |
| cmp3 size m | yolov8m_pre_s0 | coco | 0 | 60 | 0.2443 | 0.1811 | 0.3217 | 0.4047 | 0.4339 | 0.1265 | 0.0123 | 0.3854 | 0.2954 | 0.207 | measured |
| mean over seeds | yolov8n_pre (n=3 of 3 seeds) | coco | 0,1,2 | 60 | 0.2182 | 0.1538 | 0.2906 | 0.3793 | 0.3872 | 0.1052 | 0.0009 | 0.5156 | 0.2553 |  | measured |
| sample std over seeds | yolov8n_pre (n=3 of 3 seeds) | coco | 0,1,2 | 60 | 0.0075 | 0.0061 | 0.0100 | 0.0094 | 0.0153 | 0.0175 | 0.0003 | 0.0179 | 0.0116 |  | measured |
| mean over seeds | yolov8n_scratch (n=3 of 3 seeds) | random | 0,1,2 | 60 | 0.1215 | 0.0771 | 0.1619 | 0.1624 | 0.2531 | 0.0701 | 0.0005 | 0.4703 | 0.1478 |  | measured |
| sample std over seeds | yolov8n_scratch (n=3 of 3 seeds) | random | 0,1,2 | 60 | 0.0015 | 0.0013 | 0.0021 | 0.0052 | 0.0028 | 0.0021 | 0.0004 | 0.0138 | 0.0101 |  | measured |
| mean over seeds | yolov8s_pre (n=1 of 1 seeds) | coco | 0 | 60 | 0.2303 | 0.1669 | 0.3064 | 0.3828 | 0.4189 | 0.1177 | 0.0018 | 0.2756 | 0.2885 |  | measured |
| sample std over seeds | yolov8s_pre (n=1 of 1 seeds) | coco | 0 | 60 |  |  |  |  |  |  |  |  |  |  | single seed: no spread |
| mean over seeds | yolov8m_pre (n=1 of 1 seeds) | coco | 0 | 60 | 0.2443 | 0.1811 | 0.3217 | 0.4047 | 0.4339 | 0.1265 | 0.0123 | 0.3854 | 0.2954 |  | measured |
| sample std over seeds | yolov8m_pre (n=1 of 1 seeds) | coco | 0 | 60 |  |  |  |  |  |  |  |  |  |  | single seed: no spread |

Evaluator: mAP at IoU 0.50 and 0.50:0.95, score threshold 0.001, NMS IoU 0.7, max 300 detections. Precision/recall at confidence 0.207, chosen on val for yolov8m_pre_s0.

Headline metric: 4-class mAP@0.5 (val_mAP50). val_mAP50_3cls is the same runs scored over Recycle, Waste-to-Energy and General only, reported alongside because Refused has very few val images (see the counts table); per-class AP columns show each class.

Model selection note: each trained row uses Ultralytics' best.pt, the epoch with the best val fitness, so val numbers are slightly optimistic. The same rule applies to every arm, so comparisons stay like-for-like; the unbiased number is the single TACO-test reading in the final report.

## Model size and precision (comparisons 2 and 3)

| model | runtime | precision | val mAP@0.5 | val mAP@0.5:0.95 | inference ms (mean) | end-to-end ms | FPS | size MB |
|---|---|---|---|---|---|---|---|---|
| YOLOv8n | PyTorch | FP32 | 0.221 | 0.155 | 7.4 | 14.9 | 135.4 | 6.2 |
| YOLOv8n | ONNX Runtime | FP32 | pending | pending | pending | pending | pending | pending |
| YOLOv8n | HailoRT | INT8 | pending | pending | pending | pending | pending | pending |
| YOLOv8s | PyTorch | FP32 | 0.230 | 0.167 | 11.1 | 18.3 | 90.1 | 22.5 |
| YOLOv8s | ONNX Runtime | FP32 | pending | pending | pending | pending | pending | pending |
| YOLOv8s | HailoRT | INT8 | pending | pending | pending | pending | pending | pending |
| YOLOv8m | PyTorch | FP32 | 0.244 | 0.181 | 27.4 | 25.4 | 36.5 | 52.0 |
| YOLOv8m | ONNX Runtime | FP32 | pending | pending | pending | pending | pending | pending |
| YOLOv8m | HailoRT | INT8 | pending | pending | pending | pending | pending | pending |

The s and m rows are single-seed (seed 0) unless the extra seeds in configs/benchmark.yaml were run.

Hailo conversion: pending.

## Quantization

Post-training quantization keeps every layer and neuron; it maps FP32 weights and activations to 8-bit integers using value ranges measured on calibration images from the training split. The accuracy change comes from rounding and clipping error. Removing neurons is pruning, which is not used here.

![chart_a_baselines_pretrained_vs_random](chart_a_baselines_pretrained_vs_random.png)
![chart_b_fp32_vs_int8_by_size](chart_b_fp32_vs_int8_by_size.png)
![chart_c_latency_by_device](chart_c_latency_by_device.png)
![chart_d_map_vs_latency](chart_d_map_vs_latency.png)
