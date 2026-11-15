# Progress report tables: bin-level waste detection (YOLOv8, TACO)

Status: **0 of 16 rows measured on val**. All numbers below are from the val split; the TACO test split and the station test set are reserved for the final report.

## Data

TACO official annotations (Proença & Simões, 2020, CC BY 4.0), remapped to 4 bin classes (Recycle, Waste-to-Energy (RDF), General, Refused); one fixed split by image (seed 0, lists in splits/).

| split | images | Recycle boxes | Waste-to-Energy (RDF) boxes | General boxes | Refused boxes | total boxes | Recycle images | Waste-to-Energy (RDF) images | General images | Refused images |
|---|---|---|---|---|---|---|---|---|---|---|
| train | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| val | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| TACO test | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| station_test | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |

"<class> images" = number of images containing at least one box of that class.
Source: TACO official annotations (Proença & Simões, 2020, CC BY 4.0), remapped with configs/classes.yaml.

## Training recipe (identical for every trained run)

- Ultralytics YOLOv8, imgsz 640, 60 epochs (no early stopping), batch 16.
- SGD with momentum 0.937, lr0 0.01, cosine schedule to lr0 x 0.01, 3 warm-up epochs, weight decay 0.0005.
- Lighting augmentation: HSV (h 0.015, s 0.7, v 0.6), random brightness/contrast (limits 0.4/0.4, p 0.5), random gamma [50, 150] (p 0.3), CLAHE (p 0.1); Ultralytics default geometric augmentation.
- Pretrained arm: COCO weights, all layers fine-tuned. Random-init arm: same architecture, same recipe, no pretrained weights.

## Results on val

| experiment | run | init | seed | epochs | val_mAP50 | val_mAP50_95 | val_AP50_Recycle | val_AP50_Waste-to-Energy (RDF) | val_AP50_General | val_AP50_Refused | val_precision | val_recall | conf_threshold | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 trivial baseline | baseline_trivial | n/a |  | 0 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| 2 simple baseline (COCO YOLOv8n, no fine-tuning) | baseline_coco | coco (no fine-tuning) |  | 0 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| cmp1 pretrained; cmp3 size n | yolov8n_pre_s0 | coco | 0 | 60 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| cmp1 random init | yolov8n_scratch_s0 | random | 0 | 60 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| cmp1 pretrained | yolov8n_pre_s1 | coco | 1 | 60 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| cmp1 random init | yolov8n_scratch_s1 | random | 1 | 60 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| cmp1 pretrained | yolov8n_pre_s2 | coco | 2 | 60 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| cmp1 random init | yolov8n_scratch_s2 | random | 2 | 60 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| cmp3 size s | yolov8s_pre_s0 | coco | 0 | 60 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| cmp3 size m | yolov8m_pre_s0 | coco | 0 | 60 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| mean over seeds | yolov8n_pre (n=0 of 3 seeds) | coco |  | 60 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| sample std over seeds | yolov8n_pre (n=0 of 3 seeds) | coco |  | 60 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| mean over seeds | yolov8n_scratch (n=0 of 3 seeds) | random |  | 60 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| sample std over seeds | yolov8n_scratch (n=0 of 3 seeds) | random |  | 60 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| mean over seeds | yolov8s_pre (n=0 of 1 seeds) | coco |  | 60 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| sample std over seeds | yolov8s_pre (n=0 of 1 seeds) | coco |  | 60 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| mean over seeds | yolov8m_pre (n=0 of 1 seeds) | coco |  | 60 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |
| sample std over seeds | yolov8m_pre (n=0 of 1 seeds) | coco |  | 60 | pending | pending | pending | pending | pending | pending | pending | pending |  | pending |

Evaluator: mAP at IoU 0.50 and 0.50:0.95, score threshold 0.001, NMS IoU 0.7, max 300 detections. Precision/recall are at each row's own best-F1 confidence until the operating point is selected.

## Model size and precision (comparisons 2 and 3)

| model | runtime | precision | val mAP@0.5 | val mAP@0.5:0.95 | inference ms (mean) | end-to-end ms | FPS | size MB |
|---|---|---|---|---|---|---|---|---|
| YOLOv8n | PyTorch | FP32 | pending | pending | pending | pending | pending | pending |
| YOLOv8n | ONNX Runtime | FP32 | pending | pending | pending | pending | pending | pending |
| YOLOv8n | HailoRT | INT8 | pending | pending | pending | pending | pending | pending |
| YOLOv8s | PyTorch | FP32 | pending | pending | pending | pending | pending | pending |
| YOLOv8s | ONNX Runtime | FP32 | pending | pending | pending | pending | pending | pending |
| YOLOv8s | HailoRT | INT8 | pending | pending | pending | pending | pending | pending |
| YOLOv8m | PyTorch | FP32 | pending | pending | pending | pending | pending | pending |
| YOLOv8m | ONNX Runtime | FP32 | pending | pending | pending | pending | pending | pending |
| YOLOv8m | HailoRT | INT8 | pending | pending | pending | pending | pending | pending |

The s and m rows are single-seed (seed 0) unless the extra seeds in configs/benchmark.yaml were run.

Hailo conversion: pending.

## Quantization

Post-training quantization keeps every layer and neuron; it maps FP32 weights and activations to 8-bit integers using value ranges measured on calibration images from the training split. The accuracy change comes from rounding and clipping error. Removing neurons is pruning, which is not used here.

