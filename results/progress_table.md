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
