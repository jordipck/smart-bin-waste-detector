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
