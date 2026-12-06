# Extra seeds and learning-rate sweep (validation only)

Deployed model unchanged: yolov8m_pre_s0 at conf 0.912, chosen on validation before these runs.

| Arm | lr0 | Seeds | mAP@0.5 per seed | mean ± std |
|---|---:|---|---|---|
| YOLOv8n random init | 0.01 | 3 | s0 0.1223, s1 0.1225, s2 0.1198 | 0.1215 ± 0.0015 |
| YOLOv8n pretrained | 0.01 | 3 | s0 0.2207, s1 0.2098, s2 0.2240 | 0.2182 ± 0.0075 |
| YOLOv8s pretrained | 0.01 | 3 | s0 0.2302, s1 0.2376, s2 0.2387 | 0.2355 ± 0.0046 |
| YOLOv8m pretrained | 0.01 | 1 | s0 0.2443 | 0.2443 (one seed) |
