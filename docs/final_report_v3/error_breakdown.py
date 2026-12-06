"""Validation-only error breakdown for yolov8m_pre_s0 (PyTorch FP32 val predictions), using the repo's own matcher.
Reads results/runs/*val.json and data/taco4/labels. Never touches the test split. Run from repo root or here."""
import json, sys, os
import numpy as np
REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)
from pathlib import Path
from eval.metrics import match_class_agnostic, load_labels_dir, _as_dets, _as_gts, REFUSED_CLS

r = json.load(open(f"{REPO}/results/runs/yolov8m_pre_s0__pytorch_fp32_x86__val.json"))
stems = sorted(r["predictions"]); sizes = r["sizes"]
gts = load_labels_dir(f"{REPO}/data/taco4/labels", stems, sizes)
names = ["Recycle", "Waste-to-Energy", "General", "Refused"]

def run(conf):
    # rows: true class; columns: Recycle, WtE, General (lid opens) | Refused det (asked) | no detection (asked)
    M = np.zeros((4, 5), int); stray = 0; stray_refused_ignored = 0; stray_by = {}
    for s in stems:
        d = _as_dets(r["predictions"][s]); g = _as_gts(gts[s])
        d = d[d[:, 4] >= conf] if len(d) else d
        pairs, ud, ug = match_class_agnostic(d, g)
        for di, gi, _ in pairs:
            M[int(g[gi, 0]), int(d[di, 5])] += 1          # cols 0..3 = predicted class (3 = Refused det)
        for gi in ug: M[int(g[gi, 0]), 4] += 1
        for di in ud:
            pc = int(d[int(di), 5])
            stray_by[pc] = stray_by.get(pc, 0) + 1
            if pc == REFUSED_CLS: stray_refused_ignored += 1
            else: stray += 1
    run.stray_by = stray_by
    return M, stray, stray_refused_ignored

for conf in (0.207, 0.912):
    M, stray, sri = run(conf)
    tp = sum(M[i, i] for i in range(3))
    wrong_matched = sum(M[i, j] for i in range(4) for j in range(3) if i != j)   # includes Refused GT -> lid
    ft = int(M[:, 3].sum() - M[3, 3]) + int(M[:, 4].sum())  # non-Refused GT matched to Refused det + misses (Refused GT matched to Refused det: see below)
    # Refused GT matched to Refused det: station_decisions counts pc==gc as tp
    print(f"\n=== conf {conf} ===")
    print("rows=true class, cols=[->Recycle, ->WtE, ->General, ->Refused det, no detection]")
    for i, n in enumerate(names): print(f"{n:16s}", M[i].tolist(), "n_gt", int(M[i].sum()))
    print("correct (tp):", int(tp + M[3, 3]), "| wrong-bin from matched wrong class:", int(wrong_matched),
          "| stray lid-opening detections (no GT match):", stray, "| => wrong_bin total:", int(wrong_matched) + stray)
    print("stray detections by predicted class (0 Recycle, 1 WtE, 2 General, 3 Refused):", dict(sorted(run.stray_by.items())))
    print("fall_through:", int(M[:3, 3].sum() + M[:, 4].sum()), "| ignored Refused false positives:", sri)
