"""The one evaluator used for every row (baselines, FP32, INT8; val, TACO test, station test).

Input : predictions per image (N,6) [x1,y1,x2,y2,score,cls] in original pixels + YOLO-format labels.
Output: mAP@0.5, mAP@0.5:0.95, precision, recall, per-class AP.

Follows the Ultralytics/COCO conventions (IoU 0.50:0.05:0.95, 101-point interpolated AP,
precision/recall reported at the confidence that maximises mean F1), implemented in numpy
so the same file runs on the x86 PC and on the Pi.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import box_iou, label_path

IOUV = np.linspace(0.5, 0.95, 10)


def load_labels(image_path: Path, wh: tuple[int, int]) -> np.ndarray:
    """YOLO txt (cls cx cy w h, normalised) -> (M,5) [cls,x1,y1,x2,y2] in pixels."""
    lp = label_path(image_path)
    if not lp.exists() or lp.stat().st_size == 0:
        return np.zeros((0, 5), dtype=np.float32)
    a = np.loadtxt(lp, ndmin=2, dtype=np.float32)[:, :5]
    w, h = wh
    cx, cy, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return np.stack([a[:, 0], cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)


def match(dets: np.ndarray, gts: np.ndarray) -> np.ndarray:
    """(N,10) bool: detection is a true positive at each IoU threshold (one detection per ground truth)."""
    correct = np.zeros((len(dets), len(IOUV)), dtype=bool)
    if len(dets) == 0 or len(gts) == 0:
        return correct
    iou = box_iou(gts[:, 1:5], dets[:, :4]) * (gts[:, 0:1] == dets[None, :, 5])
    for i, thr in enumerate(IOUV):
        m = np.argwhere(iou >= thr)  # (K,2) [gt, det]
        if len(m):
            if len(m) > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1], i] = True
    return correct


def _ap(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    y = np.interp(x, mrec, mpre)
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


def _smooth(y: np.ndarray, f: float = 0.1) -> np.ndarray:
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    return np.convolve(np.concatenate((p * y[0], y, p * y[-1])), np.ones(nf) / nf, mode="valid")


def ap_per_class(tp, conf, pred_cls, target_cls, nc: int, conf_fixed: float | None = None) -> dict:
    order = np.argsort(-conf)
    tp, conf, pred_cls = tp[order], conf[order], pred_cls[order]
    classes = np.unique(target_cls).astype(int)
    px = np.linspace(0, 1, 1000)
    ap = np.zeros((len(classes), len(IOUV)))
    p_curve, r_curve = np.zeros((len(classes), 1000)), np.zeros((len(classes), 1000))
    for k, c in enumerate(classes):
        sel = pred_cls == c
        n_gt = int((target_cls == c).sum())
        if sel.sum() == 0 or n_gt == 0:
            continue
        tpc = tp[sel].cumsum(0)
        fpc = (1 - tp[sel]).cumsum(0)
        recall = tpc / (n_gt + 1e-16)
        precision = tpc / (tpc + fpc)
        r_curve[k] = np.interp(-px, -conf[sel], recall[:, 0], left=0)
        p_curve[k] = np.interp(-px, -conf[sel], precision[:, 0], left=1)
        for j in range(len(IOUV)):
            ap[k, j] = _ap(recall[:, j], precision[:, j])
    if len(classes) == 0:
        return {"mAP50": 0.0, "mAP50_95": 0.0, "precision": 0.0, "recall": 0.0, "per_class": {}, "best_conf": None, "at_conf": None}
    f1 = 2 * p_curve * r_curve / (p_curve + r_curve + 1e-16)
    i = int(_smooth(f1.mean(0)).argmax())
    at = None
    if conf_fixed is not None:      # precision / recall at one fixed threshold (the operating point chosen on val)
        j = int(np.abs(px - conf_fixed).argmin())
        at = {"conf": float(conf_fixed), "precision": float(p_curve[:, j].mean()), "recall": float(r_curve[:, j].mean()),
              "f1": float(f1[:, j].mean())}
    return {
        "at_conf": at,
        "mAP50": float(ap[:, 0].mean()),
        "mAP50_95": float(ap.mean()),
        "precision": float(p_curve[:, i].mean()),
        "recall": float(r_curve[:, i].mean()),
        "best_conf": float(px[i]),
        "per_class": {
            int(c): {"AP50": float(ap[k, 0]), "AP50_95": float(ap[k].mean()), "n_gt": int((target_cls == c).sum())}
            for k, c in enumerate(classes)
        },
    }


def evaluate(preds: dict, sizes: dict, images: list[Path], nc: int, bootstrap: int = 0, seed: int = 0,
             conf_fixed: float | None = None) -> dict:
    """preds: {image_stem: [[x1,y1,x2,y2,score,cls], ...]}. Every image of the split must be present.
    mAP is averaged over the classes that have ground truth in the split."""
    missing = [p.stem for p in images if p.stem not in preds]
    if missing:
        raise ValueError(f"{len(missing)} images of the split have no predictions (e.g. {missing[:3]}); wrong image set?")
    per_img = []
    for p in images:
        d = np.asarray(preds[p.stem], dtype=np.float32).reshape(-1, 6)
        g = load_labels(p, tuple(sizes[p.stem]))
        per_img.append((match(d, g), d[:, 4], d[:, 5], g[:, 0]))

    def agg(idx, cf_fixed=None):
        tp, cf, pc, tc = (np.concatenate([per_img[i][k] for i in idx]) for k in range(4))
        return ap_per_class(tp, cf, pc, tc, nc, cf_fixed)

    res = agg(range(len(per_img)), conf_fixed)
    res["n_images"] = len(per_img)
    res["n_gt"] = int(sum(len(x[3]) for x in per_img))
    if bootstrap:
        rng = np.random.default_rng(seed)
        vals = [agg(rng.integers(0, len(per_img), len(per_img)))["mAP50"] for _ in range(bootstrap)]
        res["mAP50_ci95"] = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
    return res
