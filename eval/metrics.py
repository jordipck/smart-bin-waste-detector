"""The one evaluator used for every row (baselines, FP32, INT8; val, TACO test, station test).

Input : predictions per image (N,6) [x1,y1,x2,y2,score,cls] in original pixels + YOLO-format labels.
Output: mAP@0.5, mAP@0.5:0.95, precision, recall, per-class AP, and (at a fixed threshold) per-class
        precision/recall counts plus the 5-to-1 station cost and ask rates.

Follows the Ultralytics/COCO conventions (IoU 0.50:0.05:0.95, 101-point interpolated AP,
precision/recall reported at the confidence that maximises mean F1), implemented in numpy
so the same file runs on the x86 PC and on the Pi.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import box_iou, label_path

IOUV = np.linspace(0.5, 0.95, 10)
IOU_MATCH = 0.5
REFUSED_CLS = 3
LID_CLASSES = (0, 1, 2)
WRONG_BIN_WEIGHT = 5
FALL_THROUGH_WEIGHT = 1

# Station cost rule used for the Lecture 14 operating point (written into operating_point.json).
REFUSED_RULE = (
    "Unmatched Refused detections do not open a lid, so they are not counted as wrong_bin. "
    "A non-Refused ground-truth box matched to a Refused detection is counted as fall_through "
    "(the station does not open a lid and the user is asked or stopped), not as wrong_bin. "
    "A Refused ground-truth box matched to a lid-opening class (Recycle, Waste-to-Energy, General) "
    "is counted as wrong_bin."
)


def load_labels(image_path: Path, wh: tuple[int, int]) -> np.ndarray:
    """YOLO txt (cls cx cy w h, normalised) -> (M,5) [cls,x1,y1,x2,y2] in pixels."""
    return load_yolo_txt(label_path(image_path), wh)


def load_yolo_txt(lp: Path, wh: tuple[int, int]) -> np.ndarray:
    """Load one YOLO-format label file into (M,5) [cls,x1,y1,x2,y2] pixels."""
    if not lp.exists() or lp.stat().st_size == 0:
        return np.zeros((0, 5), dtype=np.float32)
    a = np.loadtxt(lp, ndmin=2, dtype=np.float32)[:, :5]
    w, h = wh
    cx, cy, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return np.stack([a[:, 0], cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)


def load_labels_dir(labels_dir: Path | str, stems: list[str], sizes: dict) -> dict[str, np.ndarray]:
    """Load {stem: (M,5) array} from a directory of YOLO txt files, using `sizes[stem]` as (w,h)."""
    d = Path(labels_dir)
    out = {}
    missing = []
    for stem in stems:
        if stem not in sizes:
            raise KeyError(f"no size for {stem}")
        lp = d / f"{stem}.txt"
        if not lp.exists():
            missing.append(stem)
            continue
        out[stem] = load_yolo_txt(lp, tuple(sizes[stem]))
    if missing:
        raise FileNotFoundError(f"{len(missing)} label files missing under {d} (e.g. {missing[:3]})")
    return out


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


def _as_dets(dets) -> np.ndarray:
    d = np.asarray(dets, dtype=np.float32).reshape(-1, 6)
    return d


def _as_gts(gts) -> np.ndarray:
    return np.asarray(gts, dtype=np.float32).reshape(-1, 5)


def match_class_agnostic(dets: np.ndarray, gts: np.ndarray, iou_thr: float = IOU_MATCH):
    """Greedy one-to-one matches, class-agnostic, detections in descending score order.

    Returns (pairs, unmatched_det, unmatched_gt) where pairs is a list of (det_idx, gt_idx, iou).
    Each detection is assigned to the highest-IoU unmatched ground-truth box with IoU >= iou_thr.
    This is the station assignment: one detection event can open at most one lid.
    """
    dets, gts = _as_dets(dets), _as_gts(gts)
    n, m = len(dets), len(gts)
    if n == 0 or m == 0:
        return [], np.arange(n), np.arange(m)
    iou = box_iou(dets[:, :4], gts[:, 1:5])  # (N,M)
    order = np.argsort(-dets[:, 4])
    taken_gt = np.zeros(m, dtype=bool)
    taken_det = np.zeros(n, dtype=bool)
    pairs = []
    for di in order:
        ious = iou[di].copy()
        ious[taken_gt] = -1
        gi = int(ious.argmax())
        if ious[gi] >= iou_thr:
            taken_gt[gi] = True
            taken_det[di] = True
            pairs.append((int(di), gi, float(ious[gi])))
    return pairs, np.flatnonzero(~taken_det), np.flatnonzero(~taken_gt)


def prf_at_threshold(dets, gts, conf: float, nc: int, iou_thr: float = IOU_MATCH) -> dict:
    """Class-aware precision/recall counts at one confidence (IoU >= iou_thr, one det per GT)."""
    dets = _as_dets(dets)
    gts = _as_gts(gts)
    if len(dets):
        dets = dets[dets[:, 4] >= conf]
    correct = match(dets, gts)[:, 0] if len(dets) else np.zeros((0,), dtype=bool)
    out = {}
    for c in range(nc):
        n_gt = int((gts[:, 0] == c).sum()) if len(gts) else 0
        pred_c = (dets[:, 5] == c) if len(dets) else np.zeros((0,), dtype=bool)
        tp = int((correct & pred_c).sum())
        fp = int((pred_c & ~correct).sum()) if len(dets) else 0
        fn = n_gt - tp
        precision = (tp / (tp + fp)) if (tp + fp) else None
        recall = (tp / n_gt) if n_gt else None
        out[c] = {"tp": tp, "fp": fp, "fn": fn, "n_gt": n_gt, "precision": precision, "recall": recall}
    return out


def station_decisions(dets, gts, conf: float, iou_thr: float = IOU_MATCH, refused_cls: int = REFUSED_CLS) -> dict:
    """Per-image station outcomes at a fixed confidence, using the 5-to-1 cost definitions.

    A ground-truth box is:
      - a true accept if matched to a same-class detection at or above `conf` (IoU >= iou_thr);
      - a wrong_bin if matched to a different lid-opening class, or if a Refused GT is
        matched to a lid-opening class, or if an unmatched lid-opening detection would open a lid;
      - a fall_through if it has no detection at or above `conf`, or if a non-Refused GT is
        matched to a Refused detection (no lid opens; the user is asked or stopped).

    Unmatched Refused detections never open a lid and are not counted as wrong_bin.
    An image is 'asked' if it has at least one fall_through, or if it has zero detections
    at or above `conf` (the station has nothing confident to act on).
    """
    dets = _as_dets(dets)
    gts = _as_gts(gts)
    if len(dets):
        dets = dets[dets[:, 4] >= conf]
    n_gt, n_det = len(gts), len(dets)
    pairs, unmatched_det, unmatched_gt = match_class_agnostic(dets, gts, iou_thr)
    tp = wrong_bin = fall_through = refused_fp_ignored = 0
    for di, gi, _ in pairs:
        pc, gc = int(dets[di, 5]), int(gts[gi, 0])
        if pc == gc:
            tp += 1
        elif pc == refused_cls:
            fall_through += 1          # no lid opens; user is asked / stopped
        else:
            wrong_bin += 1             # a lid of the wrong class opens (incl. Refused GT -> lid)
    fall_through += int(len(unmatched_gt))
    for di in unmatched_det:
        if int(dets[int(di), 5]) == refused_cls:
            refused_fp_ignored += 1
        else:
            wrong_bin += 1
    asked = bool(fall_through > 0 or n_det == 0)
    return {
        "n_gt": n_gt, "n_det": n_det, "tp": tp,
        "wrong_bin": int(wrong_bin), "fall_through": int(fall_through),
        "refused_fp_ignored": int(refused_fp_ignored), "asked": asked,
    }


def aggregate_station_cost(per_image: list[dict], wrong_w: int = WRONG_BIN_WEIGHT,
                           fall_w: int = FALL_THROUGH_WEIGHT) -> dict:
    """Sum per-image station decisions into cost and ask rates."""
    n_img = len(per_image)
    n_gt = int(sum(d["n_gt"] for d in per_image))
    wrong = int(sum(d["wrong_bin"] for d in per_image))
    fall = int(sum(d["fall_through"] for d in per_image))
    n_ask = int(sum(1 for d in per_image if d["asked"]))
    tp = int(sum(d["tp"] for d in per_image))
    ignored = int(sum(d["refused_fp_ignored"] for d in per_image))
    return {
        "wrong_bin": wrong,
        "fall_through": fall,
        "tp": tp,
        "refused_fp_ignored": ignored,
        "cost": float(wrong_w * wrong + fall_w * fall),
        "cost_weights": {"wrong_bin": int(wrong_w), "fall_through": int(fall_w)},
        "ask_rate_item": float(fall / n_gt) if n_gt else 0.0,
        "ask_rate_image": float(n_ask / n_img) if n_img else 0.0,
        "n_images_asked": n_ask,
        "n_images": n_img,
        "n_gt": n_gt,
    }


def station_cost_for_images(dets_gts: list[tuple[np.ndarray, np.ndarray]], conf: float,
                            iou_thr: float = IOU_MATCH, refused_cls: int = REFUSED_CLS,
                            wrong_w: int = WRONG_BIN_WEIGHT, fall_w: int = FALL_THROUGH_WEIGHT) -> dict:
    per = [station_decisions(d, g, conf, iou_thr, refused_cls) for d, g in dets_gts]
    return aggregate_station_cost(per, wrong_w, fall_w)


def sweep_5to1_threshold(dets_gts: list[tuple[np.ndarray, np.ndarray]],
                         confs: np.ndarray | None = None,
                         iou_thr: float = IOU_MATCH, refused_cls: int = REFUSED_CLS,
                         wrong_w: int = WRONG_BIN_WEIGHT, fall_w: int = FALL_THROUGH_WEIGHT) -> dict:
    """Sweep confidence on a locked split and pick the 5-to-1 operating point.

    Predictions are assumed to already include every detection down to the evaluator floor
    (configs/benchmark.yaml eval.conf, typically 0.001); thresholds below that floor are not valid.

    Tie-break: lowest cost, then fewer wrong_bin, then higher confidence (more conservative).
    """
    if confs is None:
        confs = np.unique(np.round(np.linspace(0.001, 0.999, 999), 3))
    confs = np.asarray(confs, dtype=float)
    rows = []
    for conf in confs:
        s = station_cost_for_images(dets_gts, float(conf), iou_thr, refused_cls, wrong_w, fall_w)
        s = dict(s, conf=float(conf))
        rows.append(s)
    # lowest cost, then fewer wrong bins, then higher conf
    best = min(rows, key=lambda r: (r["cost"], r["wrong_bin"], -r["conf"]))
    return {"best": best, "curve": rows, "n_thresholds": len(rows),
            "tie_break": "lowest cost, then fewer wrong_bin, then higher confidence",
            "refused_rule": REFUSED_RULE}


def _merge_prf(per_class: dict, prf: dict) -> dict:
    out = {int(c): dict(v) for c, v in per_class.items()}
    for c, v in prf.items():
        out.setdefault(int(c), {"AP50": 0.0, "AP50_95": 0.0, "n_gt": v["n_gt"]})
        out[int(c)].update(v)
    return out


def _collect_dets_gts(preds: dict, sizes: dict, images: list, gts: dict | None):
    dets_gts = []
    for p in images:
        stem = p.stem
        d = np.asarray(preds[stem], dtype=np.float32).reshape(-1, 6)
        if gts is not None:
            g = _as_gts(gts[stem])
        else:
            g = load_labels(p, tuple(sizes[stem]))
        dets_gts.append((d, g))
    return dets_gts


def evaluate(preds: dict, sizes: dict, images: list[Path], nc: int, bootstrap: int = 0, seed: int = 0,
             conf_fixed: float | None = None, gts: dict | None = None,
             refused_cls: int = REFUSED_CLS) -> dict:
    """preds: {image_stem: [[x1,y1,x2,y2,score,cls], ...]}. Every image of the split must be present.
    mAP is averaged over the classes that have ground truth in the split.

    If `gts` is provided as {stem: (M,5) [cls,x1,y1,x2,y2]}, labels are not read from disk.
    If `conf_fixed` is set, also returns per-class tp/fp/fn/precision/recall at that threshold
    and the 5-to-1 station cost / ask rates. Bootstrap (image-level) then also fills
    mAP50_ci95, per-class recall_ci95, and ask_rate_*_ci95.
    """
    missing = [p.stem for p in images if p.stem not in preds]
    if missing:
        raise ValueError(f"{len(missing)} images of the split have no predictions (e.g. {missing[:3]}); wrong image set?")
    if gts is not None:
        miss_g = [p.stem for p in images if p.stem not in gts]
        if miss_g:
            raise ValueError(f"{len(miss_g)} images of the split have no ground-truth boxes (e.g. {miss_g[:3]})")
    dets_gts = _collect_dets_gts(preds, sizes, images, gts)
    per_img = [(match(d, g), d[:, 4], d[:, 5], g[:, 0]) for d, g in dets_gts]

    def agg(idx, cf_fixed=None):
        tp, cf, pc, tc = (np.concatenate([per_img[i][k] for i in idx]) for k in range(4))
        return ap_per_class(tp, cf, pc, tc, nc, cf_fixed)

    res = agg(range(len(per_img)), conf_fixed)
    res["n_images"] = len(per_img)
    res["n_gt"] = int(sum(len(x[3]) for x in per_img))
    if conf_fixed is not None:
        prf = {}
        # aggregate class-aware counts over the whole split
        for c in range(nc):
            prf[c] = {"tp": 0, "fp": 0, "fn": 0, "n_gt": 0}
        for d, g in dets_gts:
            one = prf_at_threshold(d, g, conf_fixed, nc)
            for c, v in one.items():
                for k in ("tp", "fp", "fn", "n_gt"):
                    prf[c][k] += v[k]
        for c, v in prf.items():
            v["precision"] = (v["tp"] / (v["tp"] + v["fp"])) if (v["tp"] + v["fp"]) else None
            v["recall"] = (v["tp"] / v["n_gt"]) if v["n_gt"] else None
        res["per_class"] = _merge_prf(res["per_class"], prf)
        res["station"] = station_cost_for_images(dets_gts, conf_fixed, refused_cls=refused_cls)
        res["station"]["conf"] = float(conf_fixed)
        res["station"]["refused_rule"] = REFUSED_RULE
    if bootstrap:
        rng = np.random.default_rng(seed)
        n = len(per_img)
        map_vals, ask_item, ask_image = [], [], []
        rec_vals = {c: [] for c in range(nc)}
        for _ in range(bootstrap):
            idx = rng.integers(0, n, n)
            map_vals.append(agg(idx)["mAP50"])
            if conf_fixed is not None:
                sample = [dets_gts[i] for i in idx]
                st = station_cost_for_images(sample, conf_fixed, refused_cls=refused_cls)
                ask_item.append(st["ask_rate_item"])
                ask_image.append(st["ask_rate_image"])
                # per-class recall on the resampled images
                acc = {c: {"tp": 0, "n_gt": 0} for c in range(nc)}
                for d, g in sample:
                    one = prf_at_threshold(d, g, conf_fixed, nc)
                    for c, v in one.items():
                        acc[c]["tp"] += v["tp"]
                        acc[c]["n_gt"] += v["n_gt"]
                for c in range(nc):
                    if acc[c]["n_gt"]:
                        rec_vals[c].append(acc[c]["tp"] / acc[c]["n_gt"])
        res["mAP50_ci95"] = [float(np.percentile(map_vals, 2.5)), float(np.percentile(map_vals, 97.5))]
        if conf_fixed is not None:
            res["ask_rate_item_ci95"] = [float(np.percentile(ask_item, 2.5)), float(np.percentile(ask_item, 97.5))]
            res["ask_rate_image_ci95"] = [float(np.percentile(ask_image, 2.5)), float(np.percentile(ask_image, 97.5))]
            for c in range(nc):
                if rec_vals[c]:
                    lo, hi = float(np.percentile(rec_vals[c], 2.5)), float(np.percentile(rec_vals[c], 97.5))
                    res["per_class"].setdefault(c, {"AP50": 0.0, "AP50_95": 0.0, "n_gt": 0})
                    res["per_class"][c]["recall_ci95"] = [lo, hi]
    return res
