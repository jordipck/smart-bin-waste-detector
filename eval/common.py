"""Shared code for every runtime (PyTorch, ONNX Runtime, HailoRT) and every tool.

The only thing that differs between benchmark rows is the inference engine.
Pre-processing (letterbox), post-processing (decode / NMS) and the evaluator are
the functions in this package, so accuracy numbers are directly comparable.

Dependencies: numpy, pyyaml, opencv (only for letterbox / image reading).
"""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

RUNTIMES = {
    # tag: (precision, runtime, device)
    "pytorch_fp32_x86": ("FP32", "PyTorch", "x86"),
    "onnx_fp32_pi5cpu": ("FP32", "ONNX Runtime", "Pi5-CPU"),
    "hailo_int8_pi5": ("INT8", "HailoRT", "Pi5-Hailo8L"),
}
SPLITS = ("train", "val", "test", "station")
PROTECTED = ("test", "station")     # read once, for the final report only


# ----------------------------------------------------------------------------- config
def load_cfg(path: str | Path = REPO / "configs" / "benchmark.yaml") -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    classes = yaml.safe_load(repo_path(cfg["dataset"]["classes_file"]).read_text())
    cfg["names"] = [classes["names"][i] for i in sorted(classes["names"])]
    cfg["nc"] = len(cfg["names"])
    cfg["remap"] = classes.get("remap", {})
    cfg["coco_zero_shot"] = classes.get("coco_zero_shot", {})
    return cfg


def repo_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO / p


def flat_name(taco_file_name: str) -> str:
    """TACO 'batch_1/000006.jpg' -> 'batch_1_000006.jpg' (file names repeat across batches)."""
    return taco_file_name.replace("/", "_")


def add_split_args(ap):
    ap.add_argument("--split", choices=["val", "test", "station"], default="val",
                    help="val (default) for all progress numbers; test = TACO test, station = own photos")
    ap.add_argument("--final", action="store_true", help="required to read a protected split (test / station)")


def guard_split(cfg: dict, split: str, final: bool, who: str):
    """The TACO test split and the station test set are for the final reading only."""
    if split not in PROTECTED:
        return
    if not final:
        raise SystemExit(f"[refused] split '{split}' is protected. Progress numbers come from val. "
                         "Add --final only for the one final reading.")
    if split == "station" and not split_images(cfg, "station"):
        return                      # nothing to read yet (optional set); callers report it as pending
    log = repo_path(cfg["paths"]["results_dir"]) / "final_reads.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    prev = [l for l in log.read_text().splitlines() if f"\t{split}\t{who}" in l] if log.exists() else []
    if prev:   # review fix F6: refuse a second reading instead of only warning
        import os
        if os.environ.get("ALLOW_REREAD") != "1":
            raise SystemExit(f"[refused] '{split}' was already read for {who} ({len(prev)}x). It is read once. "
                             "If the first read crashed before writing results, rerun with ALLOW_REREAD=1 and say so in the report.")
        print(f"[WARNING] '{split}' re-read for {who} with ALLOW_REREAD=1 ({len(prev)} earlier reads).")
    with open(log, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{split}\t{who}\n")


def split_images(cfg: dict, split: str) -> list[Path]:
    """Image paths of a split. train/val/test come from data/<root>/manifest.json (written by
    tools.remap_labels from the committed lists in splits/); station = own photos, may be empty."""
    if split == "station":
        d = repo_path(cfg["dataset"]["station_dir"]) / "images"
        return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT) if d.exists() else []
    root = repo_path(cfg["dataset"]["root"])
    man = root / "manifest.json"
    if not man.exists():
        raise FileNotFoundError(f"{man} not found: run tools.download_taco and tools.remap_labels --write first")
    return [root / "images" / n for n in json.loads(man.read_text())["splits"][split]]


def label_path(image_path: Path) -> Path:
    """.../images/x.jpg -> .../labels/x.txt (Ultralytics convention)."""
    parts = list(image_path.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def run_file(cfg: dict, run: str, runtime: str, split: str = "val") -> Path:
    d = repo_path(cfg["paths"]["runs_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{run}__{runtime}__{split}.json"


def run_spec(cfg: dict, run: str) -> dict:
    """Spec of a run from `runs` or, for the learning-rate sweep, from `sweep_runs`."""
    if run in cfg["runs"]:
        return cfg["runs"][run]
    if run in cfg.get("sweep_runs", {}):
        return cfg["sweep_runs"][run]
    raise SystemExit(f"unknown run {run!r} (not in runs or sweep_runs of configs/benchmark.yaml)")


def best_pt(cfg: dict, run: str) -> Path:
    return repo_path(cfg["train"]["project"]) / run / "weights" / "best.pt"


def deploy_runs(cfg: dict) -> list[str]:
    """Runs that get ONNX and Hailo rows: those marked deploy plus the selected best fine-tuned run."""
    runs = [r for r, v in cfg["runs"].items() if v.get("deploy")]
    op = operating_point(cfg)
    if op and op["run"] not in runs:
        runs.append(op["run"])
    return runs


def operating_point(cfg: dict) -> dict | None:
    p = repo_path(cfg["paths"]["results_dir"]) / "operating_point.json"
    return json.loads(p.read_text()) if p.exists() else None


def deploy_conf(cfg: dict) -> float:
    """Confidence threshold used for timing and for the fixed-threshold precision/recall:
    the one chosen on val if it exists, otherwise the placeholder in the config."""
    op = operating_point(cfg)
    return float(op["conf"]) if op else float(cfg["deploy"]["conf"])


def settings_block(cfg: dict) -> dict:
    return {"eval": cfg["eval"], "latency": cfg["latency"], "deploy_conf": deploy_conf(cfg)}


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"<failed: {e}>"


def host_info() -> dict:
    return {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()}


# ----------------------------------------------------------------------------- pre-processing
def letterbox(img_bgr: np.ndarray, size: int = 640, pad: int = 114):
    """Resize keeping aspect ratio and pad to size x size (same rule as Ultralytics LetterBox, centred)."""
    import cv2

    h, w = img_bgr.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (size - nw) / 2, (size - nh) / 2
    if (w, h) != (nw, nh):
        img_bgr = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(img_bgr, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad, pad, pad))
    return out, r, (left, top)


def to_rgb_uint8(img_bgr_640: np.ndarray) -> np.ndarray:
    """HWC RGB uint8: the Hailo input (normalisation happens on-chip)."""
    return np.ascontiguousarray(img_bgr_640[:, :, ::-1])


def to_nchw_float(img_bgr_640: np.ndarray) -> np.ndarray:
    """1x3xHxW RGB float32 in [0,1]: the PyTorch / ONNX input."""
    x = img_bgr_640[:, :, ::-1].transpose(2, 0, 1)[None]
    return np.ascontiguousarray(x, dtype=np.float32) / 255.0


def scale_back(dets: np.ndarray, ratio: float, pad: tuple[int, int], orig_wh: tuple[int, int]) -> np.ndarray:
    """Map xyxy boxes from the 640 letterbox back to original image pixels."""
    if len(dets) == 0:
        return dets
    d = dets.copy()
    d[:, [0, 2]] = (d[:, [0, 2]] - pad[0]) / ratio
    d[:, [1, 3]] = (d[:, [1, 3]] - pad[1]) / ratio
    d[:, [0, 2]] = d[:, [0, 2]].clip(0, orig_wh[0])
    d[:, [1, 3]] = d[:, [1, 3]].clip(0, orig_wh[1])
    return d


# ----------------------------------------------------------------------------- post-processing
EMPTY = np.zeros((0, 6), dtype=np.float32)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between xyxy boxes a (N,4) and b (M,4)."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = (rb - lt).clip(0).prod(2)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-7)


def _nms_single(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = box_iou(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def nms_per_class(dets: np.ndarray, iou_thr: float, max_det: int) -> np.ndarray:
    """Class-wise NMS on (N,6) [x1,y1,x2,y2,score,cls]; keeps the max_det best overall."""
    if len(dets) == 0:
        return EMPTY
    out = []
    for c in np.unique(dets[:, 5]):
        d = dets[dets[:, 5] == c]
        out.append(d[_nms_single(d[:, :4], d[:, 4], iou_thr)])
    out = np.concatenate(out)
    return out[out[:, 4].argsort()[::-1][:max_det]].astype(np.float32)


MAX_NMS = 3000   # candidates kept before NMS; same for every FP32 row (Hailo applies its own per-class cap)


def decode_yolov8_raw(pred: np.ndarray, conf: float, iou_thr: float, max_det: int) -> np.ndarray:
    """YOLOv8 FP32 head output (1, 4+nc, N): xywh + per-class scores (sigmoid already applied).

    Per-class thresholding + per-class NMS. This is the same semantic as the Hailo
    yolov8 NMS post-process (every class scored separately), so FP32 and INT8 rows match.
    """
    p = pred[0].T  # (N, 4+nc)
    xywh, scores = p[:, :4], p[:, 4:]
    ai, ci = np.nonzero(scores >= conf)
    if ai.size == 0:
        return EMPTY
    if ai.size > MAX_NMS:   # review fix F5: keep the MAX_NMS best candidates (Ultralytics does the same with max_nms);
        top = np.argpartition(-scores[ai, ci], MAX_NMS)[:MAX_NMS]   # numpy NMS on 30k boxes took 4-6 s per image
        ai, ci = ai[top], ci[top]
    b = xywh[ai]
    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    dets = np.concatenate([xyxy, scores[ai, ci][:, None], ci[:, None].astype(np.float32)], 1)
    return nms_per_class(dets, iou_thr, max_det)


def decode_fp32(pred: np.ndarray, nc: int, conf: float, iou_thr: float, max_det: int) -> np.ndarray:
    """YOLOv8 detection output (1, 4+nc, N) -> (K,6) [x1,y1,x2,y2,score,cls] in the 640 letterbox."""
    if pred.ndim == 3 and pred.shape[1] == 4 + nc:
        return decode_yolov8_raw(pred, conf, iou_thr, max_det)
    raise ValueError(f"Unexpected model output shape {pred.shape} for nc={nc}")


COCO_IDS = {"bottle": 39, "wine glass": 40, "cup": 41, "fork": 42, "knife": 43, "spoon": 44, "cell phone": 67}


def collapse_coco_scores(pred: np.ndarray, cfg: dict) -> np.ndarray:
    """COCO YOLOv8 output (1, 84, N) -> (1, 4+nc, N): each bin class takes the max score of the COCO
    classes mapped to it (configs/classes.yaml coco_zero_shot); unmapped COCO classes are dropped,
    bin classes without a COCO source stay at 0. NMS then runs in bin-class space like every other row."""
    if pred.shape[1] != 84:
        raise ValueError(f"expected a COCO model output (1,84,N), got {pred.shape}")
    out = np.zeros((1, 4 + cfg["nc"], pred.shape[2]), dtype=pred.dtype)
    out[0, :4] = pred[0, :4]
    for name, sources in cfg["coco_zero_shot"].items():
        out[0, 4 + cfg["names"].index(name)] = pred[0, [4 + COCO_IDS[s] for s in sources]].max(0)
    return out


def decode_hailo_nms(by_class: list, size: int, max_det: int) -> np.ndarray:
    """HailoRT NMS-by-class output: per class an (n,5) array [y1,x1,y2,x2,score], coords in 0..1."""
    out = []
    for c, arr in enumerate(by_class):
        a = np.asarray(arr, dtype=np.float32).reshape(-1, 5)
        if len(a):
            out.append(np.stack([a[:, 1] * size, a[:, 0] * size, a[:, 3] * size, a[:, 2] * size, a[:, 4],
                                 np.full(len(a), c, np.float32)], 1))
    if not out:
        return EMPTY
    out = np.concatenate(out)
    return out[out[:, 4].argsort()[::-1][:max_det]]


# ----------------------------------------------------------------------------- timing
def stats_ms(samples_s: list[float]) -> dict:
    a = np.asarray(samples_s, dtype=np.float64) * 1e3
    return {
        "n": int(a.size),
        "mean_ms": float(a.mean()),
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "fps": float(1e3 / a.mean()),
    }


def time_inference(infer, warmup: int, runs: int, sync=None) -> dict:
    """Time infer() (no arguments, fixed input): `warmup` untimed runs, then `runs` timed runs."""
    for _ in range(warmup):
        infer()
    if sync:
        sync()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        infer()
        if sync:
            sync()
        t.append(time.perf_counter() - t0)
    return stats_ms(t)


class StageTimer:
    """Accumulates per-frame stage times (capture / preprocess / inference / postprocess)."""

    def __init__(self):
        self.t: dict[str, list[float]] = {}

    def add(self, stage: str, seconds: float):
        self.t.setdefault(stage, []).append(seconds)

    def summary(self, skip: int = 0) -> dict:
        stages = {k: stats_ms(v[skip:]) for k, v in self.t.items() if len(v) > skip}
        n = min(len(v) for v in self.t.values())
        total = [sum(self.t[k][i] for k in self.t) for i in range(skip, n)]
        return {"stages": stages, "total": stats_ms(total) if total else None, "includes": sorted(self.t)}


def write_run(path: Path, payload: dict):
    path.write_text(json.dumps(payload))
    print(f"[ok] wrote {path}")


def accuracy_pass(cfg, images, infer_fn, post_fn, prep_fn):
    """Predictions at conf = eval.conf on every image of the split, mapped back to original pixels."""
    import cv2

    ev, size = cfg["eval"], cfg["eval"]["imgsz"]
    preds, sizes = {}, {}
    for p in images:
        img = cv2.imread(str(p))
        lb, r, pad = letterbox(img, size)
        dets = post_fn(infer_fn(prep_fn(lb)), ev["conf"])
        h, w = img.shape[:2]
        preds[p.stem] = np.round(scale_back(dets, r, pad, (w, h)), 4).tolist()
        sizes[p.stem] = [w, h]
    return preds, sizes


def e2e_pass(cfg, images, infer_fn, post_fn, prep_fn, sync=None):
    """preprocess + inference + postprocess per image at the deployment confidence (image already decoded)."""
    import cv2

    size, timer = cfg["eval"]["imgsz"], StageTimer()
    for p in images:
        img = cv2.imread(str(p))
        t0 = time.perf_counter()
        lb, r, pad = letterbox(img, size)
        x = prep_fn(lb)
        t1 = time.perf_counter()
        raw = infer_fn(x)
        if sync:
            sync()
        t2 = time.perf_counter()
        scale_back(post_fn(raw, deploy_conf(cfg)), r, pad, img.shape[1::-1])
        t3 = time.perf_counter()
        timer.add("preprocess", t1 - t0), timer.add("inference", t2 - t1), timer.add("postprocess", t3 - t2)
    return timer.summary(skip=min(5, len(images) - 1))


def latency_pass(cfg, images, infer_fn, prep_fn, sync=None):
    """Pure inference: warmup + timed runs on one fixed 640x640 input, batch 1."""
    import cv2

    lb, _, _ = letterbox(cv2.imread(str(images[0])), cfg["eval"]["imgsz"])
    x = prep_fn(lb)
    return time_inference(lambda: infer_fn(x), cfg["latency"]["warmup_runs"], cfg["latency"]["timed_runs"], sync)


def run_benchmark_passes(cfg, images, infer_fn, post_fn, prep_fn, sync=None, latency=True):
    """Accuracy pass, then (optionally) end-to-end and pure-inference timing.
    prep_fn(img_bgr_640) -> engine input; infer_fn(x) -> raw output; post_fn(raw, conf) -> (N,6) in 640 space."""
    preds, sizes = accuracy_pass(cfg, images, infer_fn, post_fn, prep_fn)
    if not latency:
        return preds, sizes, None, None
    e2e = e2e_pass(cfg, images, infer_fn, post_fn, prep_fn, sync)
    lat = latency_pass(cfg, images, infer_fn, prep_fn, sync)
    return preds, sizes, e2e, lat
