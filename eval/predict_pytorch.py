"""PyTorch FP32 predictions (+ latency on val) for a run.

    python -m eval.predict_pytorch --run yolov8n_pre_s0            # val (default)
    python -m eval.predict_pytorch --run baseline_coco             # COCO YOLOv8n, no fine-tuning
    python -m eval.predict_pytorch --run all
    python -m eval.predict_pytorch --run yolov8n_pre_s0 --split test --final   # final reading only

Runs the Ultralytics network directly (fused, eval mode) and uses the shared letterbox / decode / NMS
from eval.common, exactly like the ONNX and Hailo rows.
"""
import argparse

import numpy as np

from .common import (RUNTIMES, add_split_args, best_pt, collapse_coco_scores, decode_fp32, guard_split, host_info, load_cfg, run_spec,
                     run_benchmark_passes, run_file, settings_block, split_images, to_nchw_float, write_run)

RT = "pytorch_fp32_x86"


def run(cfg, tag, split, device, latency):
    import torch
    import ultralytics
    from ultralytics import YOLO

    spec = run_spec(cfg, tag)
    if spec["kind"] == "trivial":
        return
    zero_shot = spec["kind"] == "coco_zeroshot"
    pt = f"{spec['arch']}.pt" if zero_shot else best_pt(cfg, tag)
    if not zero_shot and not pt.exists():
        print(f"[pending] {tag}: {pt} not found (train first)")
        return
    images = split_images(cfg, split)
    if not images:
        print(f"[pending] {tag}: split '{split}' has no images")
        return
    dev = torch.device("cpu" if device == "cpu" or not torch.cuda.is_available() else f"cuda:{device}")
    yolo = YOLO(str(pt))
    net = yolo.model.float().fuse().eval().to(dev)
    ev = cfg["eval"]

    @torch.inference_mode()
    def infer(x):
        y = net(torch.from_numpy(x).to(dev))
        return y[0] if isinstance(y, (list, tuple)) else y

    def post(y, conf):
        y = y.cpu().numpy()
        if zero_shot:
            y = collapse_coco_scores(y, cfg)
        return decode_fp32(y, cfg["nc"], conf, ev["iou_nms"], ev["max_det"])

    sync = torch.cuda.synchronize if dev.type == "cuda" else None
    preds, sizes, e2e, lat = run_benchmark_passes(cfg, images, infer, post, to_nchw_float, sync, latency)
    precision, runtime, device_name = RUNTIMES[RT]
    hw = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    from pathlib import Path

    size = Path(yolo.ckpt_path).stat().st_size / 1e6 if getattr(yolo, "ckpt_path", None) and Path(yolo.ckpt_path).exists() else None
    write_run(run_file(cfg, tag, RT, split), {
        "run": tag, "split": split, "runtime_tag": RT, "precision": precision, "runtime": runtime, "device": device_name,
        "model_file": str(pt), "model_size_MB": size,
        "predictions": preds, "sizes": sizes, "e2e": e2e, "latency": lat, "settings": settings_block(cfg),
        "versions": {"torch": torch.__version__, "ultralytics": ultralytics.__version__, "numpy": np.__version__},
        "host": {**host_info(), "accelerator": hw},
        "notes": f"x86 {hw}" + ("; COCO weights, no fine-tuning, COCO classes mapped to bins" if zero_shot else ""),
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="all")
    ap.add_argument("--device", default=None, help="GPU index or 'cpu' (default: train.device)")
    ap.add_argument("--no-latency", action="store_true", help="accuracy pass only")
    add_split_args(ap)
    a = ap.parse_args()
    cfg = load_cfg()
    guard_split(cfg, a.split, a.final, f"pytorch:{a.run}")
    dev = str(a.device if a.device is not None else cfg["train"]["device"])
    for tag in (cfg["runs"] if a.run == "all" else [a.run]):
        run(cfg, tag, a.split, dev, latency=not a.no_latency and a.split == "val")
