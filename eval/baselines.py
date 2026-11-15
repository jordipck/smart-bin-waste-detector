"""Experiment 1, trivial baseline: on every image predict ONE box, the mean training box
(mean of the normalised cx, cy, w, h over all training boxes), labelled with the majority training
class, confidence 1.0. Scored by the same evaluator as every other row.

    python -m eval.baselines [--split val]

(The simple baseline, COCO-pretrained YOLOv8n without fine-tuning, is `python -m eval.predict_pytorch --run baseline_coco`.)
"""
import argparse
from collections import Counter

import numpy as np

from .common import add_split_args, guard_split, label_path, load_cfg, run_file, settings_block, split_images, write_run

RUN = "baseline_trivial"


def fit(train_images) -> dict:
    rows = []
    for p in train_images:
        lp = label_path(p)
        if lp.exists() and lp.stat().st_size:
            rows.append(np.loadtxt(lp, ndmin=2, dtype=np.float64)[:, :5])
    a = np.concatenate(rows)
    cls, n = Counter(a[:, 0].astype(int)).most_common(1)[0]
    return {"class": int(cls), "class_share": n / len(a), "box_xywh_norm": a[:, 1:5].mean(0).tolist(), "n_train_boxes": int(len(a))}


def predict(model: dict, sizes: dict) -> dict:
    cx, cy, w, h = model["box_xywh_norm"]
    return {k: [[(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H, 1.0, model["class"]]]
            for k, (W, H) in sizes.items()}


def main():
    ap = argparse.ArgumentParser()
    add_split_args(ap)
    a = ap.parse_args()
    cfg = load_cfg()
    guard_split(cfg, a.split, a.final, RUN)
    images = split_images(cfg, a.split)
    if not images:
        print(f"[pending] split '{a.split}' has no images")
        return
    from PIL import Image

    model = fit(split_images(cfg, "train"))
    sizes = {p.stem: list(Image.open(p).size) for p in images}
    write_run(run_file(cfg, RUN, "pytorch_fp32_x86", a.split), {
        "run": RUN, "split": a.split, "precision": "n/a", "runtime": "none (constant prediction)", "device": "n/a",
        "predictions": predict(model, sizes), "sizes": sizes, "e2e": None, "latency": None, "model_size_MB": None,
        "settings": settings_block(cfg), "baseline": model,
        "notes": f"mean training box, class '{cfg['names'][model['class']]}' ({model['class_share']:.1%} of training boxes)",
    })


if __name__ == "__main__":
    main()
