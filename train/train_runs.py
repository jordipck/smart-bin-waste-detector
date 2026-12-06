"""Train the runs listed in configs/benchmark.yaml with one shared recipe.

    python -m train.train_runs --run yolov8n_pre_s0      # one run
    python -m train.train_runs --run all                 # every trained run, in config order

init: coco   -> start from COCO-pretrained weights (<arch>.pt), fine-tune all layers
init: random -> same architecture built from <arch>.yaml, random initialisation, pretrained=False
Everything else (data, epochs, optimizer, schedule, augmentation, batch, image size) is identical.
A finished run is skipped; an interrupted run (Colab disconnect) resumes from weights/last.pt.
Only train and val are given to the trainer: the generated data file has no test entry.
"""
import argparse
import json
import shutil
import time

import yaml

from eval.common import load_cfg, repo_path, run_spec, split_images


def data_yaml(cfg):
    root = repo_path(cfg["dataset"]["root"])
    for s in ("train", "val"):
        if not split_images(cfg, s):
            raise SystemExit(f"[abort] split '{s}' is empty")
    out = root / "data.generated.yaml"
    out.write_text(yaml.safe_dump({"path": str(root), "train": "train.txt", "val": "val.txt",
                                   "names": dict(enumerate(cfg["names"]))}, sort_keys=False, allow_unicode=True))
    return out


def lighting_transforms(a):
    if not a.get("enabled"):
        return None
    import albumentations as A

    return [
        A.RandomBrightnessContrast(brightness_limit=a["brightness_limit"], contrast_limit=a["contrast_limit"],
                                   p=a["brightness_contrast_p"]),
        A.RandomGamma(gamma_limit=tuple(a["gamma_limit"]), p=a["gamma_p"]),
        A.CLAHE(p=a["clahe_p"]),
    ]


def train_seconds(results_csv) -> float | None:
    """Review fix F9: total training time from Ultralytics results.csv ('time' column). The column restarts after a
    resume, so a drop in value starts a new segment; the sum covers every session, not only the last one."""
    import csv

    try:
        rows = list(csv.DictReader(open(results_csv)))
        ts = [float(r["time"]) for r in rows]
    except (OSError, KeyError, ValueError):
        return None
    total, prev = 0.0, 0.0
    for x in ts:
        total += x - prev if x >= prev else x
        prev = x
    return total


def timing_callback(tag, arch, epochs, chk):
    """Review fix F9: after `after_epochs` epochs print the measured s/epoch and the projected time of the full run,
    and warn if it exceeds the per-model limit in configs/benchmark.yaml (train.timing_check)."""
    times = []

    def cb(trainer):
        if trainer.epoch_time:
            times.append(trainer.epoch_time)
        if len(times) == chk["after_epochs"]:
            s = sum(times[1:]) / max(1, len(times) - 1) if len(times) > 1 else times[0]   # first epoch has start-up costs
            proj_h = s * epochs / 3600
            lim = chk["warn_hours"].get(arch, 2.0)
            print(f"\n[timing] {tag}: {s:.1f} s/epoch after {len(times)} epochs -> about {proj_h * 60:.0f} min for {epochs} epochs "
                  f"(limit for {arch}: {lim * 60:.0f} min)" + ("  [WARNING] over the limit: see README 'If training is too slow'" if proj_h > lim else "  [ok]"),
                  flush=True)
    return cb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="all")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    cfg = load_cfg()
    t, aug = cfg["train"], cfg["train"]["augment"]

    import torch
    import ultralytics
    from ultralytics import YOLO

    data = data_yaml(cfg)
    extra = lighting_transforms(aug["albumentations"])
    tags = [r for r, v in cfg["runs"].items() if v["kind"] == "train"] if a.run == "all" else [a.run]
    for tag in tags:
        spec = run_spec(cfg, tag)
        if spec["kind"] != "train":
            raise SystemExit(f"{tag} is not a trained run")
        run_dir = repo_path(t["project"]) / tag
        meta, last = run_dir / "benchmark_train_meta.json", run_dir / "weights" / "last.pt"
        if meta.exists():
            print(f"[skip] {tag}: already finished")
            continue
        pretrained = spec["init"] == "coco"
        kw = dict(
            data=str(data), imgsz=t["imgsz"], epochs=t["epochs"], patience=t["patience"], batch=t["batch"],
            seed=spec["seed"], deterministic=t["deterministic"], workers=t["workers"],
            optimizer=t["optimizer"], lr0=spec.get("lr0", t["lr0"]), lrf=t["lrf"], momentum=t["momentum"], weight_decay=t["weight_decay"],
            cos_lr=t["cos_lr"], warmup_epochs=t["warmup_epochs"], pretrained=pretrained, amp=True,
            cache=t.get("cache", False),     # review fix F4: decoded 640 px images cached as .npy -> ~1.7x faster data loading (measured on the box)
            hsv_h=aug["hsv_h"], hsv_s=aug["hsv_s"], hsv_v=aug["hsv_v"],
            device=a.device if a.device is not None else t["device"],
            project=str(repo_path(t["project"])), name=tag, exist_ok=True, plots=True,
        )
        if extra is not None:
            kw["augmentations"] = extra    # Ultralytics custom-Albumentations hook (replaces its default blur/CLAHE list)
        t0, resumed = time.time(), last.exists()
        if resumed:
            print(f"=== {tag}: resuming from {last} ===")
            m = YOLO(str(last))
            m.add_callback("on_fit_epoch_end", timing_callback(tag, spec["arch"], t["epochs"], t["timing_check"]))
            m.train(resume=True, **({"augmentations": extra} if extra is not None else {}))
        else:
            src = f"{spec['arch']}.pt" if pretrained else f"{spec['arch']}.yaml"
            print(f"=== {tag}: {src} ({'COCO-pretrained' if pretrained else 'random init'}), seed {spec['seed']}, lr0 {kw['lr0']} ===")
            m = YOLO(src)
            m.add_callback("on_fit_epoch_end", timing_callback(tag, spec["arch"], t["epochs"], t["timing_check"]))
            m.train(**kw)
        hours = (time.time() - t0) / 3600
        sec = train_seconds(run_dir / "results.csv")
        meta.write_text(json.dumps({
            "run": tag, **spec, "ultralytics": ultralytics.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "wall_hours_this_session": round(hours, 3), "resumed": resumed,
            "train_hours_all_sessions": round(sec / 3600, 3) if sec is not None else None,   # F9: from results.csv
            "settings": {k: (repr(v) if k == "augmentations" else v) for k, v in kw.items()},
        }, indent=2, default=str))
        curves = repo_path(cfg["paths"]["results_dir"]) / "curves"
        curves.mkdir(parents=True, exist_ok=True)
        for f in ("results.png", "results.csv"):       # Ultralytics training curves, kept with the results
            if (run_dir / f).exists():
                shutil.copy2(run_dir / f, curves / f"{tag}_{f}")
        total = sec / 3600 if sec is not None else hours
        print(f"[ok] {tag}: {total:.2f} h training over all sessions ({hours:.2f} h this session)"
              + ("  [WARNING] over the 2 h budget" if total > 2 else ""))


if __name__ == "__main__":
    main()
