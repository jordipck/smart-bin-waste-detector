"""Write results/progress_report.md: the tables and facts for the progress report, from measured files only.

    python -m eval.make_report

Anything not measured is written as "pending". Convert with pandoc if a Word/PDF version is needed.
"""
import json

import pandas as pd

from .common import load_cfg, operating_point, repo_path
from .make_charts import load, size_row


def main():
    cfg = load_cfg()
    res = repo_path(cfg["paths"]["results_dir"])
    df, t, ev, aug = load(cfg), cfg["train"], cfg["eval"], cfg["train"]["augment"]
    op = operating_point(cfg)
    comp = json.loads((res / "hailo_compile_info.json").read_text()) if (res / "hailo_compile_info.json").exists() else {}
    n_ok = int((df.status == "measured").sum())
    read = lambda f: (res / f).read_text() if (res / f).exists() else "pending (run the generator)\n"
    a = aug["albumentations"]
    L = ["# Progress report tables: bin-level waste detection (YOLOv8, TACO)", "",
         f"Status: **{n_ok} of {len(df)} rows measured on val**. All numbers below are from the val split; the TACO test split "
         "and the station test set are reserved for the final report.", "",
         "## Data", "",
         "TACO official annotations (Proença & Simões, 2020, CC BY 4.0), remapped to 4 bin classes "
         f"({', '.join(cfg['names'])}); every TACO category is mapped (none dropped). One fixed split made once, grouped by upload "
         "session so that photos from the same photographer / place never sit in two splits (lists in splits/, method in "
         "splits/split_meta.json). Flag: Metal bottle cap and Metal lid are mapped to Waste-to-Energy although metal does not "
         "burn (owner decision); they are 90 of the Waste-to-Energy boxes.", "",
         read("dataset_counts.md"),
         "## Training recipe (identical for every trained run)", "",
         f"- Ultralytics YOLOv8, imgsz {t['imgsz']}, {t['epochs']} epochs (no early stopping), batch {t['batch']}.",
         f"- {t['optimizer']} with momentum {t['momentum']}, lr0 {t['lr0']}, cosine schedule to lr0 x {t['lrf']}, "
         f"{t['warmup_epochs']} warm-up epochs, weight decay {t['weight_decay']}.",
         f"- Lighting augmentation: HSV (h {aug['hsv_h']}, s {aug['hsv_s']}, v {aug['hsv_v']})"
         + (f", random brightness/contrast (limits {a['brightness_limit']}/{a['contrast_limit']}, p {a['brightness_contrast_p']}), "
            f"random gamma {a['gamma_limit']} (p {a['gamma_p']}), CLAHE (p {a['clahe_p']})" if a["enabled"] else "")
         + "; Ultralytics default geometric augmentation.",
         "- Pretrained arm: COCO weights, all layers fine-tuned. Random-init arm: same architecture, same recipe, no pretrained weights.", "",
         "## Results on val", "", read("progress_table.md"),
         f"Evaluator: mAP at IoU 0.50 and 0.50:0.95, score threshold {ev['conf']}, NMS IoU {ev['iou_nms']}, max {ev['max_det']} detections. "
         + (f"Precision/recall at confidence {op['conf']}, chosen on val for {op['run']}." if op else
            "Precision/recall are at each row's own best-F1 confidence until the operating point is selected."), "",
         "Headline metric: 4-class mAP@0.5 (val_mAP50). val_mAP50_3cls is the same runs scored over Recycle, Waste-to-Energy "
         "and General only, reported alongside because Refused has very few val images (see the counts table); per-class AP "
         "columns show each class.", "",
         "Model selection note: each trained row uses Ultralytics' best.pt, the epoch with the best val fitness, so val "
         "numbers are slightly optimistic. The same rule applies to every arm, so comparisons stay like-for-like; the "
         "unbiased number is the single TACO-test reading in the final report.", "",
         "## Model size and precision (comparisons 2 and 3)", "",
         "| model | runtime | precision | val mAP@0.5 | val mAP@0.5:0.95 | inference ms (mean) | end-to-end ms | FPS | size MB |", "|---|---|---|---|---|---|---|---|---|"]
    f = lambda v, nd=3: "pending" if v is None or pd.isna(v) else f"{v:.{nd}f}"
    for s in "nsm":
        for rt in ("PyTorch", "ONNX Runtime", "HailoRT"):
            r = size_row(df, cfg, s, rt)
            g = (lambda k: None if r is None else r[k])
            L.append(f"| YOLOv8{s} | {rt} | {'INT8' if rt == 'HailoRT' else 'FP32'} | {f(g('val_mAP50'))} | {f(g('val_mAP50_95'))} | "
                     f"{f(g('latency_mean_ms'), 1)} | {f(g('e2e_latency_ms'), 1)} | {f(g('fps'), 1)} | {f(g('model_size_MB'), 1)} |")
    L += ["", "The s and m rows are single-seed (seed 0) unless the extra seeds in configs/benchmark.yaml were run.", ""]
    if comp:
        L.append("Hailo conversion as recorded:")
        for tag, c in comp.items():
            L.append(f"- {tag}: {c['status']}; {c['versions'].get('pip_hailo', '').replace(chr(10), ', ')}; hw_arch {c['hw_arch']}; "
                     f"optimization level {c['optimization_level_in_script']}; post-quantization {c['post_quantization'] or 'none'}; "
                     f"calibration images from {c['calibration']['split']}.")
    else:
        L.append("Hailo conversion: pending.")
    L += ["", "## Quantization", "",
          "Post-training quantization keeps every layer and neuron; it maps FP32 weights and activations to 8-bit integers using "
          "value ranges measured on calibration images from the training split. The accuracy change comes from rounding and "
          "clipping error. Removing neurons is pruning, which is not used here.", ""]
    charts = [c for c in sorted(res.glob("chart_*.png"))] if n_ok else []
    L += [f"![{c.stem}]({c.name})" for c in charts]
    (res / "progress_report.md").write_text("\n".join(L) + "\n")
    print(f"[ok] {res / 'progress_report.md'}")
    # Lecture 14 summary is written only when val run files (and labels or data/taco4) are available.
    try:
        from .lecture14_summary import write_summary
        curves = res / "curves"
        if not curves.is_dir():
            alt = repo_path("colab_results/results/curves")
            curves = alt if alt.is_dir() else None
        write_summary(cfg, curves_dir=curves)
    except (FileNotFoundError, ValueError, SystemExit) as e:
        print(f"[pending] lecture14_summary not written: {e}")


if __name__ == "__main__":
    main()
