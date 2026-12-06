"""Choose, on VAL only, (a) the best fine-tuned run and (b) the confidence threshold used for
deployment timing and for the fixed-threshold precision/recall of every row (comparison 2).

    python -m eval.select_operating_point [--run <tag>] [--runs-dir DIR] [--labels-dir DIR]

Best run = highest val mAP@0.5 among the COCO-initialised trained runs with a PyTorch val result.
Threshold (default, stored as `conf`): the confidence that minimises the 5-to-1 station cost
`5 * wrong_bin + 1 * fall_through` of that run on val. The older max-mean-F1 threshold is still
written as `conf_f1` so earlier tables can be reproduced.

Writes results/operating_point.json. Re-run the val predictions afterwards only if you want the
end-to-end timing at the new threshold (accuracy numbers do not depend on it).
"""
import argparse
import json
from pathlib import Path

from .common import load_cfg, repo_path, run_file, split_images
from .metrics import (REFUSED_RULE, evaluate, load_labels_dir, sweep_5to1_threshold,
                      _collect_dets_gts)


def _images_and_gts(cfg, labels_dir, sizes_by_run):
    """Return (images, gts_or_None). Prefer the dataset manifest; fall back to --labels-dir."""
    if labels_dir is not None:
        # Use the union of stems from the candidate run files; sizes come from the first one.
        sizes = next(iter(sizes_by_run.values()))
        stems = sorted(sizes)
        gts = load_labels_dir(labels_dir, stems, sizes)
        images = [Path(f"{s}.jpg") for s in stems]
        return images, gts
    return split_images(cfg, "val"), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="force a run instead of picking the best by val mAP50")
    ap.add_argument("--runs-dir", default=None, help="override results/runs (directory of *__val.json files)")
    ap.add_argument("--labels-dir", default=None,
                    help="YOLO txt labels named {stem}.txt; used when data/taco4 is not built")
    a = ap.parse_args()
    cfg = load_cfg()
    if a.runs_dir:
        cfg["paths"] = dict(cfg["paths"], runs_dir=str(Path(a.runs_dir)))

    # First pass: find candidate run files and load sizes (needed if we only have a labels dir).
    raw, sizes_by_run = {}, {}
    for tag, spec in cfg["runs"].items():
        f = run_file(cfg, tag, "pytorch_fp32_x86", "val")
        if spec["kind"] == "train" and spec["init"] == "coco" and not spec.get("post_selection") and f.exists() and (a.run in (None, tag)):
            raw[tag] = json.loads(f.read_text())
            sizes_by_run[tag] = raw[tag]["sizes"]
    if not raw:
        raise SystemExit("[pending] no fine-tuned run has a PyTorch val result yet.")

    images, gts = _images_and_gts(cfg, a.labels_dir, sizes_by_run)
    cands = {}
    for tag, r in raw.items():
        cands[tag] = evaluate(r["predictions"], r["sizes"], images, cfg["nc"], gts=gts)

    best = max(cands, key=lambda t: cands[t]["mAP50"])
    r_best = raw[best]
    dets_gts = _collect_dets_gts(r_best["predictions"], r_best["sizes"], images, gts)
    swept = sweep_5to1_threshold(dets_gts)
    b5 = swept["best"]
    conf_f1 = cands[best]["best_conf"]
    # also score the F1 point under the 5-to-1 cost, for the comparison table
    from .metrics import station_cost_for_images
    at_f1 = station_cost_for_images(dets_gts, float(conf_f1))
    out = {
        "run": best,
        "conf": round(b5["conf"], 3),
        "conf_5to1": round(b5["conf"], 3),
        "conf_f1": round(float(conf_f1), 3),
        "chosen_on": "val",
        "rule": ("best fine-tuned run by val mAP50; "
                 "conf = argmin (5*wrong_bin + 1*fall_through) on val (5-to-1 cost). "
                 "conf_f1 = argmax mean F1 on val, kept for comparison."),
        "rule_f1": "conf_f1 = argmax mean F1 on val",
        "tie_break": swept["tie_break"],
        "refused_rule": REFUSED_RULE,
        "cost_weights": b5["cost_weights"],
        "iou_match": 0.5,
        "val_mAP50": cands[best]["mAP50"],
        "cost_5to1": b5["cost"],
        "wrong_bin": b5["wrong_bin"],
        "fall_through": b5["fall_through"],
        "ask_rate_item": b5["ask_rate_item"],
        "ask_rate_image": b5["ask_rate_image"],
        "n_images": b5["n_images"],
        "n_gt": b5["n_gt"],
        "at_f1": {
            "conf": round(float(conf_f1), 3),
            "cost": at_f1["cost"],
            "wrong_bin": at_f1["wrong_bin"],
            "fall_through": at_f1["fall_through"],
            "ask_rate_item": at_f1["ask_rate_item"],
            "ask_rate_image": at_f1["ask_rate_image"],
        },
        "candidates": {t: m["mAP50"] for t, m in cands.items()},
    }
    dest = repo_path(cfg["paths"]["results_dir"]) / "operating_point.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if not cfg["runs"][best].get("deploy"):
        print(f"[note] {best} is not one of the deploy runs: export and compile it too "
              f"(python -m export.export_onnx --run {best}; python -m hailo.compile_hef --run {best}).")


if __name__ == "__main__":
    main()
