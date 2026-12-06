"""Lecture 14 responsible-use summary: one honest number, 5-to-1 ask rate, compute.

    python -m eval.lecture14_summary [--runs-dir DIR] [--labels-dir DIR] [--curves-dir DIR]
                                     [--annotations PATH] [--bootstrap 1000]

Validation only. Never reads taco_test or station_test. Writes
results/lecture14_summary.json and results/lecture14_summary.md.

If data/taco4 is not built, pass --labels-dir (YOLO txt named {stem}.txt) and --runs-dir
pointing at the saved val prediction JSONs. --annotations (official TACO annotations.json)
can be used once to materialise val-only labels under --labels-dir.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .common import deploy_runs, guard_split, load_cfg, operating_point, repo_path, run_file, split_images
from .metrics import REFUSED_RULE, evaluate, load_labels_dir

BOOTSTRAP_DEFAULT = 1000


def materialize_val_labels(ann_path: Path, cfg: dict, out_dir: Path) -> dict:
    """Write YOLO labels for the committed VAL split only (never test or train).

    Normalised coordinates are computed from the official annotation width/height, which stay
    valid after the max-side-1280 resize used at training and evaluation time.
    """
    from tools.remap_labels import category_lut, read_splits

    ann = json.loads(Path(ann_path).read_text())
    lut, rep = category_lut(ann, cfg)
    if rep["not_in_taco"] or rep["duplicates"]:
        raise SystemExit(f"[abort] mapping check failed: {rep}")
    splits = read_splits(cfg)
    val_files = set(splits["val"])
    imgs = {im["id"]: im for im in ann["images"]}
    labels = {}
    for an in ann["annotations"]:
        im = imgs[an["image_id"]]
        if im["file_name"] not in val_files or an["category_id"] not in lut:
            continue
        x, y, w, h = an["bbox"]
        x1, y1 = max(0.0, x) / im["width"], max(0.0, y) / im["height"]
        x2, y2 = min(im["width"], x + w) / im["width"], min(im["height"], y + h) / im["height"]
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            continue
        c = lut[an["category_id"]]
        labels.setdefault(im["file_name"], []).append(
            f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    counts = {i: 0 for i in range(cfg["nc"])}
    img_with = {i: 0 for i in range(cfg["nc"])}
    from .common import flat_name
    for f, rows in labels.items():
        stem = Path(flat_name(f)).stem
        (out_dir / f"{stem}.txt").write_text("\n".join(rows) + "\n")
        written += 1
        cs = [int(r.split()[0]) for r in rows]
        for c in range(cfg["nc"]):
            k = cs.count(c)
            counts[c] += k
            if k:
                img_with[c] += 1
    missing = [f for f in val_files if f not in labels]
    summary = {"n_val_listed": len(val_files), "n_written": written, "n_val_without_box": len(missing),
               "boxes": counts, "images_with": img_with, "labels_dir": str(out_dir)}
    print(f"[ok] wrote {written} val label files to {out_dir} (boxes {counts})")
    if missing:
        print(f"[note] {len(missing)} val images have no mapped box and were not written")
    return summary


def training_time_from_curves(curves_dir: Path | None) -> dict:
    """Sum Ultralytics results.csv `time` (cumulative wall-clock seconds) over trained runs.

    Returns one entry per CSV and a total. Missing files or a missing `time` column are reported
    as such; no number is invented.
    """
    runs = {}
    if curves_dir is None or not Path(curves_dir).is_dir():
        return {"runs": runs, "total_seconds": None, "total_hours": None,
                "source": None, "hardware": None,
                "note": "no curves directory found; training hours not computed"}
    curves_dir = Path(curves_dir)
    missing_time = []
    total = 0.0
    found = 0
    for p in sorted(curves_dir.glob("*_results.csv")):
        tag = p.name.replace("_results.csv", "")
        with p.open() as f:
            rows = list(csv.DictReader(f))
        if not rows or "time" not in rows[0]:
            missing_time.append(p.name)
            runs[tag] = {"status": "missing_time_column", "path": str(p)}
            continue
        try:
            seconds = float(rows[-1]["time"])
        except (TypeError, ValueError):
            missing_time.append(p.name)
            runs[tag] = {"status": "unparseable_time", "path": str(p)}
            continue
        hours = seconds / 3600.0
        runs[tag] = {"status": "measured", "seconds": seconds, "hours": hours,
                     "epochs": len(rows), "path": str(p)}
        total += seconds
        found += 1
    note = ("Ultralytics results.csv `time` column is cumulative training-loop wall-clock seconds "
            "(not including dataset download, remapping, evaluation-only jobs, or export).")
    if missing_time:
        note += f" Missing or unparseable time in: {missing_time}."
    if found == 0:
        return {"runs": runs, "total_seconds": None, "total_hours": None,
                "source": str(curves_dir), "hardware": None, "note": note}
    return {"runs": runs, "total_seconds": total, "total_hours": total / 3600.0,
            "n_runs_measured": found, "source": str(curves_dir),
            "hardware": "Tesla T4 (as recorded in the Colab val run JSONs / progress report)",
            "note": note}


def _ci_overlap(a, b) -> bool | None:
    if a is None or b is None or None in a or None in b:
        return None
    return not (a[1] < b[0] or b[1] < a[0])


def _spread(values: list[float]) -> dict | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    out = {"n": int(len(arr)), "mean": float(arr.mean()), "min": float(arr.min()), "max": float(arr.max())}
    out["std"] = float(arr.std(ddof=1)) if len(arr) > 1 else None
    return out


def _fmt_ci(ci) -> str:
    if not ci or None in ci:
        return "pending"
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def _fmt_pct(x) -> str:
    return "pending" if x is None else f"{100 * x:.1f}%"


def _fmt(x, nd=4) -> str:
    return "pending" if x is None else f"{x:.{nd}f}"


def _images_gts(cfg, labels_dir, sizes):
    if labels_dir is not None:
        stems = sorted(sizes)
        gts = load_labels_dir(labels_dir, stems, sizes)
        images = [Path(f"{s}.jpg") for s in stems]
        return images, gts
    return split_images(cfg, "val"), None


def _hardware_from_run(r: dict) -> str | None:
    host = r.get("host") or {}
    notes = r.get("notes") or ""
    acc = host.get("accelerator") or ""
    if acc:
        return acc
    if "Tesla T4" in notes or "T4" in notes:
        return "Tesla T4"
    return None


def score_runs(cfg, labels_dir, bootstrap: int, seed: int = 0, conf_fixed: float | None = None) -> dict:
    """Evaluate every available PyTorch-val (and FP32/INT8 deploy) run on val only."""
    cache_sizes, out, hardware = {}, {}, set()
    plan = [(run, "pytorch_fp32_x86") for run in cfg["runs"]]
    for run in deploy_runs(cfg):
        plan += [(run, "onnx_fp32_pi5cpu"), (run, "hailo_int8_pi5")]

    images = gts = None
    for run, rt in plan:
        f = run_file(cfg, run, rt, "val")
        if not f.exists():
            out.setdefault(run, {})[rt] = {"status": "pending", "path": str(f)}
            continue
        r = json.loads(f.read_text())
        if r.get("split") and r["split"] != "val":
            raise SystemExit(f"[refused] {f} is split={r['split']}; lecture14_summary is val-only.")
        if images is None:
            images, _ = _images_gts(cfg, labels_dir, r["sizes"])
        # Reload labels in this run's pixel space. Pi 5 val JSONs record 320px thumbnail
        # sizes; Colab PyTorch JSONs record 1280px sizes. Reusing one gts dict would
        # mis-scale boxes and invalidate FP32 vs INT8 mAP.
        if labels_dir is not None:
            gts = load_labels_dir(labels_dir, [im.stem for im in images], r["sizes"])
        else:
            gts = None
        hw = _hardware_from_run(r)
        if hw:
            hardware.add(hw)
        metrics = evaluate(r["predictions"], r["sizes"], images, cfg["nc"],
                           bootstrap=bootstrap, seed=seed, conf_fixed=conf_fixed, gts=gts)
        entry = {
            "status": "measured",
            "path": str(f),
            "metrics": metrics,
            "model_size_MB": r.get("model_size_MB"),
            "latency": r.get("latency"),
            "e2e": r.get("e2e"),
            "device": r.get("device"),
            "precision": r.get("precision"),
            "host": r.get("host"),
            "notes": r.get("notes"),
        }
        out.setdefault(run, {})[rt] = entry
    return {"runs": out, "hardware": sorted(hardware), "n_images": (len(images) if images else None)}


def _metric_block(entry, names) -> dict | None:
    if not entry or entry.get("status") != "measured":
        return None
    m = entry["metrics"]
    st = m.get("station") or {}
    per = {}
    for c, n in enumerate(names):
        v = m.get("per_class", {}).get(c) or m.get("per_class", {}).get(str(c)) or {}
        per[n] = {
            "AP50": v.get("AP50"), "n_gt": v.get("n_gt"),
            "recall": v.get("recall"), "precision": v.get("precision"),
            "tp": v.get("tp"), "fp": v.get("fp"), "fn": v.get("fn"),
            "recall_ci95": v.get("recall_ci95"),
        }
    return {
        "mAP50": m.get("mAP50"),
        "mAP50_95": m.get("mAP50_95"),
        "mAP50_ci95": m.get("mAP50_ci95"),
        "n_images": m.get("n_images"),
        "n_gt": m.get("n_gt"),
        "at_conf": m.get("at_conf"),
        "ask_rate_item": st.get("ask_rate_item"),
        "ask_rate_image": st.get("ask_rate_image"),
        "ask_rate_item_ci95": m.get("ask_rate_item_ci95"),
        "ask_rate_image_ci95": m.get("ask_rate_image_ci95"),
        "wrong_bin": st.get("wrong_bin"),
        "fall_through": st.get("fall_through"),
        "cost": st.get("cost"),
        "per_class": per,
        "latency_mean_ms": (entry.get("latency") or {}).get("mean_ms"),
        "e2e_mean_ms": ((entry.get("e2e") or {}).get("total") or {}).get("mean_ms"),
        "model_size_MB": entry.get("model_size_MB"),
        "device": entry.get("device"),
        "precision": entry.get("precision"),
    }


def survival_comparisons(blocks: dict, seed_groups: dict) -> list[dict]:
    """State which gaps survive uncertainty (conservative: disjoint 95% CIs, plus seed spread).

    'Survive' here is a reporting heuristic, not a formal hypothesis test: two arms are said
    not to survive if their image-level bootstrap 95% CIs overlap, or (when 3 seeds exist)
    if the mean gap is smaller than the combined seed spread.
    """
    rows = []

    def add(name, a_name, b_name, a, b, a_spread=None, b_spread=None):
        if a is None or b is None or a.get("mAP50") is None or b.get("mAP50") is None:
            rows.append({"comparison": name, "a": a_name, "b": b_name, "verdict": "pending",
                         "reason": "one or both arms have not been measured on val yet"})
            return
        gap = a["mAP50"] - b["mAP50"]
        overlap = _ci_overlap(a.get("mAP50_ci95"), b.get("mAP50_ci95"))
        reason_bits = [f"Δ mAP@0.5 = {gap:+.4f} ({a_name} {a['mAP50']:.4f} vs {b_name} {b['mAP50']:.4f})"]
        if a.get("mAP50_ci95") and b.get("mAP50_ci95"):
            reason_bits.append(f"95% CI {a_name} {_fmt_ci(a['mAP50_ci95'])}, {b_name} {_fmt_ci(b['mAP50_ci95'])}")
            reason_bits.append("CIs overlap" if overlap else "CIs are disjoint")
        else:
            reason_bits.append("no bootstrap CI available")
        if a_spread and a_spread.get("std") is not None:
            reason_bits.append(f"{a_name} 3-seed mean {a_spread['mean']:.4f} ± {a_spread['std']:.4f} "
                               f"(min {a_spread['min']:.4f}, max {a_spread['max']:.4f})")
        if b_spread and b_spread.get("std") is not None:
            reason_bits.append(f"{b_name} 3-seed mean {b_spread['mean']:.4f} ± {b_spread['std']:.4f} "
                               f"(min {b_spread['min']:.4f}, max {b_spread['max']:.4f})")
        # Verdict: disjoint CIs => survives. Overlap => does not survive. If 3-seed means exist,
        # also require |gap of means| to exceed roughly 2 combined SE (informal).
        survives = (overlap is False)
        if a_spread and b_spread and a_spread.get("std") is not None and b_spread.get("std") is not None:
            mean_gap = a_spread["mean"] - b_spread["mean"]
            # informal two-sample SE using sample std / sqrt(n)
            se = ((a_spread["std"] ** 2) / a_spread["n"] + (b_spread["std"] ** 2) / b_spread["n"]) ** 0.5
            seed_clear = abs(mean_gap) > 2 * se if se else abs(mean_gap) > 0
            reason_bits.append(f"3-seed mean gap {mean_gap:+.4f}, informal 2·SE={2 * se:.4f} "
                               f"({'exceeds' if seed_clear else 'does not exceed'} 2·SE)")
            survives = survives and seed_clear if overlap is False else False
        elif overlap is None:
            survives = None
        verdict = "survives uncertainty" if survives else ("pending" if survives is None else
                                                           "does not survive uncertainty (CIs overlap or gap inside seed noise)")
        rows.append({"comparison": name, "a": a_name, "b": b_name, "gap_mAP50": gap,
                     "ci_overlap": overlap, "verdict": verdict, "reason": "; ".join(reason_bits),
                     "a_mAP50": a["mAP50"], "b_mAP50": b["mAP50"],
                     "a_ci95": a.get("mAP50_ci95"), "b_ci95": b.get("mAP50_ci95")})

    add("pretrained vs random-init (YOLOv8n, seed 0, val)",
        "yolov8n_pre_s0", "yolov8n_scratch_s0",
        blocks.get("yolov8n_pre_s0"), blocks.get("yolov8n_scratch_s0"),
        seed_groups.get("yolov8n_pre"), seed_groups.get("yolov8n_scratch"))
    add("YOLOv8s vs YOLOv8n (pretrained, seed 0, val)",
        "yolov8s_pre_s0", "yolov8n_pre_s0",
        blocks.get("yolov8s_pre_s0"), blocks.get("yolov8n_pre_s0"))
    add("YOLOv8m vs YOLOv8n (pretrained, seed 0, val)",
        "yolov8m_pre_s0", "yolov8n_pre_s0",
        blocks.get("yolov8m_pre_s0"), blocks.get("yolov8n_pre_s0"))
    add("YOLOv8m vs YOLOv8s (pretrained, seed 0, val)",
        "yolov8m_pre_s0", "yolov8s_pre_s0",
        blocks.get("yolov8m_pre_s0"), blocks.get("yolov8s_pre_s0"))
    add("pretrained YOLOv8n vs COCO zero-shot baseline (val)",
        "yolov8n_pre mean or s0", "baseline_coco",
        blocks.get("yolov8n_pre_s0"), blocks.get("baseline_coco"),
        seed_groups.get("yolov8n_pre"), None)
    add("pretrained YOLOv8n vs trivial baseline (val)",
        "yolov8n_pre_s0", "baseline_trivial",
        blocks.get("yolov8n_pre_s0"), blocks.get("baseline_trivial"),
        seed_groups.get("yolov8n_pre"), None)
    add("FP32 (x86 PyTorch) vs INT8 (Pi 5 + Hailo-8L), same run / threshold, val",
        "pytorch_fp32_x86", "hailo_int8_pi5",
        blocks.get("fp32_deploy"), blocks.get("int8_deploy"))
    return rows


def _md(summary: dict, names: list[str]) -> str:
    op = summary["operating_point"] or {}
    train = summary["training_hours"]
    L = ["# Lecture 14 summary (validation only)", "",
         "All numbers below are from the **val** split. The TACO test split and `station_test/` "
         "have not been read. Image-level bootstrap 95% CIs use the configured number of resamples. "
         "A difference is said to 'survive uncertainty' only when the bootstrap 95% CIs are disjoint "
         "(and, for 3-seed arms, the mean gap also exceeds an informal 2·SE). That is a reporting "
         "heuristic, not a formal hypothesis test.", ""]
    if op:
        L += ["## Operating point (chosen on val)", "",
              f"- Best fine-tuned run by val mAP@0.5: `{op.get('run')}` (mAP@0.5 = {_fmt(op.get('val_mAP50'))}).",
              f"- **5-to-1 threshold `conf` = {op.get('conf_5to1', op.get('conf'))}** "
              f"(cost = {op.get('cost_5to1')}: {op.get('wrong_bin')} wrong-bin events, "
              f"{op.get('fall_through')} fall-throughs; ask rate {_fmt_pct(op.get('ask_rate_item'))} of items, "
              f"{_fmt_pct(op.get('ask_rate_image'))} of images).",
              f"- Max-mean-F1 threshold `conf_f1` = {op.get('conf_f1')} "
              + (f"(cost {op['at_f1']['cost']}: {op['at_f1']['wrong_bin']} wrong-bin, "
                 f"{op['at_f1']['fall_through']} fall-through; ask rate "
                 f"{_fmt_pct(op['at_f1']['ask_rate_item'])} of items, "
                 f"{_fmt_pct(op['at_f1']['ask_rate_image'])} of images)." if op.get("at_f1") else "."),
              f"- Cost weights: 5 × wrong bin + 1 × fall-through. Tie-break: {op.get('tie_break')}.",
              f"- Refused handling: {op.get('refused_rule', REFUSED_RULE)}",
              f"- Split sizes at this operating point: n_images = {op.get('n_images')}, n_gt = {op.get('n_gt')}.",
              ""]
    L += ["## Headline metric, n, 95% CI, seed spread, baseline floor", "",
          "| arm | n images | n boxes | mAP@0.5 | 95% CI | 3-seed mean ± std (min–max) | ask rate (item) | ask rate (image) |",
          "|---|---:|---:|---:|---|---|---:|---:|"]
    for row in summary["headline_rows"]:
        spread = row.get("spread")
        sp = "single seed" if not spread else (
            f"{spread['mean']:.4f} ± {spread['std']:.4f} ({spread['min']:.4f}–{spread['max']:.4f})"
            if spread.get("std") is not None else f"{spread['mean']:.4f} (n={spread['n']})"
        )
        L.append(f"| {row['arm']} | {row['n_images'] if row['n_images'] is not None else 'pending'} | "
                 f"{row['n_gt'] if row['n_gt'] is not None else 'pending'} | {_fmt(row.get('mAP50'))} | "
                 f"{_fmt_ci(row.get('mAP50_ci95'))} | {sp} | "
                 f"{_fmt_pct(row.get('ask_rate_item'))} | {_fmt_pct(row.get('ask_rate_image'))} |")
    L += ["", "Baseline floor: the trivial constant predictor and the COCO YOLOv8n zero-shot model "
          "(no fine-tuning). Any claim about a trained model has to sit above this floor and outside its interval.", ""]
    L += ["## Per-class recall at the 5-to-1 threshold (val)", ""]
    for arm, per in summary.get("per_class_by_arm", {}).items():
        L += [f"### {arm}", "",
              "| class | n_gt | tp | fp | fn | recall | recall 95% CI | precision | AP@0.5 |",
              "|---|---:|---:|---:|---:|---:|---|---:|---:|"]
        for n in names:
            v = per[n]
            L.append(f"| {n} | {v.get('n_gt')} | {v.get('tp')} | {v.get('fp')} | {v.get('fn')} | "
                     f"{_fmt(v.get('recall'))} | {_fmt_ci(v.get('recall_ci95'))} | "
                     f"{_fmt(v.get('precision'))} | {_fmt(v.get('AP50'))} |")
        L.append("")
    L += ["## Which differences survive uncertainty (val)", "",
          "| comparison | Δ mAP@0.5 | verdict | reason |", "|---|---:|---|---|"]
    for r in summary["survival"]:
        gap = "pending" if r.get("gap_mAP50") is None else f"{r['gap_mAP50']:+.4f}"
        L.append(f"| {r['comparison']} | {gap} | {r['verdict']} | {r['reason']} |")
    L += ["", "## Training compute (Tesla T4)", ""]
    if train.get("total_hours") is None:
        L.append(f"pending: {train.get('note')}")
    else:
        L.append(f"Total training-loop wall-clock: **{train['total_hours']:.3f} hours** "
                 f"({train['total_seconds']:.2f} s) summed over {train.get('n_runs_measured')} "
                 f"Ultralytics `*_results.csv` files. Hardware: {train.get('hardware')}.")
        L.append("")
        L.append("| run | epochs | seconds | hours | status |")
        L.append("|---|---:|---:|---:|---|")
        for tag, v in train["runs"].items():
            if v.get("status") == "measured":
                L.append(f"| {tag} | {v['epochs']} | {v['seconds']:.2f} | {v['hours']:.4f} | measured |")
            else:
                L.append(f"| {tag} |  |  |  | {v['status']} |")
        L += ["", train.get("note", "")]
    dep = summary["deployment"]
    L += ["", "## Deployment package and monitoring", "",
          f"- Target device: Raspberry Pi 5, FP32 ONNX Runtime on CPU vs. INT8 Hailo-8L.",
          f"- Pi 5 CPU FP32 latency: {dep['pi5_cpu_fp32']}.",
          f"- Pi 5 + Hailo-8L INT8 latency: {dep['pi5_hailo_int8']}.",
          f"- Package contents: {dep['package']}",
          f"- What a monitor should watch: {dep['monitor']}",
          ""]
    return "\n".join(L) + "\n"


def write_summary(cfg, labels_dir=None, curves_dir=None, bootstrap=BOOTSTRAP_DEFAULT, seed=0):
    res = repo_path(cfg["paths"]["results_dir"])
    res.mkdir(parents=True, exist_ok=True)
    op = operating_point(cfg)
    conf_fixed = float(op["conf"]) if op else None
    scored = score_runs(cfg, labels_dir, bootstrap, seed, conf_fixed)
    names = cfg["names"]

    def block(run, rt="pytorch_fp32_x86"):
        return _metric_block(scored["runs"].get(run, {}).get(rt), names)

    # 3-seed groups
    seed_groups = {}
    for arch_init, members in (
        ("yolov8n_pre", ["yolov8n_pre_s0", "yolov8n_pre_s1", "yolov8n_pre_s2"]),
        ("yolov8n_scratch", ["yolov8n_scratch_s0", "yolov8n_scratch_s1", "yolov8n_scratch_s2"]),
    ):
        vals = [block(t)["mAP50"] for t in members if block(t) and block(t)["mAP50"] is not None]
        seed_groups[arch_init] = _spread(vals)

    # representative blocks for survival (deploy FP32 vs INT8 uses the selected run if known)
    deploy_run = (op or {}).get("run") or "yolov8n_pre_s0"
    blocks = {t: block(t) for t in list(cfg["runs"]) }
    blocks["fp32_deploy"] = block(deploy_run, "pytorch_fp32_x86")
    blocks["int8_deploy"] = block(deploy_run, "hailo_int8_pi5")

    headline_rows = []
    def add_row(arm, b, spread=None):
        headline_rows.append({
            "arm": arm,
            "n_images": None if b is None else b.get("n_images"),
            "n_gt": None if b is None else b.get("n_gt"),
            "mAP50": None if b is None else b.get("mAP50"),
            "mAP50_ci95": None if b is None else b.get("mAP50_ci95"),
            "ask_rate_item": None if b is None else b.get("ask_rate_item"),
            "ask_rate_image": None if b is None else b.get("ask_rate_image"),
            "spread": spread,
        })
    add_row("trivial baseline", block("baseline_trivial"))
    add_row("COCO zero-shot YOLOv8n", block("baseline_coco"))
    add_row("YOLOv8n pretrained (seed 0)", block("yolov8n_pre_s0"), seed_groups.get("yolov8n_pre"))
    add_row("YOLOv8n random-init (seed 0)", block("yolov8n_scratch_s0"), seed_groups.get("yolov8n_scratch"))
    add_row("YOLOv8s pretrained (seed 0)", block("yolov8s_pre_s0"))
    add_row("YOLOv8m pretrained (seed 0) [selected run]", block("yolov8m_pre_s0"))
    add_row(f"{deploy_run} FP32 x86 PyTorch", blocks["fp32_deploy"])
    add_row(f"{deploy_run} INT8 Pi 5 + Hailo-8L", blocks["int8_deploy"])

    per_class_by_arm = {}
    for tag in ("yolov8m_pre_s0", "yolov8n_pre_s0", "yolov8n_scratch_s0", "yolov8s_pre_s0",
                "baseline_coco", "baseline_trivial"):
        b = block(tag)
        if b and b.get("per_class"):
            per_class_by_arm[tag] = b["per_class"]

    train = training_time_from_curves(Path(curves_dir) if curves_dir else None)
    if scored["hardware"] and train.get("total_hours") is not None:
        train["hardware"] = ", ".join(scored["hardware"])

    def lat_text(entry, pending_for):
        if not entry or entry.get("status") != "measured" or not entry.get("latency"):
            return f"pending ({pending_for})"
        lat = entry["latency"]
        e2e = ((entry.get("e2e") or {}).get("total") or {}).get("mean_ms")
        bits = [f"mean {lat['mean_ms']:.2f} ms", f"p95 {lat.get('p95_ms', float('nan')):.2f} ms",
                f"{lat.get('fps', float('nan')):.1f} FPS"]
        if e2e is not None:
            bits.append(f"end-to-end {e2e:.2f} ms")
        return ", ".join(bits) + f" (device {entry.get('device')})"

    onnx_entry = scored["runs"].get(deploy_run, {}).get("onnx_fp32_pi5cpu")
    hef_entry = scored["runs"].get(deploy_run, {}).get("hailo_int8_pi5")
    deployment = {
        "selected_run": deploy_run,
        "threshold": (op or {}).get("conf"),
        "pi5_cpu_fp32": lat_text(onnx_entry, "run on the Pi 5: python -m eval.predict_onnx --run " + deploy_run),
        "pi5_hailo_int8": lat_text(hef_entry, "compile with Hailo DFC 3.33.1 on train-split calibration images, then on the Pi 5 + Hailo-8L: python -m eval.predict_hailo --run " + deploy_run),
        "package": ("compiled INT8 `.hef` for the selected run, the 4-class class-to-bin rules in "
                    "configs/classes.yaml, and the fixed 5-to-1 confidence written in results/operating_point.json"),
        "monitor": ("spike in ask / fall-through rate, class-distribution drift versus the val prior, "
                    "a rise in low-confidence frames, and camera or lighting faults (including a stuck "
                    "or dark frame). A monitor must not silently open a lid when the model is unsure."),
    }

    summary = {
        "split": "val",
        "bootstrap_rounds": bootstrap,
        "bootstrap_seed": seed,
        "operating_point": op,
        "headline_rows": headline_rows,
        "per_class_by_arm": per_class_by_arm,
        "survival": survival_comparisons(blocks, seed_groups),
        "seed_groups": seed_groups,
        "training_hours": train,
        "deployment": deployment,
        "hardware_from_runs": scored["hardware"],
        "refused_rule": REFUSED_RULE,
    }
    # Keep a compact, JSON-safe copy of measured metrics (drop huge arrays; metrics are already scalars).
    measured = {}
    for run, rts in scored["runs"].items():
        for rt, entry in rts.items():
            measured.setdefault(run, {})[rt] = (
                {"status": "pending"} if entry.get("status") != "measured"
                else {"status": "measured", **{k: entry[k] for k in (
                    "model_size_MB", "latency", "e2e", "device", "precision", "notes") if k in entry},
                      "metrics": entry["metrics"]}
            )
    summary["runs"] = measured

    (res / "lecture14_summary.json").write_text(json.dumps(summary, indent=1, default=lambda o: None))
    (res / "lecture14_summary.md").write_text(_md(summary, names))
    print(f"[ok] {res / 'lecture14_summary.md'}")
    print(f"[ok] {res / 'lecture14_summary.json'}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--labels-dir", default=None)
    ap.add_argument("--curves-dir", default=None)
    ap.add_argument("--annotations", default=None,
                    help="official TACO annotations.json; write val-only labels into --labels-dir and exit if --prepare-labels")
    ap.add_argument("--prepare-labels", action="store_true",
                    help="write val-only YOLO labels from --annotations into --labels-dir, then continue")
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP_DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="val", help="must stay 'val' (protected splits are refused)")
    a = ap.parse_args()
    if a.split != "val":
        raise SystemExit(f"[refused] lecture14_summary only runs on val (got --split {a.split}). "
                         "Do not pass test or station.")
    cfg = load_cfg()
    guard_split(cfg, a.split, final=False, who="lecture14_summary")
    if a.runs_dir:
        cfg["paths"] = dict(cfg["paths"], runs_dir=str(Path(a.runs_dir)))
    if a.prepare_labels:
        if not a.annotations or not a.labels_dir:
            raise SystemExit("[abort] --prepare-labels needs both --annotations and --labels-dir")
        materialize_val_labels(Path(a.annotations), cfg, Path(a.labels_dir))
    curves = a.curves_dir
    if curves is None:
        for cand in (repo_path("results/curves"), repo_path("colab_results/results/curves")):
            if cand.is_dir() and any(cand.glob("*_results.csv")):
                curves = cand
                break
    write_summary(cfg, labels_dir=a.labels_dir, curves_dir=curves, bootstrap=a.bootstrap, seed=a.seed)


if __name__ == "__main__":
    main()
