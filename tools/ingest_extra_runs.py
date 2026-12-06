"""Bring the extra Colab runs (notebooks/extra_runs_colab.ipynb) into the repository and the final report.

    python -m tools.ingest_extra_runs --src ~/Downloads/extra_outputs.zip        # or the unzipped extra_outputs/ folder
    python -m tools.ingest_extra_runs --src ... --no-report                      # tables and summary only

What it does, validation split only (the test split is never read):
 1. copies each run's val prediction JSON to results/runs/, results.csv to results/curves/, the train meta to
    results/extra_runs/, and best.pt to runs/train/<run>/weights/ (gitignored)
 2. scores every seed of every arm with the repository evaluator (mAP@0.5, 1,000 bootstrap resamples, seed 0,
    station numbers at the frozen conf 0.912) and writes results/extra_runs_summary.json / .md
 3. patches the report Markdown (Tables 3, 4, A1, A3, new Table A4 learning-rate sweep), redraws the figures and
    rebuilds the PDF. Patching always starts from a pristine copy (<report>.pre_ingest.md), so it can be re-run.
The deployed model stays yolov8m_pre_s0 with conf 0.912: they were chosen before these runs existed, and
eval.select_operating_point ignores runs marked post_selection.
Prose that quotes these numbers (transfer gap, size gaps, limitations) is listed at the end for a manual edit.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from eval.common import load_cfg, repo_path, run_spec, split_images
from eval.metrics import evaluate, load_labels_dir

RT = "pytorch_fp32_x86"
CONF = 0.912
CLASSES = ["Recycle", "Waste-to-Energy", "General", "Refused"]
ARMS = [  # (label, arch, init, lr0) -> run tags are <arch>_<pre|scratch>[_lrXXX]_s<seed>
    ("YOLOv8n random init", "yolov8n", "random", 0.01), ("YOLOv8n pretrained", "yolov8n", "coco", 0.01),
    ("YOLOv8s pretrained", "yolov8s", "coco", 0.01), ("YOLOv8m pretrained", "yolov8m", "coco", 0.01),
    ("YOLOv8n random init", "yolov8n", "random", 0.003), ("YOLOv8n random init", "yolov8n", "random", 0.03),
    ("YOLOv8n pretrained", "yolov8n", "coco", 0.003), ("YOLOv8n pretrained", "yolov8n", "coco", 0.03),
]
LR_TAG = {0.01: "", 0.003: "_lr003", 0.03: "_lr03"}


def tag(arch, init, lr, seed):
    return f"{arch}_{'pre' if init == 'coco' else 'scratch'}{LR_TAG[lr]}_s{seed}"


def unpack(src: Path) -> Path:
    if src.is_dir():
        return src
    tmp = Path(tempfile.mkdtemp(prefix="extra_runs_"))
    zipfile.ZipFile(src).extractall(tmp)
    hits = [p.parent for p in tmp.rglob("benchmark_train_meta.json")]
    return hits[0].parent if hits else tmp


def copy_outputs(cfg, src: Path) -> list[str]:
    res = repo_path(cfg["paths"]["results_dir"])
    done = []
    for d in sorted(p for p in src.iterdir() if p.is_dir() and not p.name.startswith("_")):
        t = d.name
        run_spec(cfg, t)                                     # refuses unknown run names
        pred = d / f"{t}__{RT}__val.json"
        if not pred.exists():
            print(f"[skip] {t}: no val prediction file")
            continue
        if list(d.glob("*__test*")):
            sys.exit(f"[refused] {d} contains a test-split file; this script is for validation results only")
        (res / "runs").mkdir(parents=True, exist_ok=True)
        shutil.copy2(pred, res / "runs" / pred.name)
        (res / "curves").mkdir(exist_ok=True)
        if (d / "results.csv").exists():
            shutil.copy2(d / "results.csv", res / "curves" / f"{t}_results.csv")
        (res / "extra_runs").mkdir(exist_ok=True)
        if (d / "benchmark_train_meta.json").exists():
            shutil.copy2(d / "benchmark_train_meta.json", res / "extra_runs" / f"{t}_meta.json")
        if (d / "best.pt").exists():
            w = repo_path(cfg["train"]["project"]) / t / "weights"
            w.mkdir(parents=True, exist_ok=True)
            shutil.copy2(d / "best.pt", w / "best.pt")
        done.append(t)
    print(f"[ok] copied {len(done)} runs: {', '.join(done)}")
    return done


def score_all(cfg, bootstrap):
    images = split_images(cfg, "val")
    res = repo_path(cfg["paths"]["results_dir"])
    old = json.loads((res / "lecture14_summary.json").read_text())["runs"]
    out = {}
    for label, arch, init, lr in ARMS:
        seeds = {}
        for s in range(3):
            t = tag(arch, init, lr, s)
            f = res / "runs" / f"{t}__{RT}__val.json"
            if f.exists():
                r = json.loads(f.read_text())
                # same scoring path as eval.lecture14_summary --labels-dir data/taco4/labels, so every seed of an arm is scored alike
                stems = sorted(r["sizes"])
                gts = load_labels_dir(repo_path(cfg["dataset"]["root"]) / "labels", stems, r["sizes"])
                m = evaluate(r["predictions"], r["sizes"], [Path(f"{x}.jpg") for x in stems], cfg["nc"],
                             bootstrap=bootstrap, seed=0, conf_fixed=CONF, gts=gts)
            elif t in old and RT in old[t] and "metrics" in old[t][RT]:
                m = old[t][RT]["metrics"]                    # same evaluator and settings, computed earlier
            else:
                continue
            meta = res / "extra_runs" / f"{t}_meta.json"
            hours = json.loads(meta.read_text()).get("train_hours_all_sessions") if meta.exists() else None
            seeds[s] = {"run": t, "mAP50": m["mAP50"], "mAP50_ci95": m.get("mAP50_ci95"),
                        "per_class_AP50": [m["per_class"][str(c)]["AP50"] if str(c) in m["per_class"] else m["per_class"][c]["AP50"]
                                           for c in range(cfg["nc"])],
                        "ask_rate_item": m["station"]["ask_rate_item"], "ask_rate_image": m["station"]["ask_rate_image"],
                        "train_hours": hours}
        if not seeds:
            continue
        v = np.array([x["mAP50"] for x in seeds.values()])
        pc = np.array([x["per_class_AP50"] for x in seeds.values()])
        out[f"{arch}|{init}|{lr}"] = {
            "label": label, "arch": arch, "init": init, "lr0": lr, "seeds": seeds, "n_seeds": len(v),
            "mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else None,
            "per_class_mean": pc.mean(0).tolist(), "per_class_std": pc.std(0, ddof=1).tolist() if len(v) > 1 else None}
    return out


def write_summary(cfg, S):
    res = repo_path(cfg["paths"]["results_dir"])
    (res / "extra_runs_summary.json").write_text(json.dumps(S, indent=2))
    lines = ["# Extra seeds and learning-rate sweep (validation only)", "",
             "Deployed model unchanged: yolov8m_pre_s0 at conf 0.912, chosen on validation before these runs.", "",
             "| Arm | lr0 | Seeds | mAP@0.5 per seed | mean ± std |", "|---|---:|---|---|---|"]
    for a in S.values():
        per = ", ".join(f"s{s} {x['mAP50']:.4f}" for s, x in sorted(a["seeds"].items()))
        ms = f"{a['mean']:.4f} ± {a['std']:.4f}" if a["std"] is not None else f"{a['mean']:.4f} (one seed)"
        lines.append(f"| {a['label']} | {a['lr0']} | {a['n_seeds']} | {per} | {ms} |")
    (res / "extra_runs_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def fmt(a, i=None):
    m = a["mean"] if i is None else a["per_class_mean"][i]
    sd = a["std"] if i is None else (a["per_class_std"][i] if a["per_class_std"] else None)
    return f"{m:.4f} ± {sd:.4f}" if sd is not None else f"{m:.4f}"


def best_scratch_lr(S):
    c = {k: v for k, v in S.items() if v["arch"] == "yolov8n" and v["init"] == "random"}
    s0 = {v["lr0"]: v["seeds"][0]["mAP50"] for v in c.values() if 0 in v["seeds"]}
    return max(s0, key=s0.get) if s0 else 0.01, s0


def patch_report(md: Path, S):
    pristine = md.with_suffix(".pre_ingest.md")
    if not pristine.exists():
        shutil.copy2(md, pristine)
    s = pristine.read_text()
    g = lambda a, i, lr=0.01: S.get(f"{a}|{i}|{lr}")
    notes = []

    def sub(pattern, repl, count=1):
        nonlocal s
        new, n = re.subn(pattern, repl, s, count=count, flags=re.M)
        if n == 0:
            notes.append(f"pattern not found, edit by hand: {pattern[:60]}")
        s = new

    # Table 3: seed-spread column for s and m
    for arch, name in (("yolov8s", "YOLOv8s"), ("yolov8m", "YOLOv8m")):
        a = g(arch, "coco")
        if a and a["n_seeds"] > 1:
            cell = fmt(a) + ("" if a["n_seeds"] == 3 else f" ({a['n_seeds']} seeds)")
            sub(rf"^(\| (?:\*\*)?{name} pretrained \(seed 0\)[^\n]*?\| \[[^\]]+\] \| )single seed( \|)", rf"\g<1>{cell}\g<2>")
    best, s0 = best_scratch_lr(S)
    t = g("yolov8n", "random", best)
    if best != 0.01 and t:
        row = (f"| YOLOv8n random init, lr0 {best} (best on val, seed 0) | {t['seeds'][0]['mAP50']:.4f} | "
               f"[{t['seeds'][0]['mAP50_ci95'][0]:.4f}, {t['seeds'][0]['mAP50_ci95'][1]:.4f}] | "
               f"{fmt(t) if t['n_seeds'] > 1 else 'single seed'} | "
               f"{t['seeds'][0]['ask_rate_item']:.1%} / {t['seeds'][0]['ask_rate_image']:.1%} |\n")
        sub(r"^(\| YOLOv8n pretrained \(seed 0\) \|)", row.replace("\\", "\\\\") + r"\g<1>")
    # Table 4: per-class mean ± std
    if all(g(x, "coco") and g(x, "coco")["n_seeds"] > 1 for x in ("yolov8s", "yolov8m")):
        sub(r"YOLOv8n arms show the three-seed mean ± standard deviation\. The other rows are single runs\.",
            "Trained arms show the mean ± standard deviation over seeds 0 to 2. The COCO zero-shot row is a single run.")
    for arch, name in (("yolov8s", "YOLOv8s"), ("yolov8m", "YOLOv8m")):
        a = g(arch, "coco")
        if a and a["n_seeds"] > 1:
            sub(rf"^\| {name} pretrained \| [^\n]+$", f"| {name} pretrained | " + " | ".join(fmt(a, i) for i in range(4)) + " |")
    # Table A1 seeds
    sub(r"^\| Seeds \| [^\n]+$", "| Seeds | 0, 1, 2 for every trained arm. Seed 0 was chosen and frozen before seeds 1 and 2 of YOLOv8s and YOLOv8m were trained |")
    sub(r"identical for all eight trained runs except architecture, initialisation and seed",
        "identical for all trained runs except architecture, initialisation, seed and, in Table A4 only, the start learning rate")
    # Table A3 training time
    extra = [x for a in S.values() for x in a["seeds"].values() if x["train_hours"] is not None]
    if extra:
        rows = "".join(f"| {x['run']} | {x['train_hours'] * 3600:.2f} | {x['train_hours']:.4f} |\n" for x in sorted(extra, key=lambda z: z["run"]))
        sub(r"^(\| yolov8m_pre_s0 \| 2841\.19 \| 0\.7892 \|\n)", r"\g<1>" + rows)
        tot = 11678.46 + sum(x["train_hours"] * 3600 for x in extra)
        sub(r"The total is [0-9.]+ hours \([0-9,.]+ s\)\.", f"The total is {tot / 3600:.3f} hours ({tot:,.2f} s).")
    # Table A4 learning-rate sweep
    lrs = [0.003, 0.01, 0.03]
    t_rows = []
    for init, name in (("random", "YOLOv8n random init"), ("coco", "YOLOv8n pretrained")):
        for lr in lrs:
            a = g("yolov8n", init, lr)
            if not a or 0 not in a["seeds"]:
                continue
            x = a["seeds"][0]
            t_rows.append(f"| {name} | {lr} | {x['mAP50']:.4f} [{x['mAP50_ci95'][0]:.4f}, {x['mAP50_ci95'][1]:.4f}] | "
                          f"{fmt(a) if a['n_seeds'] > 1 else 'seed 0 only'} |")
    if len(t_rows) > 2:
        table = ("\n**Table A4.** Learning-rate sweep for the controlled comparison (validation only, YOLOv8n, 60 epochs, "
                 "everything else as in Table A1). lr0 = 0.01 is the recipe used in the main tables.\n\n"
                 "| Arm | Start lr0 | Seed 0 mAP@0.5 [95% CI] | Mean ± std over seeds 0 to 2 |\n|---|---:|---|---|\n"
                 + "\n".join(t_rows) + "\n")
        idx = s.find("\nThe repository README lists")
        if idx > 0:
            s = s[:idx] + table + s[idx:]
        else:
            notes.append("could not place Table A4")
    md.write_text(s)
    return notes, best, s0


def prose_checklist(S, best, s0):
    g = lambda a, i, lr=0.01: S.get(f"{a}|{i}|{lr}")
    pre, scr, sm, mm = g("yolov8n", "coco"), g("yolov8n", "random", best), g("yolov8s", "coco"), g("yolov8m", "coco")
    print("\nNumbers for the prose (edit by hand, then rebuild):")
    if s0:
        print(f"  scratch lr0 sweep, seed 0 val mAP: {s0}; best {best}")
    if pre and scr:
        gap = pre["mean"] - scr["mean"]
        se = np.sqrt((pre["std"] or 0) ** 2 / pre["n_seeds"] + (scr["std"] or 0) ** 2 / scr["n_seeds"])
        print(f"  transfer gap (pretrained lr0 0.01 minus random init lr0 {best}): {gap:.4f}, 2 x SE = {2 * se:.4f}, "
              f"{'larger' if gap > 2 * se else 'not larger'} than 2 x SE")
    if pre and sm and mm:
        print(f"  size means: n {pre['mean']:.4f}, s {sm['mean']:.4f} ± {sm['std'] or 0:.4f}, m {mm['mean']:.4f} ± {mm['std'] or 0:.4f}")
    print("  sections to update: abstract (only if the transfer gap changes), 1.3 Table 1 row 2 (three seeds for every arm), "
          "3.2 (one seed each), 4.2 paragraphs after Figure 1, 5.3 bullets 'Single seed for s and m' and "
          "'No learning-rate sweep per arm', Section 6 (state the extra runs were trained after the test reading and "
          "did not change the deployed model)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="extra_outputs.zip or folder downloaded from Drive")
    ap.add_argument("--report", default="docs/final_report_v3/2102666_Final_Report_6630261121.md")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    copy_outputs(cfg, unpack(Path(a.src).expanduser()))
    S = score_all(cfg, a.bootstrap)
    write_summary(cfg, S)
    if a.no_report:
        return
    md = repo_path(a.report)
    notes, best, s0 = patch_report(md, S)
    for n in notes:
        print("[note]", n)
    for script in ("make_report_figures.py", "build_report.py"):
        subprocess.run([sys.executable, script], cwd=md.parent, check=True)
    print(f"[ok] rebuilt {md.with_suffix('.pdf')}")
    prose_checklist(S, best, s0)


if __name__ == "__main__":
    main()
