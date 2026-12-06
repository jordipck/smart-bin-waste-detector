"""Build results/benchmark.csv, results/progress_table.csv (+ .md) from results/runs/*.json.

    python -m eval.collect_results

Every row is scored here by eval.metrics.evaluate, so the evaluator, IoU thresholds and confidence
settings cannot differ between rows. Missing results stay empty and are marked pending with what is
needed. Nothing is estimated. This script never runs a model, so it cannot touch a test split on its
own: TACO-test and station columns are filled only from run files created with --final.
"""
import csv
import json

import numpy as np

from .common import RUNTIMES, deploy_runs, load_cfg, operating_point, repo_path, run_file, split_images
from .metrics import evaluate

COLUMNS = ["experiment", "run", "model", "init", "seed", "epochs", "precision", "runtime", "device",
           "val_mAP50", "val_mAP50_95", "val_mAP50_3cls", "val_precision", "val_recall", "conf_threshold",
           "val_ask_rate_item", "val_ask_rate_image", "val_cost_5to1",
           "taco_test_mAP50", "taco_test_mAP50_95", "station_test_mAP50", "station_test_mAP50_95",
           "latency_mean_ms", "latency_p95_ms", "e2e_latency_ms", "fps", "model_size_MB", "status", "notes"]
PROGRESS = ["experiment", "run", "init", "seed", "epochs", "val_mAP50", "val_mAP50_95", "val_mAP50_3cls", "val_precision", "val_recall",
            "val_ask_rate_item", "val_ask_rate_image", "conf_threshold", "status"]      # + val_AP50_<class> and val_recall_<class> after val_mAP50_95
NEEDS = {
    "trivial": "python -m eval.baselines (needs the dataset built)",
    "coco_zeroshot": "python -m eval.predict_pytorch --run baseline_coco",
    "pytorch_fp32_x86": "python -m train.train_runs --run {run}; python -m eval.predict_pytorch --run {run}",
    "onnx_fp32_pi5cpu": "python -m export.export_onnx --run {run}; on the Pi 5: python -m eval.predict_onnx --run {run}",
    "hailo_int8_pi5": "Hailo DFC 3.33.1 + Model Zoo 2.18: python -m hailo.compile_hef --run {run}; on the Pi 5 + Hailo-8L: "
                      "python -m eval.predict_hailo --run {run}",
}


def score(cfg, run, rt, split, images_cache, conf_fixed):
    f = run_file(cfg, run, rt, split)
    if not f.exists():
        return None, None
    if split not in images_cache:
        try:
            images_cache[split] = split_images(cfg, split)
        except FileNotFoundError:
            images_cache[split] = []
    if not images_cache[split]:
        return None, None
    r = json.loads(f.read_text())
    if r.get("settings", {}).get("eval") != cfg["eval"]:
        return None, "run file made with different eval settings than configs/benchmark.yaml; re-run it"
    return (r, evaluate(r["predictions"], r["sizes"], images_cache[split], cfg["nc"],
                        cfg["eval"]["bootstrap_rounds"] if split == "val" else 0, conf_fixed=conf_fixed)), None


def main():
    cfg = load_cfg()
    res = repo_path(cfg["paths"]["results_dir"])
    res.mkdir(parents=True, exist_ok=True)
    op, cache, rows, detail = operating_point(cfg), {}, [], {}
    conf_fixed = op["conf"] if op else None
    plan = []
    for run, spec in cfg["runs"].items():
        plan.append((run, "pytorch_fp32_x86"))
    for run in deploy_runs(cfg):
        plan += [(run, "onnx_fp32_pi5cpu"), (run, "hailo_int8_pi5")]

    for run, rt in plan:
        spec = cfg["runs"][run]
        kind = spec["kind"]
        precision, runtime, device = RUNTIMES[rt]
        if kind == "trivial":
            precision, runtime, device = "n/a", "none (constant prediction)", "n/a"
        row = dict.fromkeys(COLUMNS, "")
        exp = spec.get("experiment", "")
        if rt != "pytorch_fp32_x86":
            exp = "cmp2 FP32 vs INT8; cmp3 size " + spec["arch"][-1] + (" (best fine-tuned run)" if op and op["run"] == run else "")
        row.update(experiment=exp, run=run, model=spec.get("arch", "n/a"),
                   init={"trivial": "n/a", "coco_zeroshot": "coco (no fine-tuning)"}.get(kind, spec.get("init", "")),
                   seed=spec.get("seed", ""), epochs=cfg["train"]["epochs"] if kind == "train" else 0,
                   precision=precision, runtime=runtime, device=device)
        notes = []
        got, err = score(cfg, run, rt, "val", cache, conf_fixed)
        if got is None:
            need = NEEDS[kind] if kind != "train" and rt == "pytorch_fp32_x86" else NEEDS[rt].format(run=run)
            row.update(status="pending", notes=err or f"needs: {need}")
            rows.append(row)
            continue
        r, m = got
        pr = m["at_conf"] or {"precision": m["precision"], "recall": m["recall"], "conf": m["best_conf"]}
        if not m["at_conf"]:
            notes.append("precision/recall at this row's own best-F1 confidence (operating point not selected yet)")
        row.update(val_mAP50=f"{m['mAP50']:.4f}", val_mAP50_95=f"{m['mAP50_95']:.4f}", val_precision=f"{pr['precision']:.4f}",
                   val_recall=f"{pr['recall']:.4f}", conf_threshold=f"{pr['conf']:.3f}", status="measured")
        st = m.get("station") or {}
        if st:
            row.update(val_ask_rate_item=f"{st['ask_rate_item']:.4f}",
                       val_ask_rate_image=f"{st['ask_rate_image']:.4f}",
                       val_cost_5to1=f"{st['cost']:.1f}")
        row["_per_class"] = {c: f"{v['AP50']:.4f}" for c, v in m["per_class"].items()}
        row["_per_class_recall"] = {c: ("" if v.get("recall") is None else f"{v['recall']:.4f}")
                                    for c, v in m["per_class"].items()}
        # review fix F2: mAP@0.5 over Recycle / WtE / General only (Refused has 4-7 val images, ~89% broken glass);
        # reported NEXT TO the 4-class mAP, decided before any result is seen.
        three = [v["AP50"] for c, v in m["per_class"].items() if cfg["names"][int(c)] != "Refused"]
        row["val_mAP50_3cls"] = f"{np.mean(three):.4f}" if three else ""
        if r.get("model_size_MB"):
            row["model_size_MB"] = f"{r['model_size_MB']:.2f}"
        if r.get("latency"):
            lat, e2e = r["latency"], r["e2e"]["total"]["mean_ms"]
            cam = run_file(cfg, run, "camera_e2e", "live")
            if rt == "hailo_int8_pi5":
                if cam.exists():
                    c = json.loads(cam.read_text())
                    e2e = c["e2e"]["total"]["mean_ms"]
                    notes.append(f"e2e from {c['duration_s']:.0f}s live camera run incl. capture"
                                 + ("; THROTTLING OBSERVED" if c["system"]["throttling_occurred"] else ""))
                else:
                    notes.append("e2e excludes camera capture (run eval.pi_e2e_camera)")
            if conf_fixed is not None and abs(r["settings"].get("deploy_conf", -1) - conf_fixed) > 1e-9:
                notes.append(f"e2e timed at conf {r['settings'].get('deploy_conf')}, operating point is {conf_fixed}")
            row.update(latency_mean_ms=f"{lat['mean_ms']:.2f}", latency_p95_ms=f"{lat['p95_ms']:.2f}",
                       e2e_latency_ms=f"{e2e:.2f}", fps=f"{lat['fps']:.1f}")
        if r.get("notes"):
            notes.insert(0, r["notes"])
        d = detail.setdefault(run, {}).setdefault(rt, {})
        d["val"] = {"metrics": m, "latency": r.get("latency"), "e2e": r.get("e2e"), "versions": r.get("versions"), "host": r.get("host")}
        for split, col in (("test", "taco_test"), ("station", "station_test")):
            g, e = score(cfg, run, rt, split, cache, conf_fixed)
            if g is None:
                why = "no images in station_test/" if split == "station" and not cache.get("station") else "final reading (--final), not done"
                notes.append(f"{col}: pending ({e or why})")
            else:
                row[f"{col}_mAP50"], row[f"{col}_mAP50_95"] = f"{g[1]['mAP50']:.4f}", f"{g[1]['mAP50_95']:.4f}"
                d[split] = {"metrics": g[1]}
        row["notes"] = "; ".join(notes)
        rows.append(row)

    with open(res / "benchmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n", extrasaction="ignore")
        w.writeheader(), w.writerows(rows)

    # progress table: FP32 PyTorch val rows + mean / spread over seeds
    ap_cols = [f"val_AP50_{n}" for n in cfg["names"]]
    rec_cols = [f"val_recall_{n}" for n in cfg["names"]]
    progress = PROGRESS[:8] + ap_cols + rec_cols + PROGRESS[8:]
    for r in rows:
        r.update({ap_cols[int(c)]: v for c, v in r.get("_per_class", {}).items()})
        r.update({rec_cols[int(c)]: v for c, v in r.get("_per_class_recall", {}).items()})
    prog = [{k: r.get(k, "") for k in progress} for r in rows if r["runtime"] in ("PyTorch", "none (constant prediction)")]
    groups = {}
    for run, spec in cfg["runs"].items():
        if spec["kind"] == "train":
            groups.setdefault((spec["arch"], spec["init"]), []).append(run)
    for (arch, init), members in groups.items():
        done = [r for r in rows if r["run"] in members and r["runtime"] == "PyTorch" and r["status"] == "measured"]
        agg = dict.fromkeys(progress, "")
        agg.update(experiment="mean over seeds", run=f"{arch}_{'pre' if init == 'coco' else 'scratch'} (n={len(done)} of {len(members)} seeds)",
                   init=init, seed=",".join(str(r["seed"]) for r in done), epochs=cfg["train"]["epochs"],
                   status="measured" if done else "pending")
        sd = dict(agg, experiment="sample std over seeds")
        for k in ("val_mAP50", "val_mAP50_95", "val_mAP50_3cls", *ap_cols, *rec_cols, "val_precision", "val_recall",
                   "val_ask_rate_item", "val_ask_rate_image"):
            v = [float(r[k]) for r in done if r.get(k, "") != ""]
            agg[k] = f"{np.mean(v):.4f}" if v else ""
            sd[k] = f"{np.std(v, ddof=1):.4f}" if len(v) > 1 else ""
        sd["status"] = "measured" if len(done) > 1 else ("single seed: no spread" if done else "pending")
        prog += [agg, sd]
    with open(res / "progress_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=progress, lineterminator="\n")
        w.writeheader(), w.writerows(prog)
    md = ["| " + " | ".join(progress) + " |", "|" + "---|" * len(progress)]
    md += ["| " + " | ".join(str(r[k]) if r[k] != "" else ("pending" if k.startswith("val_") and r["status"] == "pending" else "") for k in progress) + " |" for r in prog]
    (res / "progress_table.md").write_text("\n".join(md) + "\n")
    (res / "benchmark_detail.json").write_text(json.dumps(
        {"class_names": cfg["names"], "settings": {"eval": cfg["eval"], "latency": cfg["latency"]}, "operating_point": op, "runs": detail}, indent=1))
    done = sum(r["status"] == "measured" for r in rows)
    print(f"[ok] {res / 'benchmark.csv'}: {done}/{len(rows)} rows measured on val, {len(rows) - done} pending")
    print(f"[ok] {res / 'progress_table.csv'} and progress_table.md")


if __name__ == "__main__":
    main()
