"""Slide-ready charts from results/benchmark.csv (val numbers). Pending rows are absent, never estimated.

    python -m eval.make_charts

a) baselines and comparison 1 (pretrained vs random init, mean over seeds with each seed as a dot)
b) val mAP@0.5 per model size: FP32 (PyTorch x86, ONNX Pi 5 CPU) vs INT8 (Hailo-8L)
c) inference latency per model size and device
d) val mAP@0.5 vs end-to-end latency, with the real-time target
Navy = FP32 / pretrained, green = INT8 / random init.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import load_cfg, repo_path

NUM = ["val_mAP50", "val_mAP50_95", "val_precision", "val_recall", "latency_mean_ms", "latency_p95_ms", "e2e_latency_ms", "fps", "model_size_MB"]
SIZES = ["n", "s", "m"]
RT = [("PyTorch", "FP32 PyTorch, x86", "o", ""), ("ONNX Runtime", "FP32 ONNX, Pi 5 CPU", "s", "//"), ("HailoRT", "INT8 Hailo-8L, Pi 5", "^", "")]


def load(cfg):
    df = pd.read_csv(repo_path(cfg["paths"]["results_dir"]) / "benchmark.csv")
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def style():
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "axes.axisbelow": True, "savefig.dpi": 200,
                         "axes.titleweight": "bold", "axes.titlesize": 14, "legend.frameon": False})


def finish(fig, ax, out, empty, foot=""):
    if empty:
        ax.text(0.5, 0.5, "No measured rows yet (pending)", ha="center", va="center", transform=ax.transAxes, color="0.4")
    if foot:
        fig.text(0.995, 0.005, foot, ha="right", va="bottom", fontsize=9, color="0.4")
    fig.tight_layout(rect=(0, 0.035 if foot else 0, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    print(f"[ok] {out}")


def size_row(df, cfg, size, runtime):
    """The comparison-3 row for a size: the deploy run of that architecture (seed 0)."""
    runs = [r for r, v in cfg["runs"].items() if v.get("deploy") and v.get("arch") == f"yolov8{size}"]
    r = df[(df.run.isin(runs)) & (df.runtime == runtime)]
    return r.iloc[0] if len(r) else None


def main():
    cfg = load_cfg()
    df, out = load(cfg), repo_path(cfg["paths"]["results_dir"])
    navy, green, grey = cfg["plot"]["navy"], cfg["plot"]["green"], "0.6"
    target = cfg["deploy"]["realtime_target_ms"]
    style()
    pt = df[df.runtime.isin(["PyTorch", "none (constant prediction)"])]

    # (a) baselines + comparison 1
    fig, ax = plt.subplots(figsize=(11, 6.2))
    groups = [("Trivial baseline\n(mean box, majority class)", pt[pt.run == "baseline_trivial"], grey),
              ("COCO YOLOv8n\n(no fine-tuning)", pt[pt.run == "baseline_coco"], grey),
              ("YOLOv8n\nrandom init", pt[(pt.model == "yolov8n") & (pt.init == "random")], green),
              ("YOLOv8n fine-tuned\nfrom COCO", pt[(pt.model == "yolov8n") & (pt.init == "coco")], navy)]
    any_a, foot = False, []
    for i, (label, g, colr) in enumerate(groups):
        v = g.val_mAP50.dropna().to_numpy()
        if not len(v):
            continue
        any_a = True
        ax.bar(i, v.mean(), 0.6, color=colr, yerr=v.std(ddof=1) if len(v) > 1 else None, capsize=6, ecolor="0.2")
        if len(v) > 1 or i >= 2:
            ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else [i], v, color="white",
                       edgecolor="0.15", s=45, zorder=3)
            foot.append(f"{label.splitlines()[0]} {label.splitlines()[1]}: n={len(v)} seed(s)")
        ax.text(i, v.mean() + (v.std(ddof=1) if len(v) > 1 else 0) + 0.01, f"{v.mean():.3f}", ha="center", fontsize=11)
    ax.set_xticks(range(4), [g[0] for g in groups])
    ax.set(ylabel="mAP@0.5 on val", title="Baselines and pretrained vs random initialisation (val)")
    ax.grid(axis="x", visible=False)
    finish(fig, ax, out / "chart_a_baselines_pretrained_vs_random.png", not any_a,
           "; ".join(foot) + ("; bar = mean, error bar = sample std, dots = seeds" if foot else ""))

    # (b) FP32 vs INT8 per size
    fig, ax = plt.subplots(figsize=(11, 6.2))
    x, w, any_b = np.arange(3), 0.26, False
    for j, (rt, label, _, hatch) in enumerate(RT):
        v = [getattr(size_row(df, cfg, s, rt), "val_mAP50", np.nan) if size_row(df, cfg, s, rt) is not None else np.nan for s in SIZES]
        any_b |= not np.all(np.isnan(v))
        b = ax.bar(x + (j - 1) * w, v, w * 0.92, color=green if rt == "HailoRT" else navy, alpha=0.6 if rt == "ONNX Runtime" else 1.0,
                   hatch=hatch, edgecolor="white", label=label)
        ax.bar_label(b, labels=["" if np.isnan(t) else f"{t:.3f}" for t in v], fontsize=9, padding=2)
    ax.set_xticks(x, [f"YOLOv8{s}" for s in SIZES])
    ax.set(ylabel="mAP@0.5 on val", title="Model size and precision: FP32 vs Hailo-8L INT8 (val, seed 0)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=10)
    finish(fig, ax, out / "chart_b_fp32_vs_int8_by_size.png", not any_b)

    # (c) latency per size per device
    fig, ax = plt.subplots(figsize=(11, 6.2))
    any_c = False
    for j, (rt, label, _, hatch) in enumerate(RT):
        v = [getattr(size_row(df, cfg, s, rt), "latency_mean_ms", np.nan) if size_row(df, cfg, s, rt) is not None else np.nan for s in SIZES]
        any_c |= not np.all(np.isnan(v))
        b = ax.bar(x + (j - 1) * w, v, w * 0.92, color=green if rt == "HailoRT" else navy, alpha=0.6 if rt == "ONNX Runtime" else 1.0,
                   hatch=hatch, edgecolor="white", label=label)
        ax.bar_label(b, labels=["" if np.isnan(t) else f"{t:.0f}" if t >= 100 else f"{t:.1f}" for t in v], fontsize=9, padding=2)
    ax.set_yscale("log")
    ax.set_xticks(x, [f"YOLOv8{s}" for s in SIZES])
    ax.set(ylabel="Inference latency, mean (ms, log scale)", title="Inference latency per model size and device (batch 1, 640x640)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=10)
    finish(fig, ax, out / "chart_c_latency_by_device.png", not any_c)

    # (d) accuracy vs end-to-end latency
    fig, ax = plt.subplots(figsize=(11, 6.2))
    any_d = False
    for rt, label, mk, _ in RT:
        for s in SIZES:
            r = size_row(df, cfg, s, rt)
            if r is None or pd.isna(r.val_mAP50) or pd.isna(r.e2e_latency_ms):
                continue
            any_d = True
            c = green if rt == "HailoRT" else navy
            ax.scatter(r.e2e_latency_ms, r.val_mAP50, s=140, marker=mk, color=c, edgecolor="white", linewidth=1.2, zorder=3)
            ax.annotate(f"YOLOv8{s} {r.precision}", (r.e2e_latency_ms, r.val_mAP50), xytext=(7, 7 if rt != "HailoRT" else -13),
                        textcoords="offset points", fontsize=9, color=c)
    ax.axvline(target, color="0.35", ls="--", lw=1.2, zorder=1)
    ax.text(target, 0.02, f"real-time target {target:g} ms ", transform=ax.get_xaxis_transform(), rotation=90, ha="right", va="bottom",
            fontsize=10, color="0.35")
    ax.set_xscale("log")
    ax.set(xlabel="End-to-end latency per frame (ms, log scale)", ylabel="mAP@0.5 on val", title="Accuracy vs end-to-end latency (val)")
    ax.legend(handles=[plt.Line2D([], [], marker=mk, ls="", color=green if rt == "HailoRT" else navy, label=lb, ms=9) for rt, lb, mk, _ in RT],
              ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=10)
    finish(fig, ax, out / "chart_d_map_vs_latency.png", not any_d)


if __name__ == "__main__":
    main()
