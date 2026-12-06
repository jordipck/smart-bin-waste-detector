"""Rebuild report Figures 1 to 3 from results/lecture14_summary.json (bootstrap evaluator, 1,000 resamples)
and results/benchmark.csv. Run from this folder: python3 make_report_figures.py"""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "..", "results"))
OUT = os.path.join(HERE, "figures")
NAVY, GREEN, GREY = "#0B2F6E", "#3A9442", "0.6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True, "savefig.dpi": 200, "legend.frameon": False})

d = json.load(open(os.path.join(RES, "lecture14_summary.json")))
runs = d["runs"]
m = lambda run, rt: runs[run][rt]["metrics"]

# Figure 1: baselines and pretrained vs random init (bars = 3-seed mean, error bar = sample std, dots = seeds)
def seeds(prefix):
    return np.array([m(f"{prefix}_s{s}", "pytorch_fp32_x86")["mAP50"] for s in range(3)])
groups = [("Trivial baseline\n(majority class)", np.array([m("baseline_trivial", "pytorch_fp32_x86")["mAP50"]]), GREY),
          ("COCO YOLOv8n\n(no fine-tuning)", np.array([m("baseline_coco", "pytorch_fp32_x86")["mAP50"]]), GREY),
          ("YOLOv8n\nrandom init", seeds("yolov8n_scratch"), GREEN),
          ("YOLOv8n\nfine-tuned from COCO", seeds("yolov8n_pre"), NAVY)]
# After tools.ingest_extra_runs: add the random-init arm at its best start learning rate, if that is not 0.01
_ex = os.path.join(RES, "extra_runs_summary.json")
if os.path.exists(_ex):
    _S = json.load(open(_ex))
    _sc = {v["lr0"]: v for v in _S.values() if v["arch"] == "yolov8n" and v["init"] == "random" and "0" in v["seeds"]}
    if _sc:
        _best = max(_sc, key=lambda lr: _sc[lr]["seeds"]["0"]["mAP50"])
        if _best != 0.01 and _sc[_best]["n_seeds"] == 3:
            groups.insert(3, (f"YOLOv8n\nrandom init, lr0 {_best}", np.array([x["mAP50"] for x in _sc[_best]["seeds"].values()]), GREEN))
fig, ax = plt.subplots(figsize=(9, 5.2))
for i, (lab, v, c) in enumerate(groups):
    sd = v.std(ddof=1) if len(v) > 1 else 0
    ax.bar(i, v.mean(), 0.6, color=c, yerr=sd if len(v) > 1 else None, capsize=6, ecolor="0.2")
    if len(v) > 1:
        ax.scatter(i + np.linspace(-0.12, 0.12, len(v)), v, color="white", edgecolor="0.15", s=45, zorder=3)
    ax.text(i, v.mean() + sd + 0.006, f"{v.mean():.4f}", ha="center", fontsize=11)
ax.set_xticks(range(len(groups)), [g[0] for g in groups])
ax.set_ylabel("mAP@0.5 on validation (227 images)")
ax.set_ylim(0, 0.27)
ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_baselines_transfer.png")); plt.close(fig)

# Figure 3: mAP@0.5 with 95% CI per size and runtime (same numbers as Tables 3 and 5)
RT = [("pytorch_fp32_x86", "FP32 PyTorch, Colab T4", NAVY, 1.0, ""), ("onnx_fp32_pi5cpu", "FP32 ONNX, Pi 5 CPU", NAVY, 0.55, "//"),
      ("hailo_int8_pi5", "INT8 Hailo-8L, Pi 5", GREEN, 1.0, "")]
fig, ax = plt.subplots(figsize=(9, 5.2))
x, w = np.arange(3), 0.26
for j, (rt, lab, c, a, h) in enumerate(RT):
    v = np.array([m(f"yolov8{s}_pre_s0", rt)["mAP50"] for s in "nsm"])
    ci = np.array([m(f"yolov8{s}_pre_s0", rt)["mAP50_ci95"] for s in "nsm"])
    yerr = np.vstack([v - ci[:, 0], ci[:, 1] - v])
    xs = x + (j - 1) * w
    ax.bar(xs, v, w * 0.92, color=c, alpha=a, hatch=h, edgecolor="white", label=lab, yerr=yerr, capsize=4, ecolor="0.2")
    for xi, vi, hi in zip(xs, v, ci[:, 1]):
        ax.text(xi, hi + 0.005, f"{vi:.3f}", ha="center", fontsize=9)
ax.set_xticks(x, ["YOLOv8n", "YOLOv8s", "YOLOv8m"])
ax.set_ylabel("mAP@0.5 on validation (error bars: 95% CI)")
ax.set_ylim(0, 0.36)
ax.grid(axis="x", visible=False)
ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_fp32_vs_int8.png")); plt.close(fig)

# Figure 2: mean latency per size and device, from results/benchmark.csv (batch 1, 640 x 640)
b = pd.read_csv(os.path.join(RES, "benchmark.csv"))
DEV = [(("FP32", "PyTorch"), "FP32 PyTorch, Colab T4 GPU (reference)", GREY, 1.0, ""),
       (("FP32", "ONNX Runtime"), "FP32 ONNX, Pi 5 CPU", NAVY, 0.55, "//"),
       (("INT8", "HailoRT"), "INT8 Hailo-8L, Pi 5", GREEN, 1.0, "")]
fig, ax = plt.subplots(figsize=(9, 5.2))
for j, ((prec, rt), lab, c, a, h) in enumerate(DEV):
    v = [float(b[(b.run == f"yolov8{z}_pre_s0") & (b.precision == prec) & (b.runtime == rt)].latency_mean_ms.iloc[0]) for z in "nsm"]
    xs = x + (j - 1) * w
    ax.bar(xs, v, w * 0.92, color=c, alpha=a, hatch=h, edgecolor="white", label=lab)
    for xi, vi in zip(xs, v):
        ax.text(xi, vi * 1.08, f"{vi:.2f}", ha="center", fontsize=9)
ax.axhline(100, color="0.3", ls="--", lw=1)
ax.text(2.45, 112, "100 ms target", ha="right", fontsize=9, color="0.3")
ax.set_yscale("log"); ax.set_ylim(3, 3000)
ax.set_xticks(x, ["YOLOv8n", "YOLOv8s", "YOLOv8m"])
ax.set_ylabel("Mean inference latency (ms, log scale)")
ax.grid(axis="x", visible=False)
ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_latency.png")); plt.close(fig)

# per-class AP table values for the report (printed, then typed into the .md)
def pc(run, rt="pytorch_fp32_x86"):
    return m(run, rt)["per_class"]
print(json.dumps(pc("yolov8m_pre_s0"), indent=0)[:600])
