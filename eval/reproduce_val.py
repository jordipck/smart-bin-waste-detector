"""Reproduce the validation mAP@0.5 of a deployed run without a Pi 5 or Hailo-8L.

    python -m eval.reproduce_val --run yolov8m_pre_s0                 # ONNX FP32 on this machine's CPU
    python -m eval.reproduce_val --run all --fetch-weights            # download the release ONNX files first

Uses the same ONNX file, letterbox, decoder, NMS and evaluator as the Pi 5 ONNX FP32 row, on the 227 val images.
Predictions go to results/repro/ (never to results/runs/, so the Pi 5 files are not overwritten). The test split is
never read here. The printed reference is the Pi 5 ONNX FP32 val value in results/lecture14_summary.json; small
differences (CPU/onnxruntime build) are expected, larger ones mean the data or weights differ.
Needs: data built with tools.download_taco + tools.remap_labels --write, numpy, opencv, pyyaml, onnxruntime.
"""
import argparse
import json
import urllib.request
import zipfile
from pathlib import Path

from .common import deploy_runs, load_cfg, repo_path, split_images
from .metrics import evaluate

RELEASE_ZIP = "https://github.com/jordipck/smart-bin-waste-detector/releases/download/v0.1-progress/models.zip"
RT = "onnx_fp32_pi5cpu"


def fetch(cfg, tags):
    onnx_dir = repo_path(cfg["paths"]["onnx_dir"])
    if all((onnx_dir / f"{t}.onnx").exists() for t in tags):
        return
    z = repo_path("models") / "models_release.zip"
    z.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {RELEASE_ZIP} (about 135 MB)")
    urllib.request.urlretrieve(RELEASE_ZIP, z)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if n.startswith("models/onnx/") and n.endswith(".onnx"):
                (onnx_dir / Path(n).name).write_bytes(zf.read(n))
    print(f"[ok] ONNX files in {onnx_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="yolov8m_pre_s0", help="a deployed run, or 'all'")
    ap.add_argument("--fetch-weights", action="store_true", help="download the v0.1-progress release ONNX files if missing")
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    cfg = load_cfg()
    tags = deploy_runs(cfg) if a.run == "all" else [a.run]
    if a.fetch_weights:
        fetch(cfg, tags)
    out_dir = repo_path(cfg["paths"]["results_dir"]) / "repro"
    cfg["paths"] = dict(cfg["paths"], runs_dir=str(out_dir))          # predict_onnx writes here, not results/runs/
    from . import predict_onnx

    images = split_images(cfg, "val")
    ref_file = repo_path(cfg["paths"]["results_dir"]) / "lecture14_summary.json"
    ref = json.loads(ref_file.read_text())["runs"] if ref_file.exists() else {}
    for tag in tags:
        predict_onnx.run(cfg, tag, "val", latency=False)
        f = out_dir / f"{tag}__{RT}__val.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        m = evaluate(r["predictions"], r["sizes"], images, cfg["nc"], bootstrap=a.bootstrap, seed=0)
        lo, hi = m.get("mAP50_ci95", [float("nan")] * 2)
        want = ref.get(tag, {}).get(RT, {}).get("metrics", {}).get("mAP50")
        print(f"[val] {tag} ONNX FP32 mAP@0.5 = {m['mAP50']:.4f} [{lo:.4f}, {hi:.4f}] on {m['n_images']} images / {m['n_gt']} boxes"
              + (f" | reference (Pi 5) {want:.4f}, difference {m['mAP50'] - want:+.4f}" if want is not None else ""))


if __name__ == "__main__":
    main()
