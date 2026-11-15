"""ONNX Runtime FP32 predictions on the Pi 5 CPU (+ latency on val).

    python -m eval.predict_onnx [--run all] [--split val]

Needs only numpy, opencv, pyyaml, onnxruntime (no torch). Uses the same ONNX file that goes to the Hailo compiler.
"""
import argparse

import numpy as np

from .common import (RUNTIMES, add_split_args, decode_fp32, deploy_runs, guard_split, host_info, load_cfg, repo_path,
                     run_benchmark_passes, run_file, settings_block, sh, split_images, to_nchw_float, write_run)

RT = "onnx_fp32_pi5cpu"


def run(cfg, tag, split, latency):
    import onnxruntime as ort

    onnx = repo_path(cfg["paths"]["onnx_dir"]) / f"{tag}.onnx"
    if not onnx.exists():
        print(f"[pending] {tag}: {onnx} not found (python -m export.export_onnx --run {tag}, then copy to the Pi)")
        return
    images = split_images(cfg, split)
    if not images:
        print(f"[pending] {tag}: split '{split}' has no images")
        return
    so = ort.SessionOptions()
    so.intra_op_num_threads = cfg["latency"]["onnx_threads"]
    sess = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
    inp, ev = sess.get_inputs()[0].name, cfg["eval"]
    infer = lambda x: sess.run(None, {inp: x})[0]
    post = lambda y, conf: decode_fp32(y, cfg["nc"], conf, ev["iou_nms"], ev["max_det"])
    preds, sizes, e2e, lat = run_benchmark_passes(cfg, images, infer, post, to_nchw_float, None, latency)
    precision, runtime, device_name = RUNTIMES[RT]
    write_run(run_file(cfg, tag, RT, split), {
        "run": tag, "split": split, "runtime_tag": RT, "precision": precision, "runtime": runtime, "device": device_name,
        "model_file": str(onnx), "model_size_MB": onnx.stat().st_size / 1e6,
        "predictions": preds, "sizes": sizes, "e2e": e2e, "latency": lat, "settings": settings_block(cfg),
        "versions": {"onnxruntime": ort.__version__, "numpy": np.__version__},
        "host": {**host_info(), "cpu_model": sh("grep -m1 Model /proc/cpuinfo")},
        "notes": f"CPU only, {cfg['latency']['onnx_threads']} threads; e2e from a decoded image (no camera)",
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="all")
    ap.add_argument("--no-latency", action="store_true")
    add_split_args(ap)
    a = ap.parse_args()
    cfg = load_cfg()
    guard_split(cfg, a.split, a.final, f"onnx:{a.run}")
    if "aarch64" not in host_info()["machine"]:
        print("[warn] not running on aarch64: this row is defined as the Pi 5 CPU baseline.")
    for tag in (deploy_runs(cfg) if a.run == "all" else [a.run]):
        run(cfg, tag, a.split, latency=not a.no_latency and a.split == "val")
