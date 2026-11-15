"""Hailo-8L INT8 predictions on the Pi 5 (+ latency and `hailortcli benchmark` on val).

    python -m eval.predict_hailo [--run all] [--split val]
"""
import argparse
import subprocess

import numpy as np

from .common import (RUNTIMES, accuracy_pass, add_split_args, deploy_conf, deploy_runs, e2e_pass, guard_split, host_info,
                     latency_pass, load_cfg, repo_path, run_file, settings_block, sh, split_images, to_rgb_uint8, write_run)
from .hailo_engine import HailoEngine, pi_environment

RT = "hailo_int8_pi5"


def run(cfg, tag, split, latency, skip_cli):
    hef = repo_path(cfg["paths"]["hef_dir"]) / f"{tag}.hef"
    if not hef.exists():
        print(f"[pending] {tag}: {hef} not found (compile with hailo/compile_hef.py on x86, copy to the Pi)")
        return
    images = split_images(cfg, split)
    if not images:
        print(f"[pending] {tag}: split '{split}' has no images")
        return
    with HailoEngine(hef, cfg, cfg["eval"]["conf"]) as eng:          # mAP settings
        preds, sizes = accuracy_pass(cfg, images, eng.infer, eng.post, to_rgb_uint8)
    e2e = lat = cli = None
    if latency:
        with HailoEngine(hef, cfg, deploy_conf(cfg)) as eng:         # deployment threshold
            e2e = e2e_pass(cfg, images, eng.infer, eng.post, to_rgb_uint8)
            lat = latency_pass(cfg, images, eng.infer, to_rgb_uint8)
        if not skip_cli:
            try:
                cli = subprocess.run(f"hailortcli benchmark {hef}", shell=True, capture_output=True, text=True, timeout=300).stdout
            except Exception as e:  # noqa: BLE001
                cli = f"<failed: {e}>"
    precision, runtime, device_name = RUNTIMES[RT]
    env = pi_environment()
    write_run(run_file(cfg, tag, RT, split), {
        "run": tag, "split": split, "runtime_tag": RT, "precision": precision, "runtime": runtime, "device": device_name,
        "model_file": str(hef), "model_size_MB": hef.stat().st_size / 1e6,
        "predictions": preds, "sizes": sizes, "e2e": e2e, "latency": lat, "hailortcli_benchmark": cli,
        "settings": settings_block(cfg),
        "versions": {"hailort": env["hailort_cli"], "hailo_platform": env["hailort_python"], "numpy": np.__version__},
        "host": {**host_info(), **env},
        "notes": f"inference time = HailoRT run(), includes the Hailo NMS on the Pi CPU; PCIe {env['pcie_gen']}",
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="all")
    ap.add_argument("--no-latency", action="store_true")
    ap.add_argument("--skip-cli-benchmark", action="store_true")
    add_split_args(ap)
    a = ap.parse_args()
    cfg = load_cfg()
    guard_split(cfg, a.split, a.final, f"hailo:{a.run}")
    want, have = cfg["hailo"]["hailort_version"], sh("hailortcli --version")
    if want.rsplit(".", 1)[0] not in have:
        print(f"[warn] HailoRT on this Pi: '{have}'. HEFs built with DFC {cfg['hailo']['dfc_version']} expect "
              f"HailoRT {want}. A mismatch usually fails at HEF load; record both versions either way.")
    for tag in (deploy_runs(cfg) if a.run == "all" else [a.run]):
        run(cfg, tag, a.split, not a.no_latency and a.split == "val", a.skip_cli_benchmark)
