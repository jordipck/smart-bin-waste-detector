"""ONNX -> HEF for Hailo-8L with Hailo Model Zoo v2.18 / Dataflow Compiler v3.33.1.

    python -m hailo.compile_hef [--run all]

Run inside the Hailo environment (DFC + hailo_model_zoo installed), on x86 Linux.
`hailomz compile` performs parse -> optimize (quantize with the calibration set) -> compile.
The Model Zoo's own network YAML and model script (.alls) for yolov8n/s/m are used unchanged
(input normalisation, sigmoid outputs, Hailo NMS post-process); --classes sets the NMS class count.
Note: the zoo script for yolov8m adds post-quantization fine-tuning; yolov8n/s use the default flow.
Everything the report must cite is written to results/hailo_compile_info.json.
"""
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

from eval.common import deploy_runs, load_cfg, repo_path, sh


def zoo_cfg_dir() -> Path:
    import hailo_model_zoo

    return Path(hailo_model_zoo.__file__).parent / "cfg"


def summarise(alls: str, log: str) -> dict:
    lvl = re.search(r"optimization_level=(\d+)", alls)
    comp = re.search(r"compression_level=(\d+)", alls)
    return {
        "optimization_level_in_script": int(lvl.group(1)) if lvl else "not set (DFC default: 2 with GPU and >=1024 "
                                                                       "calibration images, otherwise lower)",
        "compression_level_in_script": int(comp.group(1)) if comp else "not set (default)",
        "post_quantization": re.findall(r"post_quantization_optimization\((\w+)", alls),
        "layers_16bit": bool(re.search(r"precision_mode=a16_w16", alls)),
        "log_optimization_lines": sorted(set(re.findall(r".*[Oo]ptimization [Ll]evel.*", log)))[:10],
        "log_warnings": sorted(set(l.strip() for l in log.splitlines() if "warning" in l.lower()))[:50],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="all")
    ap.add_argument("--end-node-names", nargs="*", default=None, help="override parser end nodes (rarely needed)")
    ap.add_argument("--skip-version-check", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    h = cfg["hailo"]
    work, hef_dir = repo_path(h["work_dir"]), repo_path(cfg["paths"]["hef_dir"])
    calib = work / "calib"
    if not calib.exists():
        raise SystemExit("Run `python -m hailo.make_calib_set` first.")
    n_calib = len(list(calib.iterdir()))
    hef_dir.mkdir(parents=True, exist_ok=True)

    versions = {"hailomz": sh("hailomz --version"), "dfc": sh("hailo --version"),
                "pip_hailo": sh("pip list 2>/dev/null | grep -i hailo"),
                "pip_other": sh("pip list 2>/dev/null | grep -i -E 'tensorflow|onnx|numpy'")}
    print(json.dumps(versions, indent=1))
    pip = {l.split()[0].lower().replace("_", "-"): l.split()[1] for l in versions["pip_hailo"].splitlines() if len(l.split()) > 1}
    for want, pkg, label in ((h["model_zoo_version"], "hailo-model-zoo", "Hailo Model Zoo"),
                             (h["dfc_version"], "hailo-dataflow-compiler", "Dataflow Compiler")):
        have = pip.get(pkg, "not installed")
        if not have.startswith(want) and not a.skip_version_check:
            raise SystemExit(f"[abort] {label}: config expects {want}, environment has {have}. Do not use the 5.x "
                             "branch (Hailo-10H). Use --skip-version-check only if you record the difference.")
    zoo = zoo_cfg_dir()
    info_path = repo_path(cfg["paths"]["results_dir"]) / "hailo_compile_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}

    for tag in (deploy_runs(cfg) if a.run == "all" else [a.run]):
        name = cfg["runs"][tag]["arch"]            # Model Zoo network name: yolov8n / yolov8s / yolov8m
        onnx = repo_path(cfg["paths"]["onnx_dir"]) / f"{tag}.onnx"
        if not onnx.exists():
            print(f"[pending] {tag}: {onnx} not found")
            continue
        wd = work / tag
        wd.mkdir(parents=True, exist_ok=True)
        alls_text = (zoo / "alls" / "generic" / f"{name}.alls").read_text()
        cmd = ["hailomz", "compile", name, "--ckpt", str(onnx), "--hw-arch", h["hw_arch"], "--calib-path", str(calib),
               "--classes", str(cfg["nc"])]
        if a.end_node_names:
            cmd += ["--end-node-names", *a.end_node_names]
        print(" ".join(cmd))
        log = wd / "compile.log"
        with open(log, "w") as f:
            p = subprocess.Popen(cmd, cwd=wd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                print(line, end=""), f.write(line)
            rc = p.wait()
        hef = wd / f"{name}.hef"
        ok = rc == 0 and hef.exists()
        if ok:
            shutil.copy2(hef, hef_dir / f"{tag}.hef")
        info[tag] = {
            "status": "ok" if ok else f"failed (exit {rc}); see {log}",
            "command": " ".join(cmd), "hw_arch": h["hw_arch"], "versions": versions,
            "calibration": {"images_in_folder": n_calib, "split": "train"},
            "model_script": f"Model Zoo {name}.alls, unchanged",
            "model_script_text": alls_text,
            **summarise(alls_text, log.read_text()),
        }
        info_path.write_text(json.dumps(info, indent=2))
        print(f"[{'ok' if ok else 'FAILED'}] {tag}")


if __name__ == "__main__":
    main()
