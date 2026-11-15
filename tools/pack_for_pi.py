"""Pack what the Raspberry Pi needs into one archive (no training data, no test data unless --final).

    python -m tools.pack_for_pi            # code + configs + ONNX/HEF models + val images + manifest
    python -m tools.pack_for_pi --final    # additionally the TACO test images and station_test (final reading only)

On the Pi:  tar -xf pi_bundle.tar && cd wastebin-hailo-bench
Labels are not needed on the Pi: predictions are scored on the PC by eval.collect_results.
"""
import argparse
import tarfile

from eval.common import REPO, load_cfg, repo_path, split_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    root, out, n = repo_path(cfg["dataset"]["root"]), REPO / "pi_bundle.tar", 0
    arc = lambda p: str(REPO.name / p.relative_to(REPO))
    with tarfile.open(out, "w") as tar:
        for d in ("configs", "eval", "tools", "hailo", "export", "train", "docs", "splits"):
            tar.add(REPO / d, arc(REPO / d), filter=lambda t: None if "__pycache__" in t.name else t)
        for f in ("README.md", "requirements-pi.txt"):
            tar.add(REPO / f, arc(REPO / f))
        op = repo_path(cfg["paths"]["results_dir"]) / "operating_point.json"
        if op.exists():
            tar.add(op, arc(op))
        for d in (cfg["paths"]["onnx_dir"], cfg["paths"]["hef_dir"]):
            for f in sorted(repo_path(d).glob("*.*")) if repo_path(d).exists() else []:
                tar.add(f, arc(f))
                n += 1
        tar.add(root / "manifest.json", arc(root / "manifest.json"))
        splits = ["val"] + (["test", "station"] if a.final else [])
        for s in splits:
            for p in split_images(cfg, s):
                tar.add(p, arc(p))
    print(f"[ok] {out}: {n} model files, images of {splits}. Copy with: scp {out.name} pi@<pi-address>:~")


if __name__ == "__main__":
    main()
