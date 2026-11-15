"""Build the Hailo calibration folder from the TRAIN split only.

    python -m hailo.make_calib_set

Refuses to continue if any calibration image is also a val or TACO-test image (by file name or by content).
Only file bytes of val/test are hashed for this leak check; no labels or predictions are read.
"""
import hashlib
import json
import random
import shutil

from eval.common import load_cfg, repo_path, split_images


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def main():
    cfg = load_cfg()
    h = cfg["hailo"]
    train, test = split_images(cfg, "train"), split_images(cfg, "val") + split_images(cfg, "test")
    n = min(h["calib_images"], len(train))
    if n < h["calib_images"]:
        print(f"[note] {h['calib_images']} calibration images requested, train has {len(train)}: using {n}.")
    pick = sorted(random.Random(h["calib_seed"]).sample(train, n))
    test_names, test_hash = {p.name for p in test}, {md5(p) for p in test}
    leak = [p.name for p in pick if p.name in test_names or md5(p) in test_hash]
    if leak:
        raise SystemExit(f"[abort] {len(leak)} calibration images also occur in val/test, e.g. {leak[:5]}. "
                         "Do not continue; report this (the split must not be changed silently).")
    out = repo_path(h["work_dir"]) / "calib"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for p in pick:
        shutil.copy2(p, out / p.name)
    (out.parent / "calib_manifest.json").write_text(json.dumps(
        {"source_split": "train", "seed": h["calib_seed"], "count": n, "files": [p.name for p in pick]}, indent=1))
    print(f"[ok] {n} train images -> {out}")


if __name__ == "__main__":
    main()
