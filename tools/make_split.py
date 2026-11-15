"""SUPERSEDED by tools/make_split_grouped.py (review fix F1); kept for reference only. Old method: split by image.

    python -m tools.make_split            # refuses to run if splits/ already has lists

Method: every one of the 1500 official images is assigned to exactly one split (70/15/15, fixed seed).
Stratification: each image is put in the stratum of the rarest bin class it contains (rarest = fewest
images overall; images with no mapped object form their own stratum); each stratum is shuffled with the
seed and divided 70/15/15, with at least one image in val and in test when the stratum has 3 or more.
The lists hold TACO file names, so they do not depend on which images later download successfully.
"""
import hashlib
import json
import random
from collections import Counter

from eval.common import load_cfg, repo_path
from tools.remap_labels import category_lut


def assign(ann: dict, lut: dict, names: list, fractions: dict, seed: int) -> dict:
    per_img = {im["id"]: set() for im in ann["images"]}
    for a in ann["annotations"]:
        if a["category_id"] in lut:
            per_img[a["image_id"]].add(lut[a["category_id"]])
    freq = Counter(c for s in per_img.values() for c in s)
    order = sorted(range(len(names)), key=lambda c: (freq[c], c))       # rarest class first
    strata = {}
    for im in sorted(ann["images"], key=lambda x: x["file_name"]):
        key = next((c for c in order if c in per_img[im["id"]]), -1)
        strata.setdefault(key, []).append(im["file_name"])
    out, rng = {"train": [], "val": [], "test": []}, random.Random(seed)
    for key in sorted(strata):
        files = strata[key]
        rng.shuffle(files)
        n = len(files)
        nv = max(1, round(fractions["val"] * n)) if n >= 3 else 0
        nt = max(1, round(fractions["test"] * n)) if n >= 3 else 0
        out["val"] += files[:nv]
        out["test"] += files[nv:nv + nt]
        out["train"] += files[nv + nt:]
    return {k: sorted(v) for k, v in out.items()}


def main():
    cfg = load_cfg()
    d = repo_path(cfg["dataset"]["splits_dir"])
    if any((d / f"{s}.txt").exists() for s in ("train", "val", "test")):
        raise SystemExit(f"[refused] {d} already contains split lists. The split is made once and never changed.")
    from tools.download_taco import get_annotations

    ann = get_annotations(cfg)
    lut, _ = category_lut(ann, cfg)
    sp = cfg["dataset"]["split"]
    split = assign(ann, lut, cfg["names"], sp["fractions"], sp["seed"])
    d.mkdir(parents=True, exist_ok=True)
    for k, v in split.items():
        (d / f"{k}.txt").write_text("\n".join(v) + "\n")
    (d / "split_meta.json").write_text(json.dumps({
        "method": "by image; stratified on the rarest bin class present; see tools/make_split.py",
        "seed": sp["seed"], "fractions": sp["fractions"], "counts": {k: len(v) for k, v in split.items()},
        "annotations_sha256": cfg["dataset"]["taco"]["annotations_sha256"],
        "mapping_sha256_at_split_time": hashlib.sha256(json.dumps(cfg["remap"]["mapping"], sort_keys=True).encode()).hexdigest(),
    }, indent=1))
    print({k: len(v) for k, v in split.items()})


if __name__ == "__main__":
    main()
