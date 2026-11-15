"""TACO annotations (COCO format, 60 categories) -> YOLO labels with the 4 bin classes.

    python -m tools.remap_labels            # dry run: prints the mapping check and per-class counts, writes nothing
    python -m tools.remap_labels --write    # writes labels + manifest; requires remap.confirmed: true

An image is part of the dataset when (a) its file was downloaded and (b) it has at least one mapped box.
Objects of unmapped categories are dropped and counted. Split membership comes only from splits/*.txt.
"""
import argparse
import json
from collections import Counter

from eval.common import flat_name, load_cfg, repo_path

REFUSED_WARN = 50
MIN_EVAL_IMAGES = 10


def category_lut(ann: dict, cfg: dict):
    """{taco category id -> bin class index} plus a report of name problems."""
    by_name = {c["name"]: c["id"] for c in ann["categories"]}
    by_lower = {c["name"].lower(): c["name"] for c in ann["categories"]}
    lut, report, seen = {}, {"case_differences": [], "not_in_taco": [], "duplicates": []}, set()
    for target, sources in cfg["remap"]["mapping"].items():
        if target not in cfg["names"]:
            raise SystemExit(f"mapping target '{target}' is not one of the class names {cfg['names']}")
        for s in sources:
            name = s
            if s not in by_name:
                if s.lower() in by_lower:
                    name = by_lower[s.lower()]
                    report["case_differences"].append(f"'{s}' matched to TACO '{name}'")
                else:
                    report["not_in_taco"].append(s)
                    continue
            if name in seen:
                report["duplicates"].append(name)
                continue
            seen.add(name)
            lut[by_name[name]] = cfg["names"].index(target)
    report["dropped_categories"] = sorted(c["name"] for c in ann["categories"] if c["id"] not in lut)
    return lut, report


def read_splits(cfg) -> dict:
    d = repo_path(cfg["dataset"]["splits_dir"])
    return {s: (d / f"{s}.txt").read_text().split("\n")[:-1] for s in ("train", "val", "test")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    from tools.download_taco import get_annotations

    ann, root, names = get_annotations(cfg), repo_path(cfg["dataset"]["root"]), cfg["names"]
    lut, rep = category_lut(ann, cfg)
    cat_name = {c["id"]: c["name"] for c in ann["categories"]}
    print("== Mapping check against the TACO annotations file ==")
    for k in ("case_differences", "not_in_taco", "duplicates"):
        print(f"{k}: {rep[k] or 'none'}")
    if rep["not_in_taco"] or rep["duplicates"]:
        raise SystemExit("[abort] fix configs/classes.yaml first.")

    split_of = {f: s for s, files in read_splits(cfg).items() for f in files}
    imgs = {im["id"]: im for im in ann["images"]}
    missing_split = [im["file_name"] for im in ann["images"] if im["file_name"] not in split_of]
    if missing_split:
        raise SystemExit(f"[abort] {len(missing_split)} images are in no split list; splits/ does not match the annotations.")
    have_images = (root / "images").exists() and any((root / "images").iterdir())

    labels, dropped, src_counts = {}, Counter(), Counter()
    for an in ann["annotations"]:
        im = imgs[an["image_id"]]
        if an["category_id"] not in lut:
            dropped[cat_name[an["category_id"]]] += 1
            continue
        x, y, w, h = an["bbox"]
        x1, y1 = max(0.0, x) / im["width"], max(0.0, y) / im["height"]
        x2, y2 = min(im["width"], x + w) / im["width"], min(im["height"], y + h) / im["height"]
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            dropped["<degenerate box>"] += 1
            continue
        c = lut[an["category_id"]]
        src_counts[(names[c], cat_name[an["category_id"]])] += 1
        labels.setdefault(im["file_name"], []).append(f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")

    manifest = {"splits": {"train": [], "val": [], "test": []}, "excluded": {"no_mapped_box": [], "image_missing": []}}
    boxes, images, img_with = Counter(), Counter(), Counter()
    for im in sorted(ann["images"], key=lambda z: z["file_name"]):
        f, s = im["file_name"], split_of[im["file_name"]]
        if f not in labels:
            manifest["excluded"]["no_mapped_box"].append(f)
        elif have_images and not (root / "images" / flat_name(f)).exists():
            manifest["excluded"]["image_missing"].append(f)
        else:
            manifest["splits"][s].append(flat_name(f))
            images[s] += 1
            for line in labels[f]:
                boxes[(s, int(line.split()[0]))] += 1
            for c in {int(line.split()[0]) for line in labels[f]}:
                img_with[(s, c)] += 1

    print("\n== Boxes per bin class and split" + ("" if have_images else " (images not downloaded yet: counts assume all download)") + " ==")
    print(f"{'class':24s}{'train':>8s}{'val':>8s}{'test':>8s}{'total':>8s}")
    for c, n in enumerate(names):
        row = [boxes[(s, c)] for s in ("train", "val", "test")]
        print(f"{n:24s}{row[0]:8d}{row[1]:8d}{row[2]:8d}{sum(row):8d}")
    print(f"{'images':24s}{images['train']:8d}{images['val']:8d}{images['test']:8d}{sum(images.values()):8d}")
    print("\n== Images containing each bin class ==")
    for c, n in enumerate(names):
        row = [img_with[(s, c)] for s in ("train", "val", "test")]
        print(f"{n:24s}{row[0]:8d}{row[1]:8d}{row[2]:8d}{sum(row):8d}")
        for s, k in (("val", row[1]), ("test", row[2])):
            if 0 < k < MIN_EVAL_IMAGES:
                print(f"  [WARNING] {n}: only {k} {s} images contain it; its AP on {s} will be very noisy.")
    print("\n== Source categories per bin class (all splits) ==")
    for n in names:
        print(f"{n}: " + ", ".join(f"{k[1]} {v}" for k, v in sorted(src_counts.items(), key=lambda kv: -kv[1]) if k[0] == n))
    print(f"\n== Dropped: {sum(dropped.values())} boxes ==\n" + ", ".join(f"{k} {v}" for k, v in dropped.most_common()))
    print(f"Images excluded: {len(manifest['excluded']['no_mapped_box'])} with no mapped box, "
          f"{len(manifest['excluded']['image_missing'])} not downloaded")
    for s in ("val", "test"):
        empty = [n for c, n in enumerate(names) if boxes[(s, c)] == 0]
        if empty:
            print(f"[WARNING] classes absent from {s}: {empty}")
    if "Refused" in names:
        r = boxes[("train", names.index("Refused"))]
        if r < REFUSED_WARN:
            print(f"[WARNING] Refused has only {r} boxes in train (< {REFUSED_WARN}). Not merged. Options: keep and report "
                  "its AP as unreliable, or add own photos of refused items to train.")

    if not a.write:
        print("\nDry run: nothing written. Set remap.confirmed: true in configs/classes.yaml, then run with --write.")
        return
    if not cfg["remap"].get("confirmed"):
        raise SystemExit("[refused] remap.confirmed is false in configs/classes.yaml. Confirm the mapping first.")
    if not have_images:
        raise SystemExit("[abort] no images in the dataset folder: run `python -m tools.download_taco` first.")
    lab_dir = root / "labels"
    lab_dir.mkdir(parents=True, exist_ok=True)
    for old in lab_dir.glob("*.txt"):
        old.unlink()
    inv = {flat_name(f): f for f in labels}
    for s, files in manifest["splits"].items():
        for fl in files:
            (lab_dir / fl).with_suffix(".txt").write_text("\n".join(labels[inv[fl]]) + "\n")
        # Ultralytics image-list files (train and val only are given to the trainer)
        (root / f"{s}.txt").write_text("\n".join(str(root / "images" / fl) for fl in files) + "\n")
    manifest["dropped_boxes"] = dict(dropped)
    manifest["mapping"] = cfg["remap"]["mapping"]
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[ok] labels -> {lab_dir}; manifest -> {root / 'manifest.json'}")


if __name__ == "__main__":
    main()
