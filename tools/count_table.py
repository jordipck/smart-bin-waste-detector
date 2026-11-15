"""Dataset counts for the report: images and boxes per class per split.

    python -m tools.count_table        # -> results/dataset_counts.csv and results/dataset_counts.md

Reads label files only (no model, no predictions). station_test is listed as pending while it is empty.
"""
import csv
from collections import Counter

from eval.common import label_path, load_cfg, repo_path, split_images


def count(images):
    boxes, with_class = Counter(), Counter()
    for p in images:
        lp = label_path(p)
        cls = [int(float(l.split()[0])) for l in lp.read_text().splitlines() if l.strip()] if lp.exists() else []
        boxes.update(cls)
        with_class.update(set(cls))
    return boxes, with_class


def main():
    cfg = load_cfg()
    names, rows = cfg["names"], []
    for split, label in (("train", "train"), ("val", "val"), ("test", "TACO test"), ("station", "station_test")):
        try:
            images = split_images(cfg, split)
        except FileNotFoundError:
            images = None
        if not images:
            rows.append({"split": label, "images": "pending", **{f"{n} boxes": "pending" for n in names},
                         **{f"{n} images": "pending" for n in names}, "total boxes": "pending"})
            continue
        b, w = count(images)
        rows.append({"split": label, "images": len(images), **{f"{n} boxes": b[i] for i, n in enumerate(names)},
                     **{f"{n} images": w[i] for i, n in enumerate(names)}, "total boxes": sum(b.values())})
    taco = [r for r in rows if r["split"] in ("train", "val", "TACO test")]
    if all(r["images"] != "pending" for r in taco):     # total over the three TACO splits
        rows.insert(3, {"split": "TACO total (train+val+test)", **{k: sum(r[k] for r in taco) for k in taco[0] if k != "split"}})
    cols = ["split", "images", *[f"{n} boxes" for n in names], "total boxes", *[f"{n} images" for n in names]]
    res = repo_path(cfg["paths"]["results_dir"])
    res.mkdir(parents=True, exist_ok=True)
    with open(res / "dataset_counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader(), w.writerows(rows)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    md += ["", "\"<class> images\" = number of images containing at least one box of that class.",
           "Source: TACO official annotations (Proença & Simões, 2020, CC BY 4.0), remapped with configs/classes.yaml."]
    (res / "dataset_counts.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
