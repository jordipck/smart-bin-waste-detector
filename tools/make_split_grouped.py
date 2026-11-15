"""Make the ONE train/val/test split of TACO, grouped by upload session (review fix F1; replaces tools/make_split.py).

    python -m tools.make_split_grouped            # writes splits/train|val|test.txt, split_meta.json, groups.json
                                                  # (refuses if splits/ already has lists; the split is made once)

Why: TACO photos come in upload sessions from the same photographer / street / table. A split by image puts
near-identical scenes in train and val/test (89% of val/test images in the committed split have an
upload-session sibling in train), which inflates val/test mAP.

Groups (no extra metadata needed, everything is in annotations.json):
  * Flickr-hosted images (img.tacodataset.org/img/<flickr_id>.jpg): sorted by Flickr photo id; a new group
    starts when the id jumps by more than GAP (default 10,000) -> one group ~ one upload session.
  * OpenLitterMap images (olm-s3.../<dir>/...): one group per <dir>.
Whole groups are assigned to train/val/test (70/15/15 by image count), stratified so that each bin class,
Refused included, appears in val and test. Several seeds are tried; the one whose per-class box shares
in val/test are closest to train is kept (chosen from label COUNTS only, no model involved).
Must be run BEFORE any training. Afterwards the lists are frozen like the original ones.
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict

from eval.common import load_cfg, repo_path
from tools.remap_labels import category_lut

GAP = 10_000


def groups_of(ann: dict, gap: int = GAP) -> dict:
    """{file_name -> group id}."""
    g, flickr = {}, []
    for im in ann["images"]:
        u = im["flickr_url"]
        m = re.search(r"/img/(\d+)\.jpg", u)
        if m:
            flickr.append((int(m.group(1)), im["file_name"]))
            continue
        m = re.search(r"amazonaws\.com/([^/]+)/", u)
        g[im["file_name"]] = f"olm_{m.group(1)}" if m else f"single_{im['file_name']}"
    flickr.sort()
    k = 0
    for i, (fid, f) in enumerate(flickr):
        if i and fid - flickr[i - 1][0] > gap:
            k += 1
        g[f] = f"flickr_{k}"
    return g


def assign(ann, lut, names, fractions, seed, gap=GAP):
    grp = groups_of(ann, gap)
    fname = {im["id"]: im["file_name"] for im in ann["images"]}
    members = defaultdict(list)
    for f, k in grp.items():
        members[k].append(f)
    boxes = defaultdict(Counter)                        # group -> class -> boxes
    for a in ann["annotations"]:
        if a["category_id"] in lut:
            boxes[grp[fname[a["image_id"]]]][lut[a["category_id"]]] += 1
    n_total = len(ann["images"])
    target = {s: fractions[s] * n_total for s in ("train", "val", "test")}
    cap = target["val"] / 3                             # a group bigger than this always goes to train
    rng = random.Random(seed)
    keys = sorted(members)
    rng.shuffle(keys)
    rarest = min(range(len(names)), key=lambda c: sum(b[c] for b in boxes.values()))
    keys.sort(key=lambda k: (len(members[k]) <= cap, boxes[k][rarest] == 0))   # big groups, then rare-class groups, then rest
    out, cnt = {"train": [], "val": [], "test": []}, Counter()
    for k in keys:
        n = len(members[k])
        if n > cap:
            s = "train"
        else:                                           # the split furthest below its target share
            s = max(("train", "val", "test"), key=lambda x: ((target[x] - cnt[x]) / target[x], rng.random()))
        out[s] += members[k]
        cnt[s] += n
    return {k: sorted(v) for k, v in out.items()}


def score(split, ann, lut, names):
    fname = {im["id"]: im["file_name"] for im in ann["images"]}
    where = {f: s for s, fs in split.items() for f in fs}
    b = defaultdict(Counter)
    imgs = defaultdict(Counter)
    seen = set()
    for a in ann["annotations"]:
        if a["category_id"] in lut:
            s, c = where[fname[a["image_id"]]], lut[a["category_id"]]
            b[s][c] += 1
            if (a["image_id"], c) not in seen:
                seen.add((a["image_id"], c))
                imgs[s][c] += 1
    share = {s: [b[s][c] / max(1, sum(b[s].values())) for c in range(len(names))] for s in b}
    dev = sum(abs(share[s][c] - share["train"][c]) for s in ("val", "test") for c in range(len(names)))
    frac_dev = sum(abs(len(split[s]) / 1500 - f) for s, f in (("train", .7), ("val", .15), ("test", .15)))
    missing = sum(imgs[s][c] < 3 for s in ("val", "test") for c in range(len(names)))
    # every class should keep roughly 70/15/15 of its images (stops Refused from draining out of train)
    img_dev = sum(abs(imgs[s][c] / max(1, sum(imgs[x][c] for x in ("train", "val", "test"))) - f)
                  for s, f in (("train", .7), ("val", .15), ("test", .15)) for c in range(len(names)))
    return 5 * dev + 2 * frac_dev + 10 * missing + img_dev, b, imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="splits")
    ap.add_argument("--tries", type=int, default=500)
    ap.add_argument("--gap", type=int, default=GAP)
    a = ap.parse_args()
    cfg = load_cfg()
    d = repo_path(a.out)
    if any((d / f"{s}.txt").exists() for s in ("train", "val", "test")):
        raise SystemExit(f"[refused] {d} already has split lists; the split is made once.")
    from tools.download_taco import get_annotations

    ann = get_annotations(cfg)
    lut, _ = category_lut(ann, cfg)
    sp = cfg["dataset"]["split"]
    best = None
    for seed in range(a.tries):
        s = assign(ann, lut, cfg["names"], sp["fractions"], seed, a.gap)
        sc, b, imgs = score(s, ann, lut, cfg["names"])
        if best is None or sc < best[0]:
            best = (sc, seed, s, b, imgs)
    sc, seed, split, b, imgs = best
    d.mkdir(parents=True, exist_ok=True)
    for k, v in split.items():
        (d / f"{k}.txt").write_text("\n".join(v) + "\n")
    meta = {
        "method": f"grouped by upload session (Flickr id gap <= {a.gap}; OpenLitterMap folder), whole groups assigned; "
                  "best of seeds 0..%d by class-share balance (label counts only)" % (a.tries - 1),
        "seed": seed, "counts": {k: len(v) for k, v in split.items()},
        "boxes": {s: {cfg["names"][c]: b[s][c] for c in range(len(cfg["names"]))} for s in ("train", "val", "test")},
        "images_with_class": {s: {cfg["names"][c]: imgs[s][c] for c in range(len(cfg["names"]))} for s in ("train", "val", "test")},
        "annotations_sha256": cfg["dataset"]["taco"]["annotations_sha256"],
        "mapping_sha256_at_split_time": hashlib.sha256(json.dumps(cfg["remap"]["mapping"], sort_keys=True).encode()).hexdigest(),
    }
    (d / "split_meta.json").write_text(json.dumps(meta, indent=1))
    # session group of every image, so tests can check that no group spans two splits (no dataset download needed)
    (d / "groups.json").write_text(json.dumps(groups_of(ann, a.gap), indent=0, sort_keys=True))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
