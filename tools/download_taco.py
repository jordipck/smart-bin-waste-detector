"""Download TACO (official annotations) for this project.

    python -m tools.download_taco [--annotations-only]

1. Fetches data/annotations.json from a pinned commit of github.com/pedropro/TACO and checks its SHA-256.
2. Downloads every image URL listed in it (resumable; re-run to retry failures).
3. Stores each image EXIF-normalised (pixels rotated upright, EXIF removed) and downscaled so the longer
   side is at most dataset.taco.max_side. Labels are normalised, so downscaling does not change them.
   An image whose upright size does not match the size in the annotations is rejected and logged.

Output: <root>/annotations.json, <root>/images/<batch>_<name>.jpg, <root>/download_log.json

TACO: Proença & Simões, "TACO: Trash Annotations in Context for Litter Detection", 2020. CC BY 4.0.
"""
import argparse
import hashlib
import io
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from eval.common import flat_name, load_cfg, repo_path

UA = {"User-Agent": "wastebin-hailo-bench/1.0 (student project; TACO downloader)"}


def fetch(url: str, timeout: int = 60) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def get_annotations(cfg) -> dict:
    t, root = cfg["dataset"]["taco"], repo_path(cfg["dataset"]["root"])
    root.mkdir(parents=True, exist_ok=True)
    p = root / "annotations.json"
    if not p.exists():
        p.write_bytes(fetch(t["annotations_url"]))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if sha != t["annotations_sha256"]:
        raise SystemExit(f"[abort] {p} has SHA-256 {sha}, expected {t['annotations_sha256']}. The committed splits "
                         "belong to the pinned file; delete the download and retry, do not continue with another version.")
    return json.loads(p.read_text())


def one(img, out_dir, max_side, quality):
    from PIL import Image, ImageOps

    dst = out_dir / flat_name(img["file_name"])
    if dst.exists():
        return img["file_name"], "ok (cached)"
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(fetch(img["flickr_url"])))).convert("RGB")
    except Exception as e:  # noqa: BLE001
        return img["file_name"], f"download/decode failed: {type(e).__name__}: {e}"
    if im.size != (img["width"], img["height"]):
        return img["file_name"], f"size mismatch: file {im.size}, annotations {(img['width'], img['height'])}"
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    tmp = dst.with_suffix(".part")
    im.save(tmp, "JPEG", quality=quality)
    tmp.replace(dst)
    return img["file_name"], "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations-only", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    t, root = cfg["dataset"]["taco"], repo_path(cfg["dataset"]["root"])
    ann = get_annotations(cfg)
    print(f"[ok] annotations: {len(ann['images'])} images, {len(ann['annotations'])} boxes, {len(ann['categories'])} categories")
    if a.annotations_only:
        return
    out = root / "images"
    out.mkdir(parents=True, exist_ok=True)
    status, n = {}, len(ann["images"])
    with ThreadPoolExecutor(t["download_workers"]) as ex:
        for i, (name, st) in enumerate(ex.map(lambda im: one(im, out, t["max_side"], t["jpeg_quality"]), ann["images"]), 1):
            status[name] = st
            if i % 100 == 0 or i == n:
                print(f"  {i}/{n}  failed so far: {sum(not s.startswith('ok') for s in status.values())}", flush=True)
    bad = {k: v for k, v in status.items() if not v.startswith("ok")}
    (root / "download_log.json").write_text(json.dumps({"ok": n - len(bad), "failed": bad, "max_side": t["max_side"]}, indent=1))
    print(f"[ok] {n - len(bad)}/{n} images in {out}")
    if bad:
        print(f"[WARNING] {len(bad)} images failed (see {root / 'download_log.json'}). Re-run to retry. Images still "
              "missing are left out of the dataset and counted by tools.remap_labels; the split lists do not change.")


if __name__ == "__main__":
    main()
