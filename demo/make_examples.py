"""Copy the fallback example photos for the demo from the local TACO validation split (never test or train).

    python demo/make_examples.py          # needs data/taco4 (tools.download_taco + tools.remap_labels --write)

The six photos were picked from the 227 val images by running YOLOv8m seed 0 once: three confident and right,
one confident and wrong, one right-but-below-threshold (UNSURE), and one Refused item. They show behaviour on purpose,
they are not a sample of accuracy (see the report for that).
"""
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.common import label_path, load_cfg, split_images  # noqa: E402

PICKS = [  # file, short title shown under the thumbnail
    ("batch_6_000021.JPG", "Confident and right"),
    ("batch_1_000105.JPG", "Confident and right"),
    ("batch_4_000006.JPG", "Confident and right"),
    ("batch_4_000042.JPG", "Confident but wrong"),
    ("batch_1_000031.jpg", "Right but below 0.912 (UNSURE)"),
    ("batch_1_000055.jpg", "Refused item, model unsure"),
]
cfg = load_cfg()
val = {p.name: p for p in split_images(cfg, "val")}
out = Path(__file__).resolve().parent / "examples"
out.mkdir(exist_ok=True)
rows = []
for name, title in PICKS:
    p = val[name]                                    # KeyError = not a val image
    cls = Counter(int(l.split()[0]) for l in label_path(p).read_text().splitlines() if l.strip())
    gt = ", ".join(f"{cfg['names'][c].split(' (')[0]} x{n}" for c, n in sorted(cls.items()))
    shutil.copy(p, out / name)
    rows.append({"file": name, "title": title, "gt": gt})
(out / "examples.json").write_text(json.dumps(rows, indent=1))
print(json.dumps(rows, indent=1))
