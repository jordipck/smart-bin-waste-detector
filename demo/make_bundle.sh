#!/usr/bin/env bash
# Build a small self-contained zip (no weights; they download on first run) for Colab or a laptop without the repo.
#   bash demo/make_bundle.sh            -> ../wastebin-demo.zip (next to the repo folder)
set -euo pipefail
cd "$(dirname "$0")/.."
python3 - "${1:-../wastebin-demo.zip}" <<'PY'
import sys, zipfile
from pathlib import Path
files = ["demo/app.py", "demo/README.md", "demo/requirements-demo.txt", "demo/make_examples.py", "demo/make_screens.py",
         "demo/make_bundle.sh", "demo/test_demo.py", "demo/demo_colab.ipynb", "eval/__init__.py", "eval/common.py",
         "eval/hailo_engine.py", "configs/benchmark.yaml", "configs/classes.yaml", "results/operating_point.json"]
files += [str(p) for d in ("demo/examples", "demo/screens") for p in sorted(Path(d).glob("*")) if p.is_file()]
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, "wastebin-demo/" + f)
print(f"wrote {sys.argv[1]} ({Path(sys.argv[1]).stat().st_size / 1e6:.1f} MB, {len(files)} files)")
PY
