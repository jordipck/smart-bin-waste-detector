"""Quick checks for the demo: python -m pytest demo/test_demo.py -q   (needs the ONNX files; run the app once to fetch them)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app  # noqa: E402


def d(*rows):
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def test_decision_rules():
    assert app.decide(d(), 0.912)[0] == "unsure"
    assert app.decide(d([0, 0, 9, 9, 0.80, 0]), 0.912)[0] == "unsure"
    assert app.decide(d([0, 0, 9, 9, 0.95, 1]), 0.912)[0] == "bin"
    assert app.decide(d([0, 0, 9, 9, 0.95, 3]), 0.912)[0] == "norid"          # Refused: no lid
    assert app.decide(d([0, 0, 9, 9, 0.80, 2]), 0.207)[0] == "bin"            # same score passes at the F1 point


def test_operating_points_match_report():
    assert app.T_COST == pytest.approx(0.912) and app.T_F1 == pytest.approx(0.207)


def test_url_guard_blocks_local_addresses():
    for u in ("http://127.0.0.1:7860/x.png", "http://localhost/x.png", "http://169.254.169.254/latest/meta-data", "file:///etc/passwd"):
        with pytest.raises(app.FetchError):
            app.load_url(u)


def test_detect_on_example():
    app.BACKEND = app.OnnxBackend(2)
    ex = app.load_examples()[1]
    from PIL import Image

    arr = np.asarray(Image.open(Path(__file__).parent / "examples" / ex["file"]).convert("RGB"))
    res = app.detect(arr, app.DEFAULT_MODEL)
    assert len(res["dets"]) and res["dets"][0, 4] > 0.9 and int(res["dets"][0, 5]) == 1   # Waste-to-Energy, as in the screenshot
