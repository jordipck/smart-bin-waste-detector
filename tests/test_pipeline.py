"""Self-checks that need no GPU, no Hailo tools and no dataset download:  python -m pytest tests -q"""
import json

import numpy as np
import pytest

from eval import baselines as B
from eval import common as C
from eval import metrics as M
from tools import make_split, remap_labels


def _write_dataset(tmp, n=12, seed=0, nc=4):
    rng = np.random.default_rng(seed)
    (tmp / "images").mkdir(parents=True), (tmp / "labels").mkdir(parents=True)
    images, gts = [], {}
    for i in range(n):
        p = tmp / "images" / f"im{i}.jpg"
        p.write_bytes(b"")
        rows, boxes = [], []
        for _ in range(rng.integers(1, 5)):
            c, cx, cy, w, h = rng.integers(0, nc), rng.uniform(.3, .7), rng.uniform(.3, .7), rng.uniform(.1, .3), rng.uniform(.1, .3)
            rows.append(f"{c} {cx} {cy} {w} {h}")
            boxes.append([(cx - w / 2) * 800, (cy - h / 2) * 600, (cx + w / 2) * 800, (cy + h / 2) * 600, 0.9, c])
        (tmp / "labels" / f"im{i}.txt").write_text("\n".join(rows))
        images.append(p), gts.__setitem__(p.stem, boxes)
    return images, gts, {p.stem: [800, 600] for p in images}


def test_perfect_predictions_score_one(tmp_path):
    images, gts, sizes = _write_dataset(tmp_path)
    r = M.evaluate(gts, sizes, images, 4, bootstrap=20, conf_fixed=0.5)
    assert r["mAP50"] > 0.99 and r["mAP50_95"] > 0.99 and r["recall"] > 0.99
    assert r["mAP50_ci95"][0] <= r["mAP50"] <= r["mAP50_ci95"][1] + 1e-9
    assert r["at_conf"]["precision"] > 0.99 and r["at_conf"]["recall"] > 0.99


def test_fixed_threshold_above_scores_gives_zero_recall(tmp_path):
    images, gts, sizes = _write_dataset(tmp_path)      # all scores are 0.9
    assert M.evaluate(gts, sizes, images, 4, conf_fixed=0.95)["at_conf"]["recall"] == 0.0


def test_wrong_class_scores_low_and_missing_image_raises(tmp_path):
    images, gts, sizes = _write_dataset(tmp_path)
    wrong = {k: [[*b[:5], (b[5] + 1) % 4] for b in v] for k, v in gts.items()}
    assert M.evaluate(wrong, sizes, images, 4)["mAP50"] < 0.35
    gts.pop(images[0].stem)
    with pytest.raises(ValueError):
        M.evaluate(gts, sizes, images, 4)


def test_shifted_boxes_pass_iou50_only(tmp_path):
    images, gts, sizes = _write_dataset(tmp_path)
    shifted = {k: [[b[0] + 0.15 * (b[2] - b[0]), b[1], b[2] + 0.15 * (b[2] - b[0]), b[3], b[4], b[5]] for b in v] for k, v in gts.items()}
    r = M.evaluate(shifted, sizes, images, 4)      # IoU = 0.85 / 1.15 = 0.74
    assert r["mAP50"] > 0.99 and 0.3 < r["mAP50_95"] < 0.7


def test_nms_and_yolov8_decode():
    pred = np.zeros((1, 4 + 4, 4), np.float32)
    pred[0, :4, 0] = [100, 100, 50, 50]
    pred[0, :4, 1] = [102, 100, 50, 50]     # duplicate of 0
    pred[0, :4, 2] = [300, 300, 40, 40]
    pred[0, :4, 3] = [500, 500, 40, 40]     # below threshold
    pred[0, 4:, 0], pred[0, 4:, 1], pred[0, 4:, 2], pred[0, 4:, 3] = [.9, 0, 0, 0], [.8, 0, 0, 0], [0, .7, 0, 0], [0, 0, 0, .0005]
    d = C.decode_fp32(pred, 4, 0.001, 0.7, 300)
    assert d.shape == (2, 6) and d[0, 4] == np.float32(.9) and set(d[:, 5]) == {0., 1.}
    np.testing.assert_allclose(d[0, :4], [75, 75, 125, 125])
    with pytest.raises(ValueError):
        C.decode_fp32(np.zeros((1, 300, 6), np.float32), 4, 0.25, 0.7, 300)


def test_coco_zero_shot_mapping():
    cfg = C.load_cfg()
    assert cfg["names"] == ["Recycle", "Waste-to-Energy (RDF)", "General", "Refused"]
    pred = np.zeros((1, 84, 3), np.float32)
    pred[0, 4 + 39, 0], pred[0, 4 + 40, 0] = 0.3, 0.6      # bottle, wine glass -> Recycle (max)
    pred[0, 4 + 43, 1] = 0.5                               # knife -> Waste-to-Energy
    pred[0, 4 + 67, 2], pred[0, 4 + 0, 2] = 0.4, 0.99      # cell phone -> Refused; person dropped
    out = C.collapse_coco_scores(pred, cfg)
    assert out.shape == (1, 8, 3)
    np.testing.assert_allclose(out[0, 4:, 0], [0.6, 0, 0, 0])
    np.testing.assert_allclose(out[0, 4:, 1], [0, 0.5, 0, 0])
    np.testing.assert_allclose(out[0, 4:, 2], [0, 0, 0, 0.4])
    assert out[0, 4 + 2].max() == 0                        # General has no COCO source


def test_trivial_baseline(tmp_path):
    images, _, sizes = _write_dataset(tmp_path, n=20)
    m = B.fit(images)
    rows = np.concatenate([np.loadtxt(C.label_path(p), ndmin=2) for p in images])
    np.testing.assert_allclose(m["box_xywh_norm"], rows[:, 1:].mean(0))
    assert m["class"] == np.bincount(rows[:, 0].astype(int)).argmax()
    preds = B.predict(m, sizes)
    assert all(len(v) == 1 and v[0][4] == 1.0 for v in preds.values())
    r = M.evaluate(preds, sizes, images, 4)
    assert 0.0 <= r["mAP50"] < 0.5


def test_hailo_nms_decode_and_letterbox_roundtrip():
    by_class = [np.zeros((0, 5)), np.array([[.1, .2, .3, .4, .8]]), np.zeros((0, 5)), np.zeros((0, 5))]
    d = C.decode_hailo_nms(by_class, 640, 300)
    np.testing.assert_allclose(d[0], [128, 64, 256, 192, .8, 1], rtol=1e-6)
    img = np.zeros((480, 1280, 3), np.uint8)
    lb, r, pad = C.letterbox(img, 640)
    assert lb.shape == (640, 640, 3) and r == 0.5 and pad == (0, 200)
    back = C.scale_back(np.array([[0, 200, 640, 440, .9, 0]], np.float32), r, pad, (1280, 480))
    np.testing.assert_allclose(back[0, :4], [0, 0, 1280, 480])


def test_protected_splits_need_final(tmp_path):
    cfg = C.load_cfg()
    cfg["paths"] = dict(cfg["paths"], results_dir=str(tmp_path))
    C.guard_split(cfg, "val", False, "t")                  # val is always allowed
    for s in ("test", "station"):
        with pytest.raises(SystemExit):
            C.guard_split(cfg, s, False, "t")
    C.guard_split(cfg, "test", True, "t")
    assert "test\tt" in (tmp_path / "final_reads.log").read_text()


def test_committed_split_and_mapping():
    """The committed lists partition the 1500 official images; no YOLO26 anywhere in the config."""
    cfg = C.load_cfg()
    sp = remap_labels.read_splits(cfg)
    allf = sp["train"] + sp["val"] + sp["test"]
    assert len(allf) == len(set(allf)) == 1500
    assert [len(sp[s]) for s in ("train", "val", "test")] == [1048, 227, 225]     # grouped split (review fix F1)
    assert all(v.get("arch", "yolov8n").startswith("yolov8") for v in cfg["runs"].values())
    srcs = [s for v in cfg["remap"]["mapping"].values() for s in v]
    assert len(srcs) == len(set(srcs)) and set(cfg["remap"]["mapping"]) == set(cfg["names"])


def test_split_is_deterministic_and_stratified():
    cats = [{"id": i, "name": n} for i, n in enumerate(["Drink can", "Paper cup", "Cigarette", "Battery"])]
    images = [{"id": i, "file_name": f"b/{i:04d}.jpg", "width": 10, "height": 10} for i in range(200)]
    anns = [{"image_id": i, "category_id": (3 if i < 8 else i % 3), "bbox": [1, 1, 5, 5]} for i in range(200)]
    ann = {"categories": cats, "images": images, "annotations": anns}
    cfg = {"names": ["Recycle", "Waste-to-Energy (RDF)", "General", "Refused"],
           "remap": {"mapping": {"Recycle": ["Drink can"], "Waste-to-Energy (RDF)": ["Paper cup"], "General": ["Cigarette"], "Refused": ["Battery"]}}}
    lut, rep = remap_labels.category_lut(ann, cfg)
    fr = {"train": .7, "val": .15, "test": .15}
    a, b = make_split.assign(ann, lut, cfg["names"], fr, 0), make_split.assign(ann, lut, cfg["names"], fr, 0)
    assert a == b and sum(len(v) for v in a.values()) == 200 and not set(a["val"]) & set(a["test"]) & set(a["train"])
    refused = {f"b/{i:04d}.jpg" for i in range(8)}
    assert refused & set(a["val"]) and refused & set(a["test"]) and refused & set(a["train"])
    assert make_split.assign(ann, lut, cfg["names"], fr, 1) != a


def test_mapping_name_check_reports_case_and_unknown():
    ann = {"categories": [{"id": 0, "name": "Food Can"}, {"id": 1, "name": "Shoe"}]}
    cfg = {"names": ["Recycle"], "remap": {"mapping": {"Recycle": ["Food can", "Nonexistent"]}}}
    lut, rep = remap_labels.category_lut(ann, cfg)
    assert lut == {0: 0} and rep["not_in_taco"] == ["Nonexistent"] and rep["dropped_categories"] == ["Shoe"]
    assert "Food Can" in rep["case_differences"][0]


def test_no_upload_session_spans_two_splits():
    """Review fix F1: whole upload sessions (splits/groups.json) sit in exactly one split."""
    cfg = C.load_cfg()
    sp = remap_labels.read_splits(cfg)
    groups = json.loads((C.repo_path(cfg["dataset"]["splits_dir"]) / "groups.json").read_text())
    where = {}
    for s, files in sp.items():
        for f in files:
            where.setdefault(groups[f], set()).add(s)
    assert len(groups) == 1500 and all(len(v) == 1 for v in where.values())


def test_every_taco_category_is_mapped_and_metal_flagged():
    """Review fix F3: all 60 TACO categories are mapped."""
    cfg = C.load_cfg()
    srcs = {s for v in cfg["remap"]["mapping"].values() for s in v}
    assert {"Aerosol", "Aluminium foil", "Scrap metal", "Glass cup", "Toilet tube", "Polypropylene bag", "Spread tub",
            "Tupperware", "Other plastic container", "Shoe"} <= srcs
    assert "Aerosol" in cfg["remap"]["mapping"]["Refused"] and len(srcs) == 60
    assert {"Metal bottle cap", "Metal lid"} <= set(cfg["remap"]["mapping"]["Waste-to-Energy (RDF)"])


def test_numpy_nms_candidate_cap_is_fast():
    """Review fix F5: 33,600 low-score candidates must not take seconds per image."""
    import time
    rng = np.random.default_rng(0)
    p = np.zeros((1, 8, 8400), np.float32)
    p[0, :2] = rng.uniform(0, 640, (2, 8400))
    p[0, 2:4] = rng.uniform(5, 60, (2, 8400))
    p[0, 4:] = rng.uniform(0, 0.05, (4, 8400))
    t0 = time.perf_counter()
    d = C.decode_fp32(p, 4, 0.001, 0.7, 300)
    assert len(d) == 300 and time.perf_counter() - t0 < 1.5


def test_second_final_read_is_refused(tmp_path, monkeypatch):
    """Review fix F6."""
    monkeypatch.delenv("ALLOW_REREAD", raising=False)
    cfg = C.load_cfg()
    cfg["paths"] = dict(cfg["paths"], results_dir=str(tmp_path))
    C.guard_split(cfg, "test", True, "t")
    with pytest.raises(SystemExit):
        C.guard_split(cfg, "test", True, "t")
