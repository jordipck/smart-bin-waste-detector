"""Lecture 14 additions: 5-to-1 cost, ask rates, per-class recall 95% CI.  python -m pytest tests -q"""
import csv
from pathlib import Path

import numpy as np
import pytest

from eval import lecture14_summary as L14
from eval import metrics as M


def _box(cls, x1, y1, x2, y2):
    return np.array([[cls, x1, y1, x2, y2]], np.float32)


def _det(x1, y1, x2, y2, score, cls):
    return np.array([[x1, y1, x2, y2, score, cls]], np.float32)


def test_cost_zero_on_perfect_match():
    g = _box(0, 0, 0, 10, 10)
    d = _det(0, 0, 10, 10, 0.9, 0)
    st = M.station_decisions(d, g, conf=0.5)
    assert st["tp"] == 1 and st["wrong_bin"] == 0 and st["fall_through"] == 0
    assert st["asked"] is False
    agg = M.aggregate_station_cost([st])
    assert agg["cost"] == 0 and agg["ask_rate_item"] == 0 and agg["ask_rate_image"] == 0


def test_no_detections_are_all_fall_through():
    g = np.array([[0, 0, 0, 10, 10], [1, 20, 20, 30, 30]], np.float32)
    st = M.station_decisions(np.zeros((0, 6), np.float32), g, conf=0.5)
    assert st["fall_through"] == 2 and st["wrong_bin"] == 0 and st["asked"] is True
    agg = M.aggregate_station_cost([st])
    assert agg["cost"] == 2 and agg["ask_rate_item"] == 1 and agg["ask_rate_image"] == 1


def test_wrong_class_lid_match_is_wrong_bin_not_fall_through():
    g = _box(0, 0, 0, 10, 10)
    d = _det(0, 0, 10, 10, 0.8, 1)   # Recycle GT, Waste-to-Energy prediction
    st = M.station_decisions(d, g, conf=0.5)
    assert st["wrong_bin"] == 1 and st["fall_through"] == 0 and st["asked"] is False
    assert M.aggregate_station_cost([st])["cost"] == 5


def test_unmatched_lid_fp_counts_as_wrong_bin():
    g = _box(0, 0, 0, 10, 10)
    d = np.concatenate([_det(0, 0, 10, 10, 0.9, 0), _det(50, 50, 60, 60, 0.7, 1)])
    st = M.station_decisions(d, g, conf=0.5)
    assert st["tp"] == 1 and st["wrong_bin"] == 1 and st["fall_through"] == 0
    assert M.aggregate_station_cost([st])["cost"] == 5


def test_unmatched_refused_fp_is_not_wrong_bin():
    g = _box(0, 0, 0, 10, 10)
    d = np.concatenate([_det(0, 0, 10, 10, 0.9, 0), _det(50, 50, 60, 60, 0.9, 3)])
    st = M.station_decisions(d, g, conf=0.5)
    assert st["tp"] == 1 and st["wrong_bin"] == 0 and st["refused_fp_ignored"] == 1
    assert st["fall_through"] == 0 and st["asked"] is False


def test_non_refused_gt_matched_to_refused_is_fall_through():
    g = _box(0, 0, 0, 10, 10)
    d = _det(0, 0, 10, 10, 0.9, 3)
    st = M.station_decisions(d, g, conf=0.5)
    assert st["fall_through"] == 1 and st["wrong_bin"] == 0 and st["asked"] is True
    assert M.aggregate_station_cost([st])["cost"] == 1


def test_refused_gt_matched_to_lid_is_wrong_bin():
    g = _box(3, 0, 0, 10, 10)
    d = _det(0, 0, 10, 10, 0.9, 0)
    st = M.station_decisions(d, g, conf=0.5)
    assert st["wrong_bin"] == 1 and st["fall_through"] == 0
    assert M.aggregate_station_cost([st])["cost"] == 5


def test_cost_is_five_wrong_plus_one_fall():
    # image A: one wrong bin; image B: two fall-throughs
    a = M.station_decisions(_det(0, 0, 10, 10, 0.9, 1), _box(0, 0, 0, 10, 10), 0.5)
    b = M.station_decisions(np.zeros((0, 6), np.float32),
                            np.array([[0, 0, 0, 10, 10], [1, 20, 20, 30, 30]], np.float32), 0.5)
    agg = M.aggregate_station_cost([a, b])
    assert a["wrong_bin"] == 1 and b["fall_through"] == 2
    assert agg["cost"] == 5 * 1 + 1 * 2
    assert agg["wrong_bin"] == 1 and agg["fall_through"] == 2


def test_ask_rate_item_vs_image():
    # Image A: two missed GTs (one image ask, two item fall-throughs). Image B: one correct GT.
    a = M.station_decisions(np.zeros((0, 6), np.float32),
                            np.array([[0, 0, 0, 10, 10], [1, 20, 20, 30, 30]], np.float32), 0.5)
    b = M.station_decisions(_det(0, 0, 10, 10, 0.9, 0), _box(0, 0, 0, 10, 10), 0.5)
    agg = M.aggregate_station_cost([a, b])
    assert agg["n_gt"] == 3 and agg["fall_through"] == 2
    assert agg["ask_rate_item"] == pytest.approx(2 / 3)
    assert agg["ask_rate_image"] == pytest.approx(1 / 2)
    assert agg["n_images_asked"] == 1


def test_detections_below_threshold_count_as_fall_through():
    g = _box(0, 0, 0, 10, 10)
    d = _det(0, 0, 10, 10, 0.2, 0)
    low = M.station_decisions(d, g, conf=0.5)
    high = M.station_decisions(d, g, conf=0.1)
    assert low["fall_through"] == 1 and low["n_det"] == 0 and low["asked"] is True
    assert high["tp"] == 1 and high["fall_through"] == 0


def test_sweep_picks_min_cost_then_fewer_wrong_then_higher_conf():
    # Correct det at 0.4, unmatched lid FP at 0.6:
    #   conf=0.5 -> FP kept, GT missed: cost = 5+1 = 6
    #   conf=0.3 -> both kept: cost = 5
    #   conf=0.7 -> both dropped: cost = 1  (best)
    g = _box(0, 0, 0, 10, 10)
    d = np.concatenate([_det(0, 0, 10, 10, 0.4, 0), _det(50, 50, 60, 60, 0.6, 1)])
    swept = M.sweep_5to1_threshold([(d, g)], confs=np.array([0.3, 0.5, 0.7]))
    assert swept["best"]["conf"] == 0.7
    assert swept["best"]["cost"] == 1
    assert swept["best"]["wrong_bin"] == 0 and swept["best"]["fall_through"] == 1
    # equal cost at two confs: higher conf wins
    g2 = _box(0, 0, 0, 10, 10)
    d2 = _det(0, 0, 10, 10, 0.9, 0)
    swept2 = M.sweep_5to1_threshold([(d2, g2)], confs=np.array([0.2, 0.8]))
    assert swept2["best"]["cost"] == 0 and swept2["best"]["conf"] == 0.8


def test_prf_at_threshold_counts(tmp_path):
    # One GT class 0, one TP at 0.9, one FP class 0, one missed class 1
    # Built through evaluate so we also check disk-optional gts=.
    images = [tmp_path / "im0.jpg"]
    images[0].write_bytes(b"")
    labels = tmp_path / "labels"
    # not used; we pass gts=
    preds = {"im0": [[0, 0, 10, 10, 0.9, 0], [50, 50, 60, 60, 0.8, 0]]}
    sizes = {"im0": [100, 100]}
    gts = {"im0": np.array([[0, 0, 0, 10, 10], [1, 20, 20, 30, 30]], np.float32)}
    r = M.evaluate(preds, sizes, images, 4, conf_fixed=0.5, gts=gts)
    assert r["per_class"][0]["tp"] == 1 and r["per_class"][0]["fp"] == 1 and r["per_class"][0]["fn"] == 0
    assert r["per_class"][0]["recall"] == pytest.approx(1.0)
    assert r["per_class"][0]["precision"] == pytest.approx(0.5)
    assert r["per_class"][1]["tp"] == 0 and r["per_class"][1]["fn"] == 1 and r["per_class"][1]["recall"] == 0
    assert r["station"]["fall_through"] == 1 and r["station"]["wrong_bin"] == 1


def test_per_class_recall_bootstrap_ci_contains_point_and_is_one_when_perfect(tmp_path):
    rng = np.random.default_rng(0)
    images, preds, sizes, gts = [], {}, {}, {}
    for i in range(20):
        p = tmp_path / f"im{i}.jpg"
        p.write_bytes(b"")
        images.append(p)
        # perfect class-0 box
        gts[p.stem] = np.array([[0, 0, 0, 10, 10]], np.float32)
        preds[p.stem] = [[0, 0, 10, 10, 0.9, 0]]
        sizes[p.stem] = [100, 100]
    r = M.evaluate(preds, sizes, images, 4, bootstrap=200, seed=0, conf_fixed=0.5, gts=gts)
    assert r["per_class"][0]["recall"] == pytest.approx(1.0)
    lo, hi = r["per_class"][0]["recall_ci95"]
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)
    assert r["mAP50_ci95"][0] <= r["mAP50"] <= r["mAP50_ci95"][1] + 1e-9
    assert r["station"]["ask_rate_item"] == 0 and r["ask_rate_item_ci95"] == [0.0, 0.0]

    # Mixed: half the images miss the box, so recall ~ 0.5 and CI should contain 0.5 and not be {0,1} only by chance.
    for i, p in enumerate(images):
        if i % 2:
            preds[p.stem] = []
    r2 = M.evaluate(preds, sizes, images, 4, bootstrap=400, seed=1, conf_fixed=0.5, gts=gts)
    rec = r2["per_class"][0]["recall"]
    assert rec == pytest.approx(0.5)
    lo, hi = r2["per_class"][0]["recall_ci95"]
    assert lo <= rec <= hi
    assert lo < 0.5 < hi
    assert r2["station"]["ask_rate_item"] == pytest.approx(0.5)
    alo, ahi = r2["ask_rate_item_ci95"]
    assert alo <= 0.5 <= ahi


def test_evaluate_gts_override_does_not_need_label_files(tmp_path):
    p = tmp_path / "im.jpg"
    p.write_bytes(b"")
    preds = {"im": [[0, 0, 10, 10, 0.9, 0]]}
    sizes = {"im": [20, 20]}
    gts = {"im": np.array([[0, 0, 0, 10, 10]], np.float32)}
    r = M.evaluate(preds, sizes, [p], 4, gts=gts)
    assert r["mAP50"] > 0.99 and r["n_gt"] == 1


def test_training_time_from_curves(tmp_path):
    # two runs, last `time` is cumulative seconds
    for name, last in (("yolov8n_pre_s0", 1231.78), ("yolov8s_pre_s0", 1486.24)):
        q = tmp_path / f"{name}_results.csv"
        with q.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["epoch", "time"])
            w.writeheader()
            w.writerow({"epoch": 1, "time": 20})
            w.writerow({"epoch": 2, "time": last})
    out = L14.training_time_from_curves(tmp_path)
    assert out["n_runs_measured"] == 2
    assert out["total_seconds"] == pytest.approx(1231.78 + 1486.24)
    assert out["total_hours"] == pytest.approx((1231.78 + 1486.24) / 3600)
    assert out["runs"]["yolov8n_pre_s0"]["status"] == "measured"
    missing = L14.training_time_from_curves(tmp_path / "nope")
    assert missing["total_hours"] is None and "not computed" in missing["note"]


def test_ci_overlap_helper():
    assert L14._ci_overlap([0.1, 0.2], [0.3, 0.4]) is False
    assert L14._ci_overlap([0.1, 0.3], [0.2, 0.4]) is True
    assert L14._ci_overlap(None, [0.1, 0.2]) is None


def test_lecture14_summary_refuses_test_split(monkeypatch):
    monkeypatch.setattr("sys.argv", ["lecture14_summary", "--split", "test"])
    with pytest.raises(SystemExit, match="val"):
        L14.main()
