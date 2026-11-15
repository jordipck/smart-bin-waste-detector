"""Choose, on VAL only, (a) the best fine-tuned run and (b) the confidence threshold used for
deployment timing and for the fixed-threshold precision/recall of every row (comparison 2).

    python -m eval.select_operating_point [--run <tag>]

Best run = highest val mAP@0.5 among the COCO-initialised trained runs with a PyTorch val result.
Threshold = the confidence that maximises mean F1 of that run on val.
Writes results/operating_point.json. Re-run the val predictions afterwards only if you want the
end-to-end timing at the new threshold (accuracy numbers do not depend on it).
"""
import argparse
import json

from .common import load_cfg, repo_path, run_file, split_images
from .metrics import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="force a run instead of picking the best by val mAP50")
    a = ap.parse_args()
    cfg = load_cfg()
    images, cands = split_images(cfg, "val"), {}
    for tag, spec in cfg["runs"].items():
        f = run_file(cfg, tag, "pytorch_fp32_x86", "val")
        if spec["kind"] == "train" and spec["init"] == "coco" and f.exists() and (a.run in (None, tag)):
            r = json.loads(f.read_text())
            cands[tag] = evaluate(r["predictions"], r["sizes"], images, cfg["nc"])
    if not cands:
        raise SystemExit("[pending] no fine-tuned run has a PyTorch val result yet.")
    best = max(cands, key=lambda t: cands[t]["mAP50"])
    out = {"run": best, "conf": round(cands[best]["best_conf"], 3), "chosen_on": "val",
           "rule": "best fine-tuned run by val mAP50; conf = argmax mean F1 on val",
           "val_mAP50": cands[best]["mAP50"], "candidates": {t: m["mAP50"] for t, m in cands.items()}}
    (repo_path(cfg["paths"]["results_dir"]) / "operating_point.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if not cfg["runs"][best].get("deploy"):
        print(f"[note] {best} is not one of the deploy runs: export and compile it too "
              f"(python -m export.export_onnx --run {best}; python -m hailo.compile_hef --run {best}).")


if __name__ == "__main__":
    main()
