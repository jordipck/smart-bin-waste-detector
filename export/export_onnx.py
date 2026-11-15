"""Export best.pt -> ONNX (static 1x3x640x640). The same file is used by ONNX Runtime on the Pi and by the Hailo compiler.

    python -m export.export_onnx [--run all]      # all = deploy runs (+ the selected best run)
"""
import argparse
import json
import shutil

from eval.common import best_pt, deploy_runs, load_cfg, repo_path


def check(onnx_path, nc):
    import onnx

    model = onnx.load(str(onnx_path))
    dims = lambda v: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
    info = {"opset": next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx")),
            "inputs": {i.name: dims(i) for i in model.graph.input}, "outputs": {o.name: dims(o) for o in model.graph.output}}
    shapes = list(info["outputs"].values())
    if len(shapes) != 1 or shapes[0][1] != 4 + nc:
        raise SystemExit(f"[abort] {onnx_path.name}: expected one output (1, {4 + nc}, 8400), got {info['outputs']}")
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="all")
    a = ap.parse_args()
    cfg = load_cfg()
    import ultralytics
    from ultralytics import YOLO

    out_dir = repo_path(cfg["paths"]["onnx_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for tag in (deploy_runs(cfg) if a.run == "all" else [a.run]):
        pt = best_pt(cfg, tag)
        if not pt.exists():
            print(f"[pending] {tag}: {pt} not found")
            continue
        f = YOLO(str(pt)).export(format="onnx", imgsz=cfg["eval"]["imgsz"], opset=cfg["hailo"]["onnx_opset"],
                                 simplify=True, dynamic=False, half=False, batch=1)
        dst = out_dir / f"{tag}.onnx"
        shutil.copy2(f, dst)
        report[tag] = {"onnx": str(dst), "ultralytics": ultralytics.__version__, **check(dst, cfg["nc"])}
        print(f"[ok] {tag}: opset {report[tag]['opset']}, outputs {report[tag]['outputs']}")
    p = repo_path(cfg["paths"]["results_dir"]) / "onnx_export_info.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    p.write_text(json.dumps({**old, **report}, indent=2))


if __name__ == "__main__":
    main()
