"""HailoRT wrapper (Pi 5 + Hailo-8L). Uses the InferModel API (HailoRT >= 4.18).

YOLOv8 HEFs from the Model Zoo end in the Hailo NMS post-process (runs on the Pi CPU inside HailoRT):
one output, detections grouped by class. Score/IoU thresholds are set here at run time from
configs/benchmark.yaml so they equal the FP32 settings.
"""
from __future__ import annotations

import numpy as np

from .common import decode_hailo_nms, sh


class HailoEngine:
    def __init__(self, hef_path: str, cfg: dict, conf: float):
        from hailo_platform import FormatType, VDevice

        self.cfg, self.conf, self.size = cfg, conf, cfg["eval"]["imgsz"]
        self.vdevice = VDevice(VDevice.create_params())
        self.model = self.vdevice.create_infer_model(str(hef_path))
        self.model.set_batch_size(1)
        self.model.input().set_format_type(FormatType.UINT8)
        names = list(self.model.output_names)
        if len(names) != 1:
            raise SystemExit(f"Expected one NMS output (Model Zoo yolov8 HEF), got {names}. Was the HEF compiled with "
                             "hailo/compile_hef.py?")
        self.out_name, out, ev = names[0], self.model.output(), cfg["eval"]
        out.set_format_type(FormatType.FLOAT32)
        out.set_nms_score_threshold(float(conf))
        out.set_nms_iou_threshold(float(ev["iou_nms"]))
        out.set_nms_max_proposals_per_class(int(ev["max_det"]))
        self.shape = tuple(out.shape)
        self._ctx = self.model.configure()
        self.configured = self._ctx.__enter__()
        self.configured.activate()

    def infer(self, rgb_uint8: np.ndarray):
        b = self.configured.create_bindings(output_buffers={self.out_name: np.empty(self.shape, dtype=np.float32)})
        b.input().set_buffer(rgb_uint8)
        self.configured.run([b], 10_000)
        return b.output(self.out_name).get_buffer()

    def post(self, raw, conf: float) -> np.ndarray:
        """Threshold and NMS were already applied by HailoRT with self.conf; `conf` can only raise it."""
        n_classes = len(raw)
        if n_classes != self.cfg["nc"]:
            raise SystemExit(f"HEF reports {n_classes} classes, config has {self.cfg['nc']}: compile with --classes {self.cfg['nc']}.")
        d = decode_hailo_nms(raw, self.size, self.cfg["eval"]["max_det"])
        return d[d[:, 4] >= conf]

    def close(self):
        self.configured.deactivate()
        self._ctx.__exit__(None, None, None)
        self.vdevice.release()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def pi_environment() -> dict:
    """What the report must record about the device."""
    lnk = sh("sudo -n lspci -vv 2>/dev/null | grep -A40 -i hailo | grep -m1 'LnkSta:'") or sh(
        "lspci -vv 2>/dev/null | grep -A40 -i hailo | grep -m1 'LnkSta:'")
    gen = "Gen 3" if "8GT/s" in lnk else "Gen 2" if "5GT/s" in lnk else "unknown (run: sudo lspci -vv | grep LnkSta)"
    return {
        "hailort_cli": sh("hailortcli --version"),
        "hailort_python": sh("python3 -c 'import hailo_platform as h; print(h.__version__)'"),
        "fw_identify": sh("hailortcli fw-control identify"),
        "pcie_lnksta": lnk, "pcie_gen": gen,
        "os": sh("grep PRETTY_NAME /etc/os-release"), "kernel": sh("uname -r"),
        "pi_model": sh("tr -d '\\0' < /proc/device-tree/model"),
        "throttled_at_start": sh("vcgencmd get_throttled"),
    }
