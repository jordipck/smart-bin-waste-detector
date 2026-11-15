"""Step E (Pi 5): live end-to-end run with the camera, 5 minutes per model by default.

    python -m eval.pi_e2e_camera --run yolov8n_pre_s0 [--seconds 300]

Per frame: capture -> preprocess -> inference -> postprocess (threshold chosen on val, else deploy.conf).
A background thread logs CPU %, SoC temperature, clock and throttling once per second.
Output: results/runs/<run>__camera_e2e__live.json  (+ .csv with the 1 Hz system log)
"""
import argparse
import csv
import threading
import time

from .common import StageTimer, deploy_conf, host_info, letterbox, load_cfg, repo_path, run_file, scale_back, sh, to_rgb_uint8, write_run
from .hailo_engine import HailoEngine, pi_environment


class Camera:
    def __init__(self, c):
        self.kind = c["source"]
        if self.kind == "picamera2":
            from picamera2 import Picamera2

            self.cam = Picamera2()
            # Picamera2 "RGB888" delivers pixels in B,G,R order in memory, i.e. the OpenCV layout.
            self.cam.configure(self.cam.create_video_configuration(main={"size": (c["width"], c["height"]), "format": "RGB888"}))
            self.cam.start()
            time.sleep(2)
        else:
            import cv2

            self.cam = cv2.VideoCapture(c["usb_index"])
            self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, c["width"])
            self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, c["height"])

    def read(self):
        if self.kind == "picamera2":
            return self.cam.capture_array("main")
        ok, frame = self.cam.read()
        if not ok:
            raise RuntimeError("USB camera read failed")
        return frame

    def close(self):
        self.cam.stop() if self.kind == "picamera2" else self.cam.release()


def monitor(stop, rows):
    import psutil

    psutil.cpu_percent(None)
    t0 = time.time()
    while not stop.wait(1.0):
        rows.append({
            "t_s": round(time.time() - t0, 1),
            "cpu_percent": psutil.cpu_percent(None),
            "temp_c": sh("vcgencmd measure_temp").replace("temp=", "").replace("'C", ""),
            "arm_clock_hz": sh("vcgencmd measure_clock arm").split("=")[-1],
            "throttled": sh("vcgencmd get_throttled").split("=")[-1],
        })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seconds", type=float, default=None)
    a = ap.parse_args()
    cfg = load_cfg()
    hef = repo_path(cfg["paths"]["hef_dir"]) / f"{a.run}.hef"
    seconds = a.seconds or cfg["camera"]["duration_s"]
    size, conf = cfg["eval"]["imgsz"], deploy_conf(cfg)

    cam, timer, rows, stop = Camera(cfg["camera"]), StageTimer(), [], threading.Event()
    th = threading.Thread(target=monitor, args=(stop, rows), daemon=True)
    with HailoEngine(hef, cfg, conf) as eng:
        for _ in range(cfg["latency"]["warmup_runs"]):
            eng.infer(to_rgb_uint8(letterbox(cam.read(), size)[0]))
        th.start()
        end = time.time() + seconds
        while time.time() < end:
            t0 = time.perf_counter()
            frame = cam.read()
            t1 = time.perf_counter()
            lb, r, pad = letterbox(frame, size)
            x = to_rgb_uint8(lb)
            t2 = time.perf_counter()
            raw = eng.infer(x)
            t3 = time.perf_counter()
            scale_back(eng.post(raw, conf), r, pad, frame.shape[1::-1])
            t4 = time.perf_counter()
            for k, v in (("capture", t1 - t0), ("preprocess", t2 - t1), ("inference", t3 - t2), ("postprocess", t4 - t3)):
                timer.add(k, v)
    stop.set(), th.join(), cam.close()

    flags = {r["throttled"] for r in rows}
    temps = [float(r["temp_c"]) for r in rows if r["temp_c"].replace(".", "").isdigit()]
    out = run_file(cfg, a.run, "camera_e2e", "live")
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["t_s"])
        w.writeheader(), w.writerows(rows)
    write_run(out, {
        "run": a.run, "runtime_tag": "camera_e2e", "duration_s": seconds, "camera": cfg["camera"], "conf": conf,
        "e2e": timer.summary(),
        "system": {
            "cpu_percent_mean": sum(r["cpu_percent"] for r in rows) / max(len(rows), 1),
            "temp_c_max": max(temps) if temps else None, "temp_c_mean": sum(temps) / len(temps) if temps else None,
            "throttled_values_seen": sorted(flags),
            "throttling_occurred": any(f not in ("0x0", "") for f in flags),
            "log_csv": out.with_suffix(".csv").name,
        },
        "host": {**host_info(), **pi_environment()},
    })


if __name__ == "__main__":
    main()
