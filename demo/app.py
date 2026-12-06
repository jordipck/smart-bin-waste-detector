"""Live demo for the 2102666 term project: waste detection (YOLOv8, TACO, 4 bin classes).

    python demo/app.py                    # starts the web app and prints a public https://...gradio.live link
    python demo/app.py --no-share         # local only: http://127.0.0.1:7860
    python demo/app.py --backend hailo    # optional, on the Pi 5 + Hailo-8L only (see demo/README.md)

Runs the same ONNX FP32 files, letterbox, decoder, NMS and operating point as the evaluation code (eval/common.py,
results/operating_point.json). Inputs: upload, webcam snapshot, image URL, or a Wikimedia Commons search.
Output: boxes, the station decision (top detection vs the threshold), the raw top detection, inference time.

Honest scope: this is a research prototype trained on 1,500 TACO photos. It is not a verified classifier and web
photos are outside its training distribution. It never reads the TACO test split.
"""
import argparse
import html
import ipaddress
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from eval.common import (decode_fp32, letterbox, load_cfg, scale_back, to_nchw_float, to_rgb_uint8)  # noqa: E402

RELEASE_ZIP = "https://github.com/jordipck/smart-bin-waste-detector/releases/download/v0.1-progress/models.zip"
MODELS = {"YOLOv8m (deployed, seed 0)": "yolov8m_pre_s0", "YOLOv8s (seed 0)": "yolov8s_pre_s0", "YOLOv8n (seed 0)": "yolov8n_pre_s0"}
DEFAULT_MODEL = "YOLOv8m (deployed, seed 0)"
FLOOR = 0.05                    # detections below this are never shown (the evaluation uses 0.001 for mAP only)
MAX_SIDE = 1280                 # TACO images are stored at this size (config dataset.taco.max_side)
UA = {"User-Agent": "wastebin-demo/1.0 (university course project; contact: project owner)"}
COLORS = {0: (30, 136, 229), 1: (251, 140, 0), 2: (117, 117, 117), 3: (216, 27, 96)}   # Recycle, WtE, General, Refused
BIN_TEXT = {0: "Recycle bin", 1: "Waste-to-Energy (RDF) bin", 2: "General bin", 3: "Refused: no lid opens"}

CFG = load_cfg()
NAMES = CFG["names"]
OP = json.loads((REPO / "results" / "operating_point.json").read_text()) if (REPO / "results" / "operating_point.json").exists() else {}
T_COST = float(OP.get("conf_5to1", 0.912))
T_F1 = float(OP.get("conf_f1", 0.207))
LOCK = threading.Lock()


# ----------------------------------------------------------------------------- backends
def fetch_weights(tags):
    onnx_dir = REPO / CFG["paths"]["onnx_dir"]
    if all((onnx_dir / f"{t}.onnx").exists() for t in tags):
        return
    z = REPO / "models" / "models_release.zip"
    z.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading ONNX weights from the v0.1-progress release (about 135 MB) ...", flush=True)
    urllib.request.urlretrieve(RELEASE_ZIP, z)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if n.startswith("models/onnx/") and n.endswith(".onnx"):
                (onnx_dir / Path(n).name).write_bytes(zf.read(n))
    print(f"[ok] ONNX files in {onnx_dir}", flush=True)


class OnnxBackend:
    name = "ONNX Runtime FP32 (CPU)"

    def __init__(self, threads: int):
        self.threads, self.sessions = threads, {}

    def available(self):
        d = REPO / CFG["paths"]["onnx_dir"]
        return [k for k, t in MODELS.items() if (d / f"{t}.onnx").exists()]

    def _session(self, tag):
        if tag not in self.sessions:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = self.threads
            s = ort.InferenceSession(str(REPO / CFG["paths"]["onnx_dir"] / f"{tag}.onnx"), so, providers=["CPUExecutionProvider"])
            x = np.zeros((1, 3, 640, 640), np.float32)
            s.run(None, {s.get_inputs()[0].name: x})           # warm-up so the first live image is not slow
            self.sessions[tag] = s
        return self.sessions[tag]

    def run(self, tag, lb_bgr):
        s = self._session(tag)
        x = to_nchw_float(lb_bgr)
        t = time.perf_counter()
        y = s.run(None, {s.get_inputs()[0].name: x})[0]
        ms = (time.perf_counter() - t) * 1e3
        return decode_fp32(y, CFG["nc"], FLOOR, CFG["eval"]["iou_nms"], CFG["eval"]["max_det"]), ms


class HailoBackend:
    """Pi 5 + Hailo-8L only. Uses eval.hailo_engine.HailoEngine (same code as the benchmark). Not testable off the Pi."""
    name = "HailoRT INT8 (Hailo-8L)"

    def __init__(self):
        self.tag, self.eng = None, None

    def available(self):
        d = REPO / CFG["paths"]["hef_dir"]
        return [k for k, t in MODELS.items() if (d / f"{t}.hef").exists()]

    def run(self, tag, lb_bgr):
        from eval.hailo_engine import HailoEngine

        if self.tag != tag:
            if self.eng:
                self.eng.close()
            self.eng = HailoEngine(REPO / CFG["paths"]["hef_dir"] / f"{tag}.hef", CFG, FLOOR)
            self.tag = tag
            self.eng.infer(to_rgb_uint8(lb_bgr))
        rgb = to_rgb_uint8(lb_bgr)
        t = time.perf_counter()
        raw = self.eng.infer(rgb)
        ms = (time.perf_counter() - t) * 1e3
        return self.eng.post(raw, FLOOR), ms


BACKEND = None


def detect(img_rgb: np.ndarray, label: str):
    """RGB uint8 (already <= MAX_SIDE) -> dict with detections in original pixels (x1,y1,x2,y2,score,cls) and timings."""
    import cv2

    tag = MODELS[label]
    t0 = time.perf_counter()
    h, w = img_rgb.shape[:2]
    lb, ratio, pad = letterbox(np.ascontiguousarray(img_rgb[:, :, ::-1]), CFG["eval"]["imgsz"])
    with LOCK:
        dets, ms_model = BACKEND.run(tag, lb)
    dets = scale_back(dets, ratio, pad, (w, h)) if len(dets) else dets
    dets = dets[dets[:, 4].argsort()[::-1]] if len(dets) else dets
    total = (time.perf_counter() - t0) * 1e3
    return {"dets": dets, "ms_model": ms_model, "ms_total": total, "model": label, "backend": BACKEND.name, "size": (w, h)}


# ----------------------------------------------------------------------------- decision + drawing
def decide(dets: np.ndarray, thr: float):
    """Station decision from the top-scoring detection: kind in {bin, norid, unsure}."""
    if len(dets) == 0:
        return "unsure", None, "No detection above 0.05."
    top = dets[0]
    c, s = int(top[5]), float(top[4])
    if s < thr:
        return "unsure", top, f"Top score {s:.3f} is below the threshold {thr:.3f}."
    if c == 3:
        return "norid", top, f"Top detection is Refused ({s:.3f} >= {thr:.3f}); the station opens no lid."
    return "bin", top, f"Top detection is {NAMES[c]} ({s:.3f} >= {thr:.3f})."


def _font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def draw(img_rgb: np.ndarray, dets: np.ndarray, thr: float, show_low: bool, max_low: int = 8) -> Image.Image:
    im = Image.fromarray(img_rgb).convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    scale = max(im.size) / 800
    lw, f = max(2, int(round(3 * scale))), _font(max(12, int(round(15 * scale))))
    above = dets[dets[:, 4] >= thr] if len(dets) else dets
    below = dets[dets[:, 4] < thr][:max_low] if (show_low and len(dets)) else []
    for group, solid in ((below, False), (above, True)):
        for x1, y1, x2, y2, s, c in group:
            col = COLORS[int(c)]
            w = lw if solid else max(1, lw // 2)
            d.rectangle([x1, y1, x2, y2], outline=col + ((255,) if solid else (150,)), width=w)
            txt = f"{NAMES[int(c)].split(' (')[0]} {s:.2f}" + ("" if solid else " (< t)")
            tb = d.textbbox((0, 0), txt, font=f)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty = y1 - th - 8 if y1 - th - 8 > 0 else y1 + 2
            tx = max(0, min(x1, im.width - tw - 8))
            d.rectangle([tx, ty, tx + tw + 8, ty + th + 8], fill=col + ((255,) if solid else (150,)))
            d.text((tx + 4, ty + 2 - tb[1]), txt, fill=(255, 255, 255), font=f)
    return im


def panel(res: dict, thr: float, gt: str) -> str:
    kind, top, why = decide(res["dets"], thr)
    e = html.escape
    if kind == "bin":
        c = int(top[5])
        col, head, sub = "rgb(%d,%d,%d)" % COLORS[c], "USE: " + BIN_TEXT[c], "The station would open this lid."
    elif kind == "norid":
        col, head, sub = "rgb(%d,%d,%d)" % COLORS[3], "REFUSED: no lid opens", "The item is not accepted in any of the three bins."
    else:
        col, head, sub = "#8e6c00", "UNSURE", "The station opens no lid and asks the user to use the manual picker."
    if top is not None:
        c = int(top[5])
        raw = (f"<b>{e(NAMES[c])}</b> with score <b>{top[4]:.3f}</b> "
               f"<span style='color:#666'>(box {int(top[0])},{int(top[1])} to {int(top[2])},{int(top[3])} px)</span>")
    else:
        raw = "nothing above 0.05"
    n_above = int((res["dets"][:, 4] >= thr).sum()) if len(res["dets"]) else 0
    ask_cost = ask_f1 = ""
    if OP:
        ask_cost = (f"At {T_COST:.3f} (5-to-1 cost rule on val): the station says UNSURE for {OP['ask_rate_image']*100:.0f}% of val images, "
                    f"{OP['wrong_bin']} wrong-bin items out of {OP['n_gt']}. ")
        if OP.get("at_f1"):
            a = OP["at_f1"]
            ask_f1 = (f"At {T_F1:.3f} (best F1): UNSURE for {a['ask_rate_image']*100:.0f}% of val images, "
                      f"but {a['wrong_bin']} wrong-bin items out of {OP['n_gt']}.")
    gt_line = f"<div style='margin-top:6px'>Ground truth of this example (TACO label): <b>{e(gt)}</b></div>" if gt else ""
    return f"""
<div style="border:3px solid {col};border-radius:12px;padding:14px 18px;background:#fafafa;color:#111">
  <div style="font-size:12px;letter-spacing:.08em;color:#555">STATION DECISION at threshold {thr:.3f}</div>
  <div style="font-size:30px;font-weight:700;color:{col};line-height:1.2">{e(head)}</div>
  <div style="font-size:15px;margin-top:2px">{e(sub)} {e(why)}</div>
  <hr style="margin:10px 0;border:0;border-top:1px solid #ddd">
  <div style="font-size:12px;letter-spacing:.08em;color:#555">RAW TOP DETECTION (ignores the threshold)</div>
  <div style="font-size:17px">{raw}</div>
  <div style="font-size:14px;margin-top:4px">{n_above} detection(s) at or above the threshold. Inference: <b>{res['ms_model']:.0f} ms</b> model only,
  {res['ms_total']:.0f} ms with letterbox and NMS ({e(res['model'])}, {e(res['backend'])}, image {res['size'][0]}x{res['size'][1]}).</div>
  {gt_line}
  <hr style="margin:10px 0;border:0;border-top:1px solid #ddd">
  <div style="font-size:13px;color:#444">{e(ask_cost)}{e(ask_f1)}</div>
  <div style="font-size:12px;color:#777;margin-top:6px">The decision uses only the top-scoring box of the image. Trained on 1,500 TACO photos
  (val mAP@0.5 about 0.24, Refused class near 0 AP), so web photos can fool it, and a high UNSURE rate is by design at the 5-to-1 threshold.
  This is a prototype, not a verified classifier.</div>
</div>"""


def table(dets: np.ndarray, thr: float, n: int = 12):
    rows = [[NAMES[int(c)], round(float(s), 3), "yes" if s >= thr else "no", f"{int(x1)},{int(y1)},{int(x2)},{int(y2)}"]
            for x1, y1, x2, y2, s, c in (dets[:n] if len(dets) else [])]
    return rows


# ----------------------------------------------------------------------------- image loading from the web
class FetchError(Exception):
    pass


def _check_host(host: str):
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        raise FetchError(f"Cannot resolve host '{host}'.")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if os.environ.get("DEMO_ALLOW_FAKEIP") == "1" and ip in ipaddress.ip_network("198.18.0.0/15"):
            continue                        # sandboxes whose DNS proxy answers 198.18.x.x for every host (the dev box); off by default
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise FetchError("Refusing to fetch from a private or local address.")


def _get(url: str, max_bytes=15_000_000):
    import requests

    for _ in range(6):
        p = urllib.parse.urlparse(url)
        if p.scheme not in ("http", "https") or not p.hostname:
            raise FetchError("Please give an http(s) URL.")
        _check_host(p.hostname)
        r = requests.get(url, headers=UA, timeout=12, stream=True, allow_redirects=False)
        if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("Location"):
            url = urllib.parse.urljoin(url, r.headers["Location"])
            continue
        if r.status_code != 200:
            raise FetchError(f"The server answered HTTP {r.status_code}.")
        buf, ctype = BytesIO(), r.headers.get("Content-Type", "").split(";")[0].strip().lower()
        for chunk in r.iter_content(65536):
            buf.write(chunk)
            if buf.tell() > max_bytes:
                raise FetchError("File is larger than 15 MB.")
        return buf.getvalue(), ctype, url
    raise FetchError("Too many redirects.")


def load_url(url: str) -> np.ndarray:
    url = (url or "").strip()
    if not url:
        raise FetchError("Paste an image URL first.")
    data, ctype, final = _get(url)
    if ctype.startswith("text/html"):                         # a web page, not an image: try its og:image preview
        m = re.search(r'<meta[^>]+(?:property|name)=["\']og:image["\'][^>]+content=["\']([^"\']+)', data.decode("utf-8", "ignore"), re.I) \
            or re.search(r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:image["\']', data.decode("utf-8", "ignore"), re.I)
        if not m:
            raise FetchError("That URL is a web page, not a direct image link, and it has no preview image. Right-click the photo and copy the image address.")
        data, ctype, final = _get(urllib.parse.urljoin(final, html.unescape(m.group(1))))
    try:
        im = Image.open(BytesIO(data))
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:  # noqa: BLE001
        raise FetchError(f"Could not decode an image (content type '{ctype or 'unknown'}').")
    return np.asarray(im)


def shrink(arr: np.ndarray) -> np.ndarray:
    im = Image.fromarray(arr).convert("RGB")
    if max(im.size) > MAX_SIDE:
        r = MAX_SIDE / max(im.size)
        im = im.resize((round(im.width * r), round(im.height * r)), Image.LANCZOS)
    return np.asarray(im)


def commons_search(q: str, n: int = 8):
    import requests

    q = (q or "").strip()
    if not q:
        raise FetchError("Type a description first, e.g. plastic bottle.")
    params = {"action": "query", "generator": "search", "gsrsearch": f"filetype:bitmap {q}", "gsrnamespace": 6, "gsrlimit": n,
              "prop": "imageinfo", "iiprop": "url|mime", "iiurlwidth": 900, "format": "json"}
    r = requests.get("https://commons.wikimedia.org/w/api.php", params=params, headers=UA, timeout=12)
    r.raise_for_status()
    pages = sorted(r.json().get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    out = []
    for p in pages:
        ii = (p.get("imageinfo") or [{}])[0]
        if ii.get("thumburl") and ii.get("mime", "").startswith("image/"):
            out.append((ii["thumburl"], p["title"].replace("File:", "")[:60]))
    return out


# ----------------------------------------------------------------------------- examples
def load_examples():
    f = HERE / "examples" / "examples.json"
    return json.loads(f.read_text()) if f.exists() else []


# ----------------------------------------------------------------------------- UI
def build_ui(default_model: str):
    import gradio as gr

    examples = load_examples()
    models = BACKEND.available()
    if not models:
        raise SystemExit("No model files found: ONNX files download automatically on first start; for --backend hailo copy the HEFs to models/hef/.")
    default_model = default_model if default_model in models else models[0]
    with gr.Blocks(title="Waste detector live demo") as ui:
        gr.HTML("<style>.gradio-container{max-width:1280px!important}</style>")
        gr.Markdown("## Smart trash can: waste detection live demo\nYOLOv8 fine-tuned on TACO, 4 bin classes: "
                    "**Recycle, Waste-to-Energy (RDF), General, Refused**. 2102666 Deep Learning Fundamentals, term project.")
        state, gt_state, found_urls = gr.State(None), gr.State(""), gr.State([])
        with gr.Row():
            with gr.Column(scale=5):
                img = gr.Image(label="Input image (upload, webcam, or paste)", type="numpy", format="png", sources=["upload", "webcam", "clipboard"], height=380)
                with gr.Row():
                    url = gr.Textbox(label="Image URL (direct link to a photo)", placeholder="https://.../photo.jpg", scale=5)
                    go_url = gr.Button("Load URL", scale=1)
                with gr.Row():
                    q = gr.Textbox(label="Or describe it: search Wikimedia Commons", placeholder="plastic bottle", scale=5)
                    go_q = gr.Button("Search", scale=1)
                found = gr.Gallery(label="Search results (click one to use it)", columns=4, height=150, visible=False, allow_preview=False)
                model = gr.Dropdown(models, value=default_model, label="Model")
                thr = gr.Slider(0.05, 0.99, value=T_COST, step=0.001, label="Station threshold (UNSURE below this score)")
                with gr.Row():
                    b_cost = gr.Button(f"Operating point {T_COST:.3f} (5-to-1 cost)", variant="primary")
                    b_f1 = gr.Button(f"F1 point {T_F1:.3f}")
                low = gr.Checkbox(value=True, label="Also draw boxes below the threshold (thin lines)")
                status = gr.Markdown("")
            with gr.Column(scale=6):
                out_img = gr.Image(label="Detections", type="pil", format="jpeg", interactive=False, height=420)
                out_panel = gr.HTML()
                out_tab = gr.Dataframe(headers=["class", "score", ">= threshold", "box x1,y1,x2,y2"], label="Detections (top 12, score >= 0.05)",
                                       interactive=False, wrap=True)
        if examples:
            gr.Markdown("#### Fallback examples (TACO validation photos, not used for training; 'GT' is the TACO label)")
            gal = gr.Gallery([(str(HERE / "examples" / e["file"]), f"{e['title']} | GT: {e['gt']}") for e in examples], columns=6, height=190,
                             allow_preview=False, label="Examples")

        def infer(a, m):
            if a is None:
                return None, gr.update(), "Waiting for an image."
            a = shrink(a)
            return detect(a, m) | {"img": a}, gr.update(), ""

        def render(s, t, lo, gt):
            if not s:
                return None, "<div style='color:#666;padding:20px'>Choose an image to start.</div>", []
            return draw(s["img"], s["dets"], t, lo), panel(s, t, gt), table(s["dets"], t)

        def on_user_image(a):
            return ""                                              # a new user image: forget the example's ground truth

        def do_url(u):
            try:
                return load_url(u), "", ""
            except FetchError as ex:
                return gr.update(), f"**Could not load the image:** {ex}", ""
            except Exception as ex:  # noqa: BLE001
                return gr.update(), f"**Could not load the image:** {type(ex).__name__}: {ex}", ""

        def do_search(text):
            try:
                res = commons_search(text)
            except Exception as ex:  # noqa: BLE001
                return gr.update(visible=False), [], f"**Search failed:** {ex}"
            if not res:
                return gr.update(visible=False), [], "No images found for that description."
            return (gr.update(value=[(u, c) for u, c in res], visible=True), [u for u, _ in res],
                    f"Found {len(res)} images on Wikimedia Commons (licences vary; for demo only).")

        def pick_found(urls, evt: gr.SelectData):
            try:
                return load_url(urls[evt.index]), ""
            except Exception as ex:  # noqa: BLE001
                return gr.update(), f"**Could not load the image:** {ex}"

        def pick_example(evt: gr.SelectData):
            e = examples[evt.index]
            return np.asarray(Image.open(HERE / "examples" / e["file"]).convert("RGB")), e["gt"]

        render_in, render_out = [state, thr, low, gt_state], [out_img, out_panel, out_tab]
        chain = dict(fn=infer, inputs=[img, model], outputs=[state, out_panel, status])
        img.change(**chain).then(render, render_in, render_out)
        model.change(**chain).then(render, render_in, render_out)
        img.input(on_user_image, img, gt_state)
        thr.change(render, render_in, render_out, show_progress="hidden")
        low.change(render, render_in, render_out, show_progress="hidden")
        b_cost.click(lambda: T_COST, None, thr)
        b_f1.click(lambda: T_F1, None, thr)
        go_url.click(do_url, url, [img, status, gt_state])
        url.submit(do_url, url, [img, status, gt_state])
        go_q.click(do_search, q, [found, found_urls, status])
        q.submit(do_search, q, [found, found_urls, status])
        found.select(pick_found, found_urls, [img, status])
        if examples:
            gal.select(pick_example, None, [img, gt_state])
    return ui


def main():
    global BACKEND
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["onnx", "hailo"], default="onnx")
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=list(MODELS), help="default model in the dropdown")
    ap.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 4), help="ONNX Runtime CPU threads (benchmark used 4)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to open it to your LAN")
    ap.add_argument("--no-share", action="store_true", help="do not create the public gradio.live link")
    a = ap.parse_args()
    if a.backend == "onnx":
        fetch_weights(list(MODELS.values()))
        BACKEND = OnnxBackend(a.threads)
    else:
        BACKEND = HailoBackend()
    ui = build_ui(a.model)
    BACKEND.run(MODELS[a.model], np.full((640, 640, 3), 114, np.uint8)) if a.backend == "onnx" else None   # load the default model now
    ui.queue(default_concurrency_limit=1).launch(share=not a.no_share, server_name=a.host, server_port=a.port, show_error=True)


if __name__ == "__main__":
    main()
