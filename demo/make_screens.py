"""Render demo outputs to PNG with PIL only (no browser): demo/screens/*.png.

    python demo/make_screens.py [--url IMAGE_URL]

Uses the same detect / draw / decide code as the app, so what you see is what the app computes
(the Gradio layout itself is not reproduced here).
"""
import argparse
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app  # noqa: E402

OUT = Path(__file__).resolve().parent / "screens"


def card(title, res, thr, im_pil, gt=""):
    kind, top, why = app.decide(res["dets"], thr)
    W = 1500
    im = im_pil.copy()
    im.thumbnail((860, 760))
    canvas = Image.new("RGB", (W, max(im.height + 120, 640)), "white")
    d = ImageDraw.Draw(canvas)
    d.text((24, 14), title, fill=(20, 20, 20), font=app._font(26))
    canvas.paste(im, (24, 70))
    x = 24 + im.width + 30
    col = {"bin": app.COLORS[int(top[5])] if top is not None else (0, 0, 0), "norid": app.COLORS[3], "unsure": (142, 108, 0)}[kind]
    head = {"bin": "USE: " + app.BIN_TEXT[int(top[5])] if top is not None else "", "norid": "REFUSED: no lid opens", "unsure": "UNSURE"}[kind]
    d.rounded_rectangle([x, 70, W - 24, 70 + 560], radius=14, outline=col, width=4)
    y = 88
    d.text((x + 18, y), f"STATION DECISION at threshold {thr:.3f}", fill=(90, 90, 90), font=app._font(16)); y += 28
    d.text((x + 18, y), head, fill=col, font=app._font(36)); y += 56
    for line in textwrap.wrap(why, 52):
        d.text((x + 18, y), line, fill=(20, 20, 20), font=app._font(19)); y += 26
    y += 12
    d.text((x + 18, y), "RAW TOP DETECTION (ignores the threshold)", fill=(90, 90, 90), font=app._font(16)); y += 28
    raw = f"{app.NAMES[int(top[5])]}, score {top[4]:.3f}" if top is not None else "nothing above 0.05"
    d.text((x + 18, y), raw, fill=(20, 20, 20), font=app._font(24)); y += 40
    n = int((res["dets"][:, 4] >= thr).sum()) if len(res["dets"]) else 0
    for line in textwrap.wrap(f"{n} detection(s) at or above the threshold. Inference {res['ms_model']:.0f} ms (model only), "
                              f"{res['ms_total']:.0f} ms with letterbox and NMS. {res['model']}, {res['backend']}.", 56):
        d.text((x + 18, y), line, fill=(40, 40, 40), font=app._font(17)); y += 24
    if gt:
        y += 8
        d.text((x + 18, y), f"Ground truth of this example (TACO label): {gt}", fill=(20, 20, 20), font=app._font(18)); y += 30
    y += 10
    for line in textwrap.wrap(f"At {app.T_COST:.3f}: UNSURE for {app.OP['ask_rate_image']*100:.0f}% of val images, {app.OP['wrong_bin']} wrong-bin "
                              f"items of {app.OP['n_gt']}. At {app.T_F1:.3f}: UNSURE for {app.OP['at_f1']['ask_rate_image']*100:.0f}%, "
                              f"{app.OP['at_f1']['wrong_bin']} wrong-bin items.", 60):
        d.text((x + 18, y), line, fill=(80, 80, 80), font=app._font(16)); y += 22
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    app.fetch_weights(list(app.MODELS.values()))
    app.BACKEND = app.OnnxBackend(a.threads)
    OUT.mkdir(exist_ok=True)
    ex = {e["file"]: e for e in app.load_examples()}
    label = app.DEFAULT_MODEL

    def run(arr):
        arr = app.shrink(arr)
        app.detect(arr, label)                       # warm
        return arr, app.detect(arr, label)

    # 1 a confident, correct example at the operating point
    e = ex["batch_1_000105.JPG"]
    arr, res = run(np.asarray(Image.open(Path(__file__).parent / "examples" / e["file"]).convert("RGB")))
    card("1  Example (TACO val photo): confident and right at the operating point", res, app.T_COST,
         app.draw(arr, res["dets"], app.T_COST, True), e["gt"]).save(OUT / "01_confident_right_0.912.png")
    # 2 the threshold trade-off on a Refused item
    e = ex["batch_1_000055.jpg"]
    arr, res = run(np.asarray(Image.open(Path(__file__).parent / "examples" / e["file"]).convert("RGB")))
    for thr, name in ((app.T_COST, "0.912"), (app.T_F1, "0.207")):
        card(f"2  Same photo, threshold {name}: a Refused item (trade-off)", res, thr, app.draw(arr, res["dets"], thr, True),
             e["gt"]).save(OUT / f"02_refused_item_{name}.png")
    # 3 a photo fetched from a URL
    if a.url:
        arr, res = run(app.load_url(a.url))
        card("3  Photo fetched from a URL (not from TACO)", res, app.T_COST, app.draw(arr, res["dets"], app.T_COST, True)).save(OUT / "03_url_photo_0.912.png")
        card("3  Same URL photo at the F1 point", res, app.T_F1, app.draw(arr, res["dets"], app.T_F1, True)).save(OUT / "03_url_photo_0.207.png")


if __name__ == "__main__":
    main()
