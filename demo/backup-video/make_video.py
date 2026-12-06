"""Compose the backup demo video from the raw recording made by record_demo.py.

    venv-video/bin/python make_video.py

Title card + scenes A, B, C (real screencast frames of the live app, timed by their real timestamps) + closing card.
Captions are burned into a dedicated 150 px strip under the page recording, so they never cover the app.
Caption numbers for the scenes are parsed from the app's own result panel text (raw/marks.json) and checked.
Output: 2102666_backup_demo_6630261121.mp4 (1920x1080, 30 fps, H.264 yuv420p, +faststart, no audio).
"""
import bisect
import json
import re
import subprocess
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "2102666_backup_demo_6630261121.mp4"
W, H, FPS = 1920, 1080, 30
PW, PH = 1320, 930                       # page recording, placed 1:1 (no scaling, so text stays crisp)
PX, PY = (W - PW) // 2, 0
STRIP_Y = PH                             # caption strip 930..1080 (150 px)
XFADE = 0.5
BG = (24, 27, 33)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

TITLE = "Transfer-Learning Object Detection of Waste Items for an Educational Guided-Sorting Station on Embedded Hardware"
NAME = "Phurich Chuenchaikit, 6630261121"
COURSE = "2102666 Deep Learning, 2026/1, Chulalongkorn University"


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def wrap_px(text, f, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if f.getlength(t) <= max_w:
            cur = t
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


# ----------------------------------------------------------------------------- recorded data
frames = json.loads((RAW / "frames.json").read_text())
marks = json.loads((RAW / "marks.json").read_text())
f_ts = [t for _, t in frames]
_cache = {}


def page_frame(ts):
    i = max(0, bisect.bisect_right(f_ts, ts) - 1)
    fn = frames[i][0]
    if fn not in _cache:
        _cache.clear()
        _cache[fn] = Image.open(RAW / "frames" / fn).convert("RGB")
    return _cache[fn]


def panel_fields(key):
    """Pull the decision, top detection and model-only inference time out of the panel text the app showed."""
    t = marks[key]
    lines = t.split("\n")
    m_top = re.search(r"^(.+?) with score ([0-9.]+) \(box", t, re.M)
    m_ms = re.search(r"Inference: (\d+) ms model only", t)
    m_thr = re.search(r"STATION DECISION at threshold ([0-9.]+)", t)
    return {"head": lines[1], "cls": m_top.group(1), "score": m_top.group(2), "ms": m_ms.group(1), "thr": m_thr.group(1), "text": t}


A = panel_fields("A_panel")
B0, B1, Bb = panel_fields("B_panel_0912"), panel_fields("B_panel_0207"), panel_fields("B_panel_back")
C0, C1, Cb = panel_fields("C_panel_0912"), panel_fields("C_panel_0207"), panel_fields("C_panel_back")
# The captions below describe these exact outputs; stop if the live app showed something else.
assert A["head"] == "USE: Waste-to-Energy (RDF) bin" and A["thr"] == "0.912" and "Ground truth of this example (TACO label): Waste-to-Energy x1" in A["text"], A
assert B0["head"] == "UNSURE" and B0["thr"] == "0.912" and B0["cls"] == "Recycle" and "Refused x1" in B0["text"], B0
assert B1["head"] == "USE: Recycle bin" and B1["thr"] == "0.207", B1
assert Bb["head"] == "UNSURE" and Bb["thr"] == "0.912", Bb
assert C0["head"] == "UNSURE" and C0["thr"] == "0.912" and C0["cls"] == "Recycle", C0
assert C1["head"] == "USE: Recycle bin" and C1["thr"] == "0.207", C1
assert Cb["head"] == "UNSURE" and Cb["thr"] == "0.912", Cb
assert "Ground truth" not in C0["text"]

# ----------------------------------------------------------------------------- scenes (source wall-clock ranges)
M = marks
SCENES = [
    dict(key="A", start=M["A_start"], end=M["A_end"], label=["Scene A", "A confident example at the operating point"], caps=[
        (M["A_start"], M["A_scroll_examples"] + 0.8,
         "This is the live demo app on this computer. Model YOLOv8m, threshold set to the 0.912 operating point."),
        (M["A_scroll_examples"] + 0.8, M["A_result"] + 0.6,
         "We pick a TACO validation photo from the app's fallback examples. It was not used for training."),
        (M["A_result"] + 0.6, M["A_result"] + 9.5,
         f"The app answers \"{A['head']}\". The top score {A['score']} is above the 0.912 threshold, so the lid would open."),
        (M["A_result"] + 9.5, M["A_end"],
         f"Live CPU inference on this computer took {A['ms']} ms (model only, printed by the app). "
         "The TACO label is Waste-to-Energy, so the answer is right."),
    ]),
    dict(key="B", start=M["B_start"], end=M["B_end"], label=["Scene B", "A Refused item and the threshold trade-off"], caps=[
        (M["B_start"], M["B_result_0912"] + 0.6,
         "Next, an aerosol can from the examples. Its TACO label is Refused, so no lid should open for it."),
        (M["B_result_0912"] + 0.6, M["B_click_f1"] - 0.6,
         f"At 0.912 the app says UNSURE. The top detection is {B0['cls']} at {B0['score']}, below the threshold, "
         "so no lid opens and the user is asked."),
        (M["B_click_f1"] - 0.6, M["B_result_0207"] + 0.6,
         "Now we click the F1 point button (0.207)."),
        (M["B_result_0207"] + 0.6, M["B_result_0207"] + 7.0,
         f"At 0.207 the same {B1['cls']} {B1['score']} detection passes, and the app says \"{B1['head']}\". "
         "That is a wrong bin for a Refused item."),
        (M["B_result_0207"] + 7.0, M["B_click_op"] - 0.3,
         "A wrong bin for a Refused item is the costly error. The station uses 0.912, the 5-to-1 cost minimum "
         "on validation, and asks instead of guessing."),
        (M["B_click_op"] - 0.3, M["B_end"],
         "Back at the 0.912 operating point, the app says UNSURE again."),
    ]),
    dict(key="C", start=M["C_start"], end=M["C_end"] - 1.0, label=["Scene C", "A web photo loaded from a URL"], caps=[
        (M["C_start"], M["C_click_load"] - 0.4,
         "A different input: the direct link to a Wikimedia Commons photo of a littered plastic bottle, "
         "pasted into the Image URL box."),
        (M["C_click_load"] - 0.4, M["C_result_0912"] + 0.6,
         "Load URL makes the app download the photo and run the model on it."),
        (M["C_result_0912"] + 0.6, M["C_click_f1"] - 0.6,
         f"At 0.912 the app says UNSURE. The top detection, {C0['cls']} at {C0['score']} on the bottle, is just below "
         f"the threshold. Model time {C0['ms']} ms on this CPU."),
        (M["C_click_f1"] - 0.6, M["C_click_op"] - 0.3,
         f"At the F1 point (0.207) the app would use the {C1['cls']} bin, the bin for plastic bottles "
         "in the project's class mapping."),
        (M["C_click_op"] - 0.3, M["C_end"],
         "Back at 0.912 the station asks the user. This web photo is not from TACO and has no ground-truth label."),
    ]),
]
TITLE_DUR, CLOSE_DUR = 6.5, 13.0

# ----------------------------------------------------------------------------- static images
CAP_FONT = font(36)


def caption_img(text):
    lines = wrap_px(text, CAP_FONT, 1760)
    assert len(lines) <= 2, (text, lines)
    im = Image.new("RGBA", (W, H - STRIP_Y), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    lh = 48
    y0 = (im.height - lh * len(lines)) // 2
    for i, ln in enumerate(lines):
        d.text(((W - CAP_FONT.getlength(ln)) / 2, y0 + i * lh), ln, font=CAP_FONT, fill=(255, 255, 255))
    return im


def scene_base(label):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, STRIP_Y, W, H], fill=(10, 11, 14))
    d.line([0, STRIP_Y, W, STRIP_Y], fill=(255, 140, 0), width=3)
    d.rectangle([PX - 2, PY, PX + PW + 1, PY + PH - 1], outline=(70, 74, 82), width=2)
    d.text((28, 34), label[0], font=font(30, True), fill=(255, 160, 40))
    y = 82
    for ln in wrap_px(label[1], font(26), 250):
        d.text((28, y), ln, font=font(26), fill=(235, 235, 235))
        y += 36
    y = PH - 150
    for ln in ["Screen recording of", "the live app at", "127.0.0.1:7860,", "real-time model output"]:
        d.text((28, y), ln, font=font(20), fill=(150, 155, 165))
        y += 28
    return im


def title_card():
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 14, H], fill=(255, 140, 0))
    f = font(62, True)
    y = 250
    for ln in wrap_px(TITLE, f, 1600):
        d.text((160, y), ln, font=f, fill=(255, 255, 255))
        y += 84
    y += 50
    d.text((160, y), NAME, font=font(40), fill=(235, 235, 235)); y += 62
    d.text((160, y), COURSE, font=font(36), fill=(200, 200, 205)); y += 100
    d.text((160, y), "Backup demo video (screen recording of the live app)", font=font(36, True), fill=(255, 160, 40))
    return im


def closing_card():
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 14, H], fill=(255, 140, 0))
    d.text((160, 120), "Key results", font=font(64, True), fill=(255, 255, 255))
    rows = [
        ("Validation mAP@0.5 (YOLOv8m)", "0.2443"),
        ("Locked test mAP@0.5 (YOLOv8m, Hailo INT8)", "0.2816"),
        ("Hailo-8L latency (YOLOv8m, Raspberry Pi 5)", "32.55 ms versus 1,072.96 ms on CPU ONNX"),
        ("Operating point", "0.912 (5-to-1 cost minimum on validation)"),
    ]
    y = 225
    for k, v in rows:
        d.text((160, y), k, font=font(30), fill=(185, 190, 200))
        d.text((160, y + 40), v, font=font(46, True), fill=(255, 255, 255))
        y += 128
    y += 20
    d.text((160, y), "The live demo runs this same app on the same model files.", font=font(40, True), fill=(255, 160, 40))
    y = H - 120
    d.text((160, y), TITLE, font=font(26), fill=(170, 175, 185))
    d.text((160, y + 38), f"{NAME}. {COURSE}", font=font(26), fill=(170, 175, 185))
    return im


# ----------------------------------------------------------------------------- timeline
segs = [dict(kind="card", dur=TITLE_DUR, img=title_card())]
for s in SCENES:
    s["base"] = scene_base(s["label"])
    s["cap_imgs"] = [(a - s["start"], b - s["start"], caption_img(t)) for a, b, t in s["caps"]]
    segs.append(dict(kind="scene", dur=s["end"] - s["start"], scene=s))
segs.append(dict(kind="card", dur=CLOSE_DUR, img=closing_card()))
t0 = 0.0
for i, g in enumerate(segs):
    g["t0"] = t0
    t0 += g["dur"] - (XFADE if i < len(segs) - 1 else 0)
TOTAL = t0


def render_seg(g, lt):
    if g["kind"] == "card":
        return g["img"]
    s = g["scene"]
    im = s["base"].copy()
    im.paste(page_frame(s["start"] + lt), (PX, PY))
    for a, b, cimg in s["cap_imgs"]:
        if a <= lt < b:
            alpha = max(0.0, min(1.0, (lt - a) / 0.25, (b - lt) / 0.25))
            if alpha < 1:
                cimg = cimg.copy()
                cimg.putalpha(cimg.getchannel("A").point(lambda v: int(v * alpha)))
            im.paste(cimg, (0, STRIP_Y), cimg)
    return im


def render(t):
    act = [g for g in segs if g["t0"] <= t < g["t0"] + g["dur"]]
    if len(act) == 1:
        img = render_seg(act[0], t - act[0]["t0"])
    else:
        a, b = act[0], act[1]
        k = (t - b["t0"]) / XFADE
        img = Image.blend(render_seg(a, t - a["t0"]), render_seg(b, t - b["t0"]), k)
    # fade in from black at the very start and out to black at the end
    k = min(1.0, t / 0.6, (TOTAL - t) / 0.8)
    if k < 1:
        img = Image.blend(Image.new("RGB", (W, H)), img, max(0.0, k))
    return img


def main():
    n = int(round(TOTAL * FPS))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-tune", "stillimage", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", "-r", str(FPS), str(OUT)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        p.stdin.write(render(i / FPS).tobytes())
    p.stdin.close()
    assert p.wait() == 0
    # timeline + captions for the summary
    lines = [f"total {TOTAL:.2f} s"]
    names = ["Title card"] + [f"Scene {s['key']}" for s in SCENES] + ["Closing card"]
    for nm, g in zip(names, segs):
        lines.append(f"{nm}: {g['t0']:.2f} to {g['t0'] + g['dur']:.2f} s")
        if g["kind"] == "scene":
            for a, b, t in g["scene"]["caps"]:
                lines.append(f"   [{g['t0'] + a - g['scene']['start']:.1f} to {g['t0'] + b - g['scene']['start']:.1f}] {t}")
    (HERE / "timeline.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
