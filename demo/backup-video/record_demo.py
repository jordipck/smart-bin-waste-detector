"""Record the live Gradio demo (http://127.0.0.1:7860) with Playwright + Chrome DevTools screencast.

    venv-video/bin/python record_demo.py

Drives the real page with real mouse clicks, wheel scrolls and typing. Every detection, score and
latency on screen is produced by the running app (demo/app.py) during this recording.
Output (raw/):
  frames/NNNNNN.jpg   screencast frames exactly as Chrome rendered them (1320x930, device_scale_factor 1)
  frames.json         [[file, wall-clock timestamp], ...]
  marks.json          named wall-clock timestamps of the scene events + the panel text read from the DOM
The only page addition is a cosmetic mouse-pointer overlay (pointer-events: none), because headless
Chrome does not draw a cursor. It does not touch any app element or output.
"""
import base64
import glob
import json
import shutil
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
URL = "http://127.0.0.1:7860"
VW, VH = 1320, 930
PHOTO_URL = "https://thumb.wikimedia.org/wikipedia/commons/thumb/f/f0/Littered_plastic_bottle.jpg/960px-Littered_plastic_bottle.jpg"
EXE = (glob.glob("/home/box/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome") or [None])[0]

CURSOR_JS = r"""
window.addEventListener('DOMContentLoaded', () => {
  const c = document.createElement('div');
  c.id = '__rec_cursor';
  c.innerHTML = '<svg width="26" height="34" viewBox="0 0 26 34"><path d="M2 2 L2 27 L8.5 21 L13 31 L17 29 L12.6 19.5 L21 19.5 Z" fill="#111" stroke="#fff" stroke-width="2" stroke-linejoin="round"/></svg>';
  Object.assign(c.style, {position:'fixed', left:'-50px', top:'-50px', zIndex:2147483647, pointerEvents:'none', width:'26px', height:'34px'});
  document.body.appendChild(c);
  document.addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
  document.addEventListener('mousedown', e => {
    const r = document.createElement('div');
    Object.assign(r.style, {position:'fixed', left:(e.clientX-22)+'px', top:(e.clientY-22)+'px', width:'44px', height:'44px',
      borderRadius:'50%', border:'3px solid rgba(255,120,0,0.9)', zIndex:2147483646, pointerEvents:'none',
      transition:'transform 0.5s ease-out, opacity 0.5s ease-out', transform:'scale(0.3)', opacity:'1'});
    document.body.appendChild(r);
    requestAnimationFrame(() => { r.style.transform = 'scale(1.3)'; r.style.opacity = '0'; });
    setTimeout(() => r.remove(), 700);
  }, true);
});
"""


def main():
    if RAW.exists():
        shutil.rmtree(RAW)
    (RAW / "frames").mkdir(parents=True)
    frames, marks = [], {}

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=EXE)
        ctx = browser.new_context(viewport={"width": VW, "height": VH}, device_scale_factor=1)
        ctx.add_init_script(CURSOR_JS)
        page = ctx.new_page()
        page.goto(URL)
        page.wait_for_selector("text=Smart trash can")
        page.wait_for_timeout(2500)

        cdp = ctx.new_cdp_session(page)

        def on_frame(ev):
            fn = f"{len(frames):06d}.jpg"
            (RAW / "frames" / fn).write_bytes(base64.b64decode(ev["data"]))
            frames.append([fn, ev["metadata"]["timestamp"]])
            cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})

        cdp.on("Page.screencastFrame", on_frame)
        cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 95, "maxWidth": VW, "maxHeight": VH, "everyNthFrame": 1})

        mouse = {"x": VW * 0.55, "y": VH * 0.5}

        def mark(name):
            marks[name] = time.time()

        def wait(ms):
            page.wait_for_timeout(ms)

        def move_to(loc, steps=30):
            loc.scroll_into_view_if_needed()
            b = loc.bounding_box()
            x, y = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
            page.mouse.move(x, y, steps=steps)
            mouse.update(x=x, y=y)
            return x, y

        def click(loc, pause=350):
            move_to(loc)
            wait(pause)
            page.mouse.click(mouse["x"], mouse["y"])

        def scroll_to(y_target, step=60):
            """Real wheel scrolling (small steps) until window.scrollY reaches y_target (clamped to the page)."""
            page.mouse.move(mouse["x"], mouse["y"])
            y_target = max(0, min(y_target, page.evaluate("document.documentElement.scrollHeight - window.innerHeight")))
            stalls = 0
            for _ in range(400):
                cur = page.evaluate("window.scrollY")
                d = y_target - cur
                if abs(d) < 3:
                    break
                page.mouse.wheel(0, max(-step, min(step, d)))
                wait(25)
                stalls = stalls + 1 if page.evaluate("window.scrollY") == cur else 0
                if stalls > 12:
                    break
            wait(300)
            return page.evaluate("window.scrollY")

        panel = page.locator("div:has(> div:text-matches('STATION DECISION'))").first

        def panel_text():
            return panel.inner_text() if panel.count() else ""

        def wait_panel(must_contain, prev=None, timeout=30000):
            t0 = time.time()
            while time.time() - t0 < timeout / 1000:
                t = panel_text()
                if all(m in t for m in must_contain) and (prev is None or t != prev):
                    return t
                wait(50)
            raise RuntimeError(f"panel never showed {must_contain}: {panel_text()!r}")

        thumbs = page.locator(".thumbnail-item")
        f1_btn = page.get_by_role("button", name="F1 point 0.207")
        op_btn = page.get_by_role("button", name="Operating point 0.912 (5-to-1 cost)")
        url_box = page.get_by_label("Image URL (direct link to a photo)")
        load_btn = page.get_by_role("button", name="Load URL")
        RESULT_Y = 125          # scroll position that shows the input, the detection image and the full panel

        # ------------------------------------------------------------------ scene A
        wait(600)
        mark("A_start")
        page.mouse.move(mouse["x"], mouse["y"])
        wait(3500)
        mark("A_scroll_examples")
        scroll_to(10**6)
        move_to(thumbs.nth(1), steps=35)
        wait(3200)
        mark("A_click")
        page.mouse.click(mouse["x"], mouse["y"])
        wait(400)
        marks["A_scrollY"] = scroll_to(RESULT_Y)
        marks["A_panel"] = wait_panel(["threshold 0.912", "Waste-to-Energy x1", "Inference"])
        mark("A_result")
        page.mouse.move(VW - 30, VH - 30, steps=25)
        wait(17000)
        mark("A_end")

        # ------------------------------------------------------------------ scene B
        mark("B_start")
        prev = panel_text()
        scroll_to(10**6)
        move_to(thumbs.nth(5), steps=35)
        wait(1000)
        mark("B_click")
        page.mouse.click(mouse["x"], mouse["y"])
        wait(400)
        marks["B_scrollY"] = scroll_to(RESULT_Y)
        marks["B_panel_0912"] = wait_panel(["threshold 0.912", "Refused x1", "UNSURE"], prev)
        mark("B_result_0912")
        page.mouse.move(VW * 0.45, VH * 0.45, steps=20)
        wait(11500)
        mark("B_click_f1")
        prev = panel_text()
        click(f1_btn, pause=700)
        marks["B_panel_0207"] = wait_panel(["threshold 0.207", "Refused x1"], prev)
        mark("B_result_0207")
        wait(14500)
        mark("B_click_op")
        prev = panel_text()
        click(op_btn, pause=700)
        marks["B_panel_back"] = wait_panel(["threshold 0.912", "UNSURE"], prev)
        mark("B_result_back")
        wait(5000)
        mark("B_end")

        # ------------------------------------------------------------------ scene C
        mark("C_start")
        prev = panel_text()
        click(url_box, pause=400)
        mark("C_typing")
        page.keyboard.type(PHOTO_URL, delay=12)
        wait(2000)
        mark("C_click_load")
        click(load_btn, pause=500)
        marks["C_panel_0912"] = wait_panel(["threshold 0.912", "Inference"], prev, timeout=60000)
        mark("C_result_0912")
        page.mouse.move(VW * 0.45, VH * 0.45, steps=20)
        wait(10000)
        mark("C_click_f1")
        prev = panel_text()
        click(f1_btn, pause=600)
        marks["C_panel_0207"] = wait_panel(["threshold 0.207"], prev)
        mark("C_result_0207")
        wait(10000)
        mark("C_click_op")
        prev = panel_text()
        click(op_btn, pause=600)
        marks["C_panel_back"] = wait_panel(["threshold 0.912"], prev)
        mark("C_result_back")
        wait(4000)
        mark("C_end")

        cdp.send("Page.stopScreencast")
        wait(300)
        browser.close()

    (RAW / "frames.json").write_text(json.dumps(frames))
    (RAW / "marks.json").write_text(json.dumps(marks, indent=1))
    print(f"{len(frames)} frames, {frames[-1][1] - frames[0][1]:.1f} s")
    for k, v in marks.items():
        print(k, (v - frames[0][1]) if isinstance(v, float) else repr(v))


if __name__ == "__main__":
    main()
