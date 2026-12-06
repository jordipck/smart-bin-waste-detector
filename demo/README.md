# Live demo (Gradio, CPU, ONNX FP32)

A web page where you give the detector any photo and see the boxes, the station decision (which bin, or UNSURE),
the raw top detection and the inference time. Built for the 2102666 presentation: the audience names an item, you find a
photo of it, and the model runs on it live.

* Models: YOLOv8m seed 0 (the deployed model, default), YOLOv8s and YOLOv8n seed 0, chosen in a dropdown.
* Same ONNX files, letterbox, decoder, NMS and operating point as the evaluation code (`eval/common.py`, `results/operating_point.json`).
* Inputs: upload, webcam snapshot, paste from the clipboard, an image URL, or a text search on Wikimedia Commons. Six TACO
  validation photos are included as fallbacks (`demo/examples/`, rebuilt by `demo/make_examples.py`; never train or test photos).
* Threshold slider (UNSURE below it), default **0.912** (5-to-1 cost rule on val). One button jumps to **0.207** (best F1 on val).
  Moving the slider re-draws instantly without re-running the model.
* Decision rule in the app: look at the top-scoring box of the image. Score below the threshold: **UNSURE** (no lid opens).
  Top class Refused: **no lid opens**. Otherwise: **use that class's bin**. The panel always also shows the raw top
  detection, ignoring the threshold. This per-image rule is simpler than the per-item cost used to pick 0.912 on val.

## Start it (one command, prints a public link)

Python 3.10 or newer. The first start downloads the ONNX weights (135 MB, public `v0.1-progress` release) into `models/onnx/`.

**PCK's Mac Terminal** (the Mac has normal internet access, so the public link works there; this is the recommended way to present):

```bash
# 1. get the folder: unzip wastebin-demo.zip (it unpacks to a wastebin-demo folder; made by `bash demo/make_bundle.sh`) and open Terminal in it
cd ~/Downloads/wastebin-demo
python3 -m venv .venv && source .venv/bin/activate
pip install -r demo/requirements-demo.txt
python demo/app.py                  # prints  Running on public URL: https://xxxxxxxx.gradio.live
```

Open the `https://....gradio.live` link (or http://127.0.0.1:7860) in Chrome and screen-share that window in Zoom.
To use the camera, open the public https link, not the http one. Use `--no-share` for local only.

**Google Colab** (CPU runtime is enough; Colab can open the public link): open `demo/demo_colab.ipynb` in Colab, upload
`wastebin-demo.zip` in cell 1, run the three cells in order. Cell 3 prints the public link and keeps running.

**The dev box** (Linux, no GPU; already set up with a venv at `/workspace/trashbin/venv-demo`):

```bash
cd /workspace/trashbin/repo-v14 && source ../venv-demo/bin/activate
DEMO_ALLOW_FAKEIP=1 nohup python -u demo/app.py > ../demo-run/app.log 2>&1 &    # then: grep -i "public URL" ../demo-run/app.log
```

(`DEMO_ALLOW_FAKEIP=1` is only for the dev box, whose network proxy answers every DNS lookup with 198.18.x.x. Elsewhere leave it unset.)

Share links expire after about 72 h and stop when the process stops. To get a new one, stop the app (Ctrl+C, or
`pkill -f demo/app.py` on the box) and start it again. The old link stays dead, the new one is printed at start.

## Optional: Hailo-8L backend (Raspberry Pi 5 only)

```bash
# on the Pi 5, in the repo with models/hef/yolov8{n,s,m}_pre_s0.hef and HailoRT installed
python demo/app.py --backend hailo --host 0.0.0.0 --no-share     # open http://pi5v1.local:7860 from the Mac
```

This reuses `eval/hailo_engine.py` (the benchmark code), so it needs `hailo_platform`. It is **untested** in this build:
the dev box has no Hailo. The model forward time shown is HailoRT `run()` (includes Hailo's NMS), INT8. Treat it as a bonus,
not as the live-demo path.

## Honest limits (also printed in the app)

* A research prototype trained on 1,500 TACO photos (val mAP@0.5 about 0.24; Refused is near 0 AP). Web photos differ from TACO, so
  expect misses and confident mistakes. The fallback examples include one on purpose.
* At 0.912 the station says UNSURE for 89% of val images (10 wrong-bin items out of 653). At 0.207 it answers more often
  (UNSURE 53%) but 336 of 653 items go to a wrong bin. The slider shows that trade-off; it is not a bug.
* The decision uses only the top box; multi-item photos are not sorted item by item.
* Speed on this box: 4 CPU threads, YOLOv8m about 119 ms, YOLOv8s 51 ms, YOLOv8n 23 ms per 640 px forward pass (median of 40 val
  images). Not the Pi 5 (YOLOv8m ONNX CPU on the Pi 5 is about 1,073 ms; Hailo INT8 32.6 ms).
* Anyone with the public link can use the app, and it fetches URLs from the server side. URLs that resolve to private or
  local addresses are refused. Stop the app after the talk.
* Wikimedia Commons results have mixed licences; use them for the live demo only.

## Files

`app.py` the app. `make_examples.py` copies the six val examples. `make_screens.py` renders result PNGs with PIL to
`screens/`. `test_demo.py` unit checks (`python -m pytest demo/test_demo.py -q`). `make_bundle.sh` builds
`../wastebin-demo.zip` (no weights). `demo_colab.ipynb` the Colab notebook.
