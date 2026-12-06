Backup demo video for 2102666 (Phurich Chuenchaikit, 6630261121)
=================================================================
Output: 2102666_backup_demo_6630261121.mp4  (1920x1080, 30 fps, H.264 yuv420p, +faststart, no audio, about 1:54)

How it is made
1. The real Gradio app (repo-v14/demo/app.py) must be running at http://127.0.0.1:7860:
     curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:7860      # expect 200
   if not:  cd /workspace/trashbin/repo-v14 && DEMO_ALLOW_FAKEIP=1 nohup /workspace/trashbin/venv-demo/bin/python -u demo/app.py > /workspace/trashbin/demo-run/app.log 2>&1 &
   (DEMO_ALLOW_FAKEIP=1 is needed on this box for the Load URL step; see demo/README.md.)
2. Record (about 100 s, needs internet for the Wikimedia photo in scene C):
     venv-video/bin/python record_demo.py
   Headless Chromium (Playwright, browser build chromium-1255 in ~/.cache/ms-playwright) drives the live page with real
   mouse clicks, wheel scrolling and typing, and captures it with the Chrome DevTools screencast (JPEG q95, 1320x930,
   device_scale_factor 1). Frames + real timestamps go to raw/frames/, scene marks and the app's panel text to raw/marks.json.
   The only thing added to the page is a drawn mouse pointer (headless Chrome draws none); it does not touch the app.
3. Compose:
     venv-video/bin/python make_video.py
   Title card, scenes A/B/C (frames shown at their real recorded timing, no retiming), closing card, 0.5 s crossfades.
   Page recording placed 1:1 (no scaling) above a 150 px caption strip, so captions never cover the app.
   Scene captions take their numbers (scores, decision, ms) from the app's own panel text in raw/marks.json, and
   make_video.py stops with an assertion if the live outputs differ from what the captions describe.
   Writes timeline.txt (scene times + caption text).
4. Check:
     ffprobe -v error -show_entries format=duration,size:stream=codec_type,codec_name,width,height,pix_fmt -of compact 2102666_backup_demo_6630261121.mp4
   frames/ holds stills extracted from the final MP4 for review.

Other files
  NUMBERS.txt   every number on screen and where it was verified
  find_url.py   helper used to pick the scene C photo (runs the app's own code on Wikimedia Commons search results)
  venv-video/   Python venv with playwright + pillow (pip install playwright pillow)
Scene C photo: https://commons.wikimedia.org/wiki/File:Littered_plastic_bottle.jpg (960 px thumbnail), for the demo only.
