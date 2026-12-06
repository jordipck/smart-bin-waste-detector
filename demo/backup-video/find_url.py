# Probe candidate Commons photos with the app's own code (detect/decide), to pick an instructive URL for scene C.
import sys, os
os.environ["DEMO_ALLOW_FAKEIP"] = "1"
sys.path.insert(0, "/workspace/trashbin/repo-v14/demo")
import app
app.BACKEND = app.OnnxBackend(4)
for q in sys.argv[1:]:
    try:
        res = app.commons_search(q, 6)
    except Exception as e:
        print("search fail", q, e); continue
    for u, t in res:
        try:
            a = app.shrink(app.load_url(u)); r = app.detect(a, app.DEFAULT_MODEL)
        except Exception as e:
            print("  fail", u, e); continue
        for thr in (0.912, 0.207):
            k, top, why = app.decide(r["dets"], thr)
            print(f"{q!r} | {t} | {thr} {k} {why}")
        print("   ", u)
