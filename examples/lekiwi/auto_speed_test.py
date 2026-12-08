"""Time one real Claude navigation decision per model on frames saved by an earlier auto_run (needs ANTHROPIC_API_KEY).
Usage: python examples/lekiwi/auto_speed_test.py [outputs/auto_run_xxx]"""
import glob, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import auto_pilot as ap

run = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.expanduser("~/fast/lerobot/outputs/auto_run_*")))[-1]
fronts = sorted(glob.glob(f"{run}/*_front.jpg"))[-3:]
for name, model in ap.MODELS.items():
    p = ap.AutoPilot(lambda l: None, print, 50556); p.model = model
    for f in fronts:
        w = f.replace("_front", "_wrist")
        p._frames = lambda f=f, w=w: [{"type": "text", "text": "FRONT camera now:"}, ap.img(f), {"type": "text", "text": "WRIST camera now:"}, ap.img(w)]
        spent, t0 = p.spent, time.monotonic()
        n = p._q([], "Goal: bring the robot into position in front of one of the objects on the mat outside the bins. "
                     "Pick ONE move. List in 'seen' every object and bin you can see, with its side.", ap.Nav)
        print(f"{name:6s} {time.monotonic() - t0:4.1f} s  ${p.spent - spent:.4f}  {os.path.basename(f)}: {n.target} {n.action} "
              f"seen={[(x.name, x.side) for x in n.seen]} — {n.reason}")
