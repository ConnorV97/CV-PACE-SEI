"""Run the workbench plugin functions against the live twin with a stand-in context, before deploying them.
    <twin venv python> -I test_plugin.py [--twin-src <folder containing sem_twin/>]"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--twin-src")
a = ap.parse_args()
if not a.twin_src:
    base = Path(os.environ["APPDATA"]) / "Microscopy Hackathon 3" / "runtime"
    a.twin_src = str(sorted(base.glob("*/sem"), key=lambda p: p.stat().st_mtime)[-1])
sys.path.insert(0, a.twin_src)

from sem_twin.client import Dispatch                                    # noqa: E402


class FakeCtx:
    def __init__(self):
        self.m = Dispatch("CZ.EMApiCtrl.1")
        self.m.InitialiseRemoting()

    def check(self):
        pass

    def image(self, arr, title="", pixel_size=None, **kw):
        print("  [image] %s %s px=%s" % (title, getattr(arr, "shape", ""), "%.1f nm" % (pixel_size * 1e9) if pixel_size else "-"))


spec = importlib.util.spec_from_file_location("plug", HERE / "plugins" / "95_external_scans.py")
plug = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plug)
ctx = FakeCtx()
ok = True
for name, kw in (("spiral_scan", dict(reps=2)), ("lissajous_scan", dict(reps=2))):
    print(name)
    res = getattr(plug, name)(ctx, **kw)
    for k, v in res.items():
        print("  %-26s %s" % (k, ("%.3f" % v) if isinstance(v, float) else v))
    ok &= "PSNR vs reference (dB)" in res and res["coverage (cells hit)"] > 0.4
st = ctx.m.Get("DP_EXT_SCAN_CONTROL", 0)[1]
print("\nDP_EXT_SCAN_CONTROL after the runs: %s (want Off), frozen: %s" % (st, ctx.m.Get("DP_FROZEN", 0)[1]))
ok &= st == "Off"
print("PLUGIN TEST", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
