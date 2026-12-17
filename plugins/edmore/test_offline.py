"""Offline checks of scanpatterns.py (no twin needed). Run with any Python that has numpy + scipy:
    python test_offline.py [path-to-twin-sem-folder]
If the twin's source folder is given (the folder containing sem_twin/), the voltage calibration is cross-checked
against the twin's own sem_twin.extscan."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scanpatterns as sp


def check(name, cond):
    print(("PASS  " if cond else "FAIL  ") + name)
    if not cond:
        check.failed += 1


check.failed = 0

R = 300.0
r, c = sp.spiral(5000, R, 40, "clv")
rad = np.hypot(r - sp.CENTRE[0], c - sp.CENTRE[1])
check("spiral starts at the centre", rad[0] < 1e-9)
check("spiral ends at radius R", abs(rad[-1] - R) < 1e-6)
check("spiral radius monotonic", np.all(np.diff(rad) >= -1e-9))
step = np.hypot(np.diff(r), np.diff(c))
check("CLV spiral: equal step length (+-3 %% beyond the first turn)", np.ptp(step[200:]) / step[200:].mean() < 0.03)
r2, c2 = sp.spiral(5000, R, 40, "cav")
step2 = np.hypot(np.diff(r2), np.diff(c2))
check("CAV spiral: step grows with radius", step2[-100:].mean() > 5 * step2[100:200].mean())
ri, ci = sp.spiral(5000, R, 40, "clv", inward=True)
check("inward spiral starts at the edge", abs(np.hypot(ri[0] - 384, ci[0] - 512) - R) < 1e-6)
rd, cd = sp.spiral(400000, R, 40, "clv")          # dense: unwrap needs < pi of angle per sample
raddense = np.hypot(rd - 384, cd - 512)
angle = np.unwrap(np.arctan2(rd - 384, cd - 512))
turn_r = raddense[np.argmin(np.abs(angle - 2 * math.pi * 10))]
check("turn pitch = R / turns (r after 10 turns = %.2f, want %.2f)" % (turn_r, 10 * R / 40), abs(turn_r - 10 * R / 40) < 0.5)

lr, lc = sp.lissajous(4000, R, 7, 9)
check("lissajous stays inside +-R", np.abs(lr - 384).max() <= R + 1e-9 and np.abs(lc - 512).max() <= R + 1e-9)
check("lissajous closes (last sample next to first)", np.hypot(lr[-1] - lr[0], lc[-1] - lc[0]) < 0.05 * R)
for bad in ((4, 6), (0, 3)):
    try:
        sp.lissajous(100, R, *bad)
        check("lissajous rejects fx,fy = %s" % (bad,), False)
    except ValueError:
        check("lissajous rejects fx,fy = %s" % (bad,), True)

try:
    sp.to_volts(*sp.spiral(100, 384, 5))
    check("radius 384 fits the +-8 V input", True)
except ValueError as e:
    check("radius 384 fits the +-8 V input (%s)" % e, False)
y, x = sp.px_to_volt(*sp.CENTRE)
row, col = sp.volt_to_px(y, x)
check("px_to_volt / volt_to_px round trip", abs(row - 384) < 1e-9 and abs(col - 512) < 1e-9)

# reconstruction: sample a smooth test image along each path and recover it
n = 128
yy, xx = np.mgrid[0:n, 0:n]
truth = 128 + 100 * np.sin(xx / 9.0) * np.cos(yy / 13.0)
def sample(rw, cl):
    gi, gj = sp._grid_index(rw, cl, R, n)
    from scipy.ndimage import map_coordinates
    return map_coordinates(truth, [gi, gj], order=1, mode="nearest")
mask = sp.disc_mask(n, 0.95)
rr, cc = sp.raster(n, R)
img, hit = sp.reconstruct(rr, cc, sample(rr, cc), R, n)
check("raster reconstruction is exact", np.allclose(img, truth, atol=1e-6) and hit.all())
sr, sc = sp.spiral(n * n, R, n / 2.0, "clv")
img, hit = sp.reconstruct(sr, sc, sample(sr, sc), R, n)
p = sp.psnr(img, truth, mask)
check("spiral reconstruction PSNR > 35 dB (%.1f)" % p, p > 35)
lr_, lc_ = sp.lissajous(n * n, R, 59, 61)
img, hit = sp.reconstruct(lr_, lc_, sample(lr_, lc_), R, n)
p = sp.psnr(img, truth, mask)
check("lissajous reconstruction PSNR > 30 dB (%.1f)" % p, p > 30)

if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
    from sem_twin import extscan as ex
    rows = np.array([0.0, 100.0, 384.0, 700.0]); cols = np.array([0.0, 300.0, 512.0, 1000.0])
    a = np.array(ex.px_to_volt(rows, cols)); b = np.array(sp.px_to_volt(rows, cols))
    check("calibration matches sem_twin.extscan", np.allclose(a, b))

print("\n%s" % ("all passed" if not check.failed else "%d FAILED" % check.failed))
sys.exit(1 if check.failed else 0)
