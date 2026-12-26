import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_os.path.dirname(_HERE))
_XTPMS = _os.environ.get("XTPMS", _os.path.join(_REPO, "build", "xtpms"))
if _HERE not in _sys.path:
    _sys.path.insert(0, _HERE)
import subprocess, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from vol2 import true_volume

XTPMS = _os.environ.get("XTPMS", _os.path.join(_os.path.dirname(_os.path.dirname(_HERE)), "build", "xtpms"))
outdir = os.environ.get("SEED_DIR", os.path.join(os.getcwd(), "seeds"))
os.makedirs(outdir, exist_ok=True)

def expr(R):
    def P(a, b):
        return "sqrt((%s-pi)^2+(%s-pi)^2)-%.6f" % (a, b, R)
    Q = P("x", "z"); Rr = P("x", "y"); Pp = P("y", "z")
    m1 = "((" + Pp + "+" + Q + "-abs(" + Pp + "-" + Q + "))/2)"
    f = "((" + m1 + "+" + Rr + "-abs(" + m1 + "-" + Rr + "))/2)"
    return f

targets = {0.03: 0.3574, 0.06: 0.5287, 0.106: 0.7147, 0.20: 1.0214, 0.35: 1.4235, 0.50: 1.7787}
res = 90
for tag, R in targets.items():
    out = os.path.join(outdir, "seed_%03d.obj" % int(round(tag * 1000)))
    if not os.path.exists(out):
        cmd = [XTPMS, "sample", "-e", expr(R), "-r", str(res), "--half-period", "1,1,1", "-o", out]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(tag, R, r.returncode, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:])
    # periodic (merged) copy for volume measurement: use the split file as is
    nv = sum(1 for l in open(out) if l.startswith("v "))
    nf = sum(1 for l in open(out) if l.startswith("f "))
    print("  ", tag, "R=%.4f" % R, "nv", nv, "nf", nf)
