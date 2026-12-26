"""Calibrate the phase-field mean-phi target so that the phi=0.5 isosurface encloses
the requested volume fraction (mean phi != sharp volume for a diffuse interface)."""
import subprocess, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from vol3 import true_volume

PY = sys.executable
seeds = {"030": (0.3574, 0.0282), "060": (0.5287, 0.0598), "106": (0.7147, 0.1052),
         "200": (1.0214, 0.2003), "350": (1.4235, 0.3521), "500": (1.7787, 0.4986)}

tag = sys.argv[1]
want, m0 = seeds[tag][1], None
R = seeds[tag][0]
out = "pf_%s/pf_cal.obj" % tag
m0 = float(sys.argv[2]) if len(sys.argv) > 2 else seeds[tag][1]
m = m0
for it in range(4):
    subprocess.run([PY, "pf.py", str(R), "%.5f" % m, out, "64", "30000"],
                   capture_output=True, text=True)
    V = true_volume(out)
    vs = V / 8.0
    print("%s it%d  mean_target %.4f -> Vsharp %.4f (want %.4f)  diff %+.4f"
          % (tag, it, m, vs, want, vs - want), flush=True)
    if abs(vs - want) < 0.004:
        break
    m = m + (want - vs)
print("FINAL %s mean %.5f Vsharp %.4f" % (tag, m, vs), flush=True)
