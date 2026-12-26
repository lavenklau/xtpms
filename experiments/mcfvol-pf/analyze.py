import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_os.path.dirname(_HERE))
_XTPMS = _os.environ.get("XTPMS", _os.path.join(_REPO, "build", "xtpms"))
if _HERE not in _sys.path:
    _sys.path.insert(0, _HERE)
import os
import subprocess, sys, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vol3 import load, true_volume

XTPMS = _os.environ.get("XTPMS", _os.path.join(_os.path.dirname(_os.path.dirname(_HERE)), "build", "xtpms"))
tags = ["030", "060", "106", "200", "350", "500"]


def stats(path, hp="1,1,1"):
    v, f = load(path)
    E = len(set(tuple(sorted((t[k], t[(k + 1) % 3]))) for t in f for k in range(3)))
    chi = len(v) - E + len(f)
    area = sum(0.5 * np.linalg.norm(np.cross(v[t[1]] - v[t[0]], v[t[2]] - v[t[0]])) for t in f)
    V = true_volume(path)
    out = subprocess.run([XTPMS, "compute", "-i", path, "--half-period", hp],
                         capture_output=True, text=True).stdout
    m = re.search(r"APAC = ([-\d.e+]+)", out)
    kap = float(m.group(1)) if m else float("nan")
    return dict(nv=len(v), nf=len(f), genus=(2 - chi) / 2.0, area=area, V=V, phi=V / 8.0,
                kA=kap)


if __name__ == "__main__":
    print("%-4s %-6s %6s %7s %4s %9s %8s %9s" % ("tag", "method", "nv", "nf", "g", "area", "frac", "kA"))
    for t in tags:
        for meth, p in (("mcf", "mcf_%s/mcfvol_fused.obj" % t), ("pf", "pf_%s/pf_cal.obj" % t)):
            try:
                s = stats(p)
                print("%-4s %-6s %6d %7d %4.0f %9.4f %8.4f %9.5f"
                      % (t, meth, s["nv"], s["nf"], s["genus"], s["area"], s["phi"], s["kA"]))
            except Exception as e:
                print(t, meth, "ERR", e)
