import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_os.path.dirname(_HERE))
_XTPMS = _os.environ.get("XTPMS", _os.path.join(_REPO, "build", "xtpms"))
if _HERE not in _sys.path:
    _sys.path.insert(0, _HERE)
"""IWoP series render pipeline: weld(mod L) -> periodize(splitUnitCell) -> orient(solid->void) -> render."""
import os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vol2 import wrapped_volume
import weld2

PY = _sys.executable
XT = _os.environ.get("XTPMS", _os.path.join(_os.path.dirname(_os.path.dirname(_HERE)), "build", "xtpms"))


def load(p):
    v, f = [], []
    for l in open(p):
        if l.startswith("v "):
            v.append([float(x) for x in l.split()[1:4]])
        elif l.startswith("f "):
            f.append([int(t.split("/")[0]) - 1 for t in l.split()[1:4]])
    return np.array(v), np.array(f)


def weld_write(v, f, out):
    v = v % 2.0
    key = np.round(v, 6)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    f2 = inv[f]
    ok = (f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 0] != f2[:, 2])
    f2 = f2[ok]
    fs = np.sort(f2, axis=1)
    _, idx = np.unique(fs, axis=0, return_index=True)
    f2 = f2[np.sort(idx)]
    with open(out, "w") as fh:
        for q in uniq:
            fh.write("v %.6f %.6f %.6f\n" % tuple(q))
        for q in f2:
            fh.write("f %d %d %d\n" % (q[0] + 1, q[1] + 1, q[2] + 1))


def process(src, tag, outdir, want_positive, w=380):
    os.makedirs(outdir, exist_ok=True)
    fuse = os.path.join(outdir, "fused.obj")
    weld2.weld(src, fuse, 1e-5)
    per = os.path.join(outdir, "period.obj")
    r = subprocess.run([XT, "periodize", "-i", fuse, "-o", per, "--half-period", "1,1,1"],
                       capture_output=True, text=True)
    if "Saved" not in r.stdout:
        print(tag, "periodize FAIL", r.stdout[-200:], r.stderr[-300:])
        return None
    v, f = load(per)
    V = wrapped_volume(v, f)
    if (V > 0) != want_positive:
        f = f[:, ::-1]
    o2 = os.path.join(outdir, "render.obj")
    with open(o2, "w") as fh:
        for q in v:
            fh.write("v %.6f %.6f %.6f\n" % tuple(q))
        for q in f:
            fh.write("f %d %d %d\n" % (q[0] + 1, q[1] + 1, q[2] + 1))
    A = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()
    png = os.path.join(outdir, "render.png")
    subprocess.run([PY, _os.environ.get("SURFACE_RENDER", "/opt/data/tools/surface_render.py"), o2, "-o", png,
                    "--width", str(w), "--height", str(w), "--orange", "winding"],
                   capture_output=True)
    print(tag, "Vwrap %+.2f -> %s  area %.3f  nv %d nf %d" % (V, "flip" if (V > 0) != want_positive else "keep",
                                                              A, len(v), len(f)))
    return png


if __name__ == "__main__":
    which = sys.argv[1]
    tags = sys.argv[2:] or ["200", "350", "500", "650", "800"]
    for t in tags:
        fr = float(t) / 1000.0
        if which == "mcf":
            process("iwpmcf_%s/mcfvol_final.obj" % t, "iwpmcf_" + t, "iwpmcf_%s" % t, True)
        elif which == "pf":
            process("pf_iwp_%s/pf_cal.obj" % t, "iwppf_" + t, "pf_iwp_%s" % t, fr < 0.5)
