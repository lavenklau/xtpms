"""Re-split a fused periodic mesh for rendering: triangles whose vertices were wrapped
mod L (giving huge stretched edges across the cell) are unwrapped per face, which
splits the mesh at the box boundary again (duplicated vertices on the seam)."""
import sys
import numpy as np


def load(p):
    v, f = [], []
    for l in open(p):
        if l.startswith("v "):
            v.append([float(x) for x in l.split()[1:4]])
        elif l.startswith("f "):
            f.append([int(t.split("/")[0]) - 1 for t in l.split()[1:4]])
    return np.array(v), f


def main(src, dst, L=2.0):
    v, f = load(src)
    verts = {}
    out = []
    for t in f:
        p = v[list(t)].copy()
        for k in (1, 2):
            d = p[k] - p[0]
            p[k] -= L * np.round(d / L)
        idx = []
        for q in p:
            key = tuple(np.round(q, 6))
            if key not in verts:
                verts[key] = len(verts)
            idx.append(verts[key])
        out.append(idx)
    with open(dst, "w") as fh:
        for k in verts:
            fh.write("v %.6f %.6f %.6f\n" % k)
        for t in out:
            fh.write("f %d %d %d\n" % (t[0] + 1, t[1] + 1, t[2] + 1))
    print("split %s -> %s: %d v %d f" % (src, dst, len(verts), len(out)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
