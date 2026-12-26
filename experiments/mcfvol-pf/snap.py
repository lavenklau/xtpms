"""Snap seam boundary vertices of a split periodic mesh onto the box faces so the
mesh can be re-merged (the remesher moves them slightly outside the box)."""
import sys
from collections import Counter
import numpy as np


def load(p):
    v, f = [], []
    for l in open(p):
        if l.startswith("v "):
            v.append([float(x) for x in l.split()[1:4]])
        elif l.startswith("f "):
            f.append([int(t.split("/")[0]) - 1 for t in l.split()[1:4]])
    return np.array(v), f


def main(src, dst, L=2.0, tol=0.12):
    v, f = load(src)
    cnt = Counter()
    for tri in f:
        for k in range(3):
            a, b = tri[k], tri[(k + 1) % 3]
            cnt[(min(a, b), max(a, b))] += 1
    bd = [e for e, c in cnt.items() if c == 1]
    bv = sorted({i for e in bd for i in e})
    snapped = 0
    for i in bv:
        for ax in range(3):
            c = v[i, ax]
            if abs(c) < tol:
                v[i, ax] = 0.0
            elif abs(c - L) < tol:
                v[i, ax] = L
            else:
                continue
            snapped += 1
    with open(dst, "w") as fh:
        for p in v:
            fh.write("v %.8f %.8f %.8f\n" % (p[0], p[1], p[2]))
        for t in f:
            fh.write("f %d %d %d\n" % (t[0] + 1, t[1] + 1, t[2] + 1))
    print("boundary verts %d, snapped coords %d -> %s" % (len(bv), snapped, dst))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
