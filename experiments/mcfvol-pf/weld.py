"""Weld a periodic OG mesh whose vertices were wrapped mod L (duplicates on the box
faces) and drop degenerate / duplicate faces."""
import sys
import numpy as np


def main(src, dst, L=2.0, nd=6):
    v, f = [], []
    for l in open(src):
        if l.startswith("v "):
            v.append([float(x) for x in l.split()[1:4]])
        elif l.startswith("f "):
            f.append([int(t.split("/")[0]) - 1 for t in l.split()[1:4]])
    v = np.array(v) % L
    key = {}
    remap = np.zeros(len(v), dtype=int)
    nv = []
    for i, p in enumerate(v):
        k = (round(p[0], nd), round(p[1], nd), round(p[2], nd))
        if k not in key:
            key[k] = len(nv)
            nv.append(k)
        remap[i] = key[k]
    seen = set()
    faces = []
    for t in f:
        a, b, c = remap[t[0]], remap[t[1]], remap[t[2]]
        if a == b or b == c or a == c:
            continue
        k = tuple(sorted((a, b, c)))
        if k in seen:
            continue
        seen.add(k)
        faces.append((a, b, c))
    with open(dst, "w") as fh:
        for p in nv:
            fh.write("v %.6f %.6f %.6f\n" % p)
        for t in faces:
            fh.write("f %d %d %d\n" % (t[0] + 1, t[1] + 1, t[2] + 1))
    print("weld %s: %d/%d verts, %d/%d faces -> %s" % (src, len(nv), len(v), len(faces), len(f), dst))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
