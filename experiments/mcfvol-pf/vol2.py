"""True enclosed volume of a (split) periodic mesh: V = |V_wrap| + (2/3) sum_i A_i.

A_i = area of the solid cross-section on face x_i = 0, obtained from the seam
boundary half-edges that lie near that face (the seam curve appears twice, once
near 0 and once near L, with opposite orientation).
"""
import sys
from collections import Counter, defaultdict

import numpy as np


def load(p):
    v, f = [], []
    for l in open(p):
        if l.startswith("v "):
            v.append([float(x) for x in l.split()[1:4]])
        elif l.startswith("f "):
            f.append([int(t.split("/")[0]) - 1 for t in l.split()[1:4]])
    return np.array(v), np.array(f)


def wrapped_volume(v, f, L=2.0):
    tot = 0.0
    for tri in f:
        p0, p1, p2 = v[tri[0]], v[tri[1]], v[tri[2]]
        b = (p1 - p0 + L / 2) % L - L / 2
        c = (p2 - p0 + L / 2) % L - L / 2
        tot += np.dot(p0, np.cross(b, c)) / 6.0
    return tot


def true_volume(path, L=2.0, verbose=False):
    v, f = load(path)
    cnt = Counter()
    directed = {}
    for tri in f:
        for k in range(3):
            a, b = tri[k], tri[(k + 1) % 3]
            e = (min(a, b), max(a, b))
            cnt[e] += 1
            directed[e] = (a, b)
    bd = [e for e, c in cnt.items() if c == 1]
    A = [0.0, 0.0, 0.0]
    for axis in range(3):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        sel = [e for e in bd if v[e[0], axis] < L / 2 and v[e[1], axis] < L / 2]
        if not sel:
            continue
        cand = np.array([v[directed[e][0]] for e in sel] + [v[directed[e][1]] for e in sel])
        c = cand[:, [i, j]].mean(0)
        s = 0.0
        for e in sel:
            a, b = directed[e]
            q0 = v[a][[i, j]] - c
            q1 = v[b][[i, j]] - c
            q0 -= L * np.round(q0 / L)
            q1 -= L * np.round(q1 / L)
            s += 0.5 * (q0[0] * q1[1] - q0[1] * q1[0])
        A[axis] = abs(s)
    vw = wrapped_volume(v, f, L)
    V = abs(vw) + (2.0 / 3.0) * sum(A)
    if verbose:
        print("  nv %d nf %d bd %d  Vwrap %.5f  A %s  V %.5f  frac %.5f"
              % (len(v), len(f), len(bd), vw, [round(x, 4) for x in A], V, V / L ** 3))
    return V


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p)
        true_volume(p, verbose=True)
