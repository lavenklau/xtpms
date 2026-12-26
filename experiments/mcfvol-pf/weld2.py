"""Robust periodic weld: merge vertices closer than tol (mod L) with union-find, drop
degenerate/duplicate faces, write fused mesh."""
import sys
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree


def load(p):
    v, f = [], []
    for l in open(p):
        if l.startswith("v "):
            v.append([float(x) for x in l.split()[1:4]])
        elif l.startswith("f "):
            f.append([int(t.split("/")[0]) - 1 for t in l.split()[1:4]])
    return np.array(v), np.array(f)


def weld(path_in, path_out, tol=1e-5, L=2.0):
    v, f = load(path_in)
    v = v % L
    n = len(v)
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    # wrap copies: for KD tree use padded copies
    tree = cKDTree(v)
    pairs = tree.query_pairs(tol, output_type="ndarray")
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    # also merge across the boundary: shift each vertex by +-L to find partners
    for shift in [(L, 0, 0), (0, L, 0), (0, 0, L)]:
        vs = (v + np.array(shift)) % L
        t2 = cKDTree(vs)
        for a, b in t2.query_pairs(tol, output_type="ndarray"):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    roots = np.array([find(i) for i in range(n)])
    uniq, inv = np.unique(roots, return_inverse=True)
    # representative position: average of members (mod L handled by unwrapping to first)
    nv = len(uniq)
    pos = np.zeros((nv, 3))
    cnt = np.zeros(nv)
    for i in range(n):
        k = inv[i]
        if cnt[k] == 0:
            pos[k] = v[i]
        cnt[k] += 1
    pos = pos % L
    f2 = inv[np.array(f)]
    ok = (f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 0] != f2[:, 2])
    f2 = f2[ok]
    fs = np.sort(f2, axis=1)
    _, idx = np.unique(fs, axis=0, return_index=True)
    f2 = f2[np.sort(idx)]
    with open(path_out, "w") as fh:
        for q in pos:
            fh.write("v %.7f %.7f %.7f\n" % tuple(q))
        for q in f2:
            fh.write("f %d %d %d\n" % (q[0] + 1, q[1] + 1, q[2] + 1))
    E = Counter()
    for tri in f2:
        for k in range(3):
            a, b = tri[k], tri[(k + 1) % 3]
            E[(min(a, b), max(a, b))] += 1
    print("%s -> %s: nv %d nf %d edge-mult %s" % (path_in, path_out, nv, len(f2), dict(Counter(E.values()))))


if __name__ == "__main__":
    weld(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5)
