"""True enclosed volume of a split periodic mesh: V = |V_wrap| + (2/3) sum_i A_i.

A_i = area of the solid cross-section at the face x_i = 0, measured from the seam
boundary loops (each seam curve appears twice, near 0 and near L, so the loop
areas are summed and divided by two).

Run:  python vol3.py file1.obj [file2.obj ...]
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


def boundary_loops(v, f):
    cnt = Counter()
    directed = {}
    for tri in f:
        for k in range(3):
            a, b = tri[k], tri[(k + 1) % 3]
            e = (min(a, b), max(a, b))
            cnt[e] += 1
            directed[e] = (a, b)
    bd = [e for e, c in cnt.items() if c == 1]
    adj = defaultdict(list)
    for a, b in bd:
        adj[a].append(b)
        adj[b].append(a)
    seen = set()
    comps = []
    for s in adj:
        if s in seen:
            continue
        st = [s]
        comp = []
        while st:
            u = st.pop()
            if u in seen:
                continue
            seen.add(u)
            comp.append(u)
            st.extend(adj[u])
        comps.append(comp)
    edges = defaultdict(list)
    for e in bd:
        edges[e[0]].append(e)
        edges[e[1]].append(e)
    return bd, directed, adj, comps, edges


def true_volume(path, L=2.0, verbose=False):
    v, f = load(path)
    bd, directed, adj, comps, edges = boundary_loops(v, f)
    A = [0.0, 0.0, 0.0]
    info = []
    for comp in comps:
        P = v[comp]
        span = P.max(0) - P.min(0)
        ax = int(np.argmin(span))
        i, j = (ax + 1) % 3, (ax + 2) % 3
        c = set(comp)
        es = [e for vv in comp for e in edges[vv] if e[0] in c and e[1] in c]
        es = list(set(es))
        if not es:
            continue
        ref = P[:, [i, j]].mean(0)
        s = 0.0
        for e in es:
            a, b = directed[e]
            q0 = v[a][[i, j]] - ref
            q1 = v[b][[i, j]] - ref
            q0 -= L * np.round(q0 / L)
            q1 -= L * np.round(q1 / L)
            s += 0.5 * (q0[0] * q1[1] - q0[1] * q1[0])
        A[ax] += abs(s)
        info.append((ax, len(comp), round(span.min(), 4), round(abs(s), 4)))
    A = [0.5 * x for x in A]
    vw = wrapped_volume(v, f, L)
    V = abs(vw) + (2.0 / 3.0) * sum(A)
    if verbose:
        print("  nv %d nf %d bd %d loops %s" % (len(v), len(f), len(bd), info))
        print("  Vwrap %.5f  A %s  V %.5f  frac %.5f"
              % (vw, [round(x, 4) for x in A], V, V / L ** 3))
    return V


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p)
        true_volume(p, verbose=True)
