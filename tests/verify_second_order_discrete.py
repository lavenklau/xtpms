#!/usr/bin/env python3
"""
Verify prop:adc-second-order with the high-order term 2(Hb - KI) DISCRETIZED
on the triangle-mesh surface (discrete H, shape operator b, Gaussian curvature K).

Paper claim (supplementary.tex, eq:adc-second-order):
    kappa_eps / (2 eps |omega| / |Y|) = kappa_A + (J2/3) eps^2 + O(eps^4)
    J2 = (2/|omega|) int_omega q^T (H b - K I) q domega,   q = grad u_bar + p_w

The high-order term is 2(Hb-KI) (Cayley-Hamilton b^2 = 2Hb - Ka).  Here J2 is
evaluated with DISCRETE differential geometry on the tensor-product triangle mesh:
    - vertex normal      : area-weighted face normals
    - shape operator b   : least-squares osculating-paraboloid (quadric) fit
    - H = tr(b)/2, K = det(b)
    - q = grad u_bar + p_w  : analytic closed form (isolates the curvature
                              discretization, which is what is being tested)

Part A:  J2_discrete(h) -> J2_exact  at O(h^2)   (2(Hb-KI) discretization consistency)
Part B:  ratio(eps) - kappa_A - (J2_disc/3) eps^2 = O(eps^4),
         with ratio(eps) = semi-analytical kappa_eps/rho_eps (Richardson-extrapolated
         in the z-grid M to remove the O(1/M^2) FD error).

Usage:
    python verify_second_order_discrete.py                # all 3 surfaces
    python verify_second_order_discrete.py --surface k1pi --quick
"""
import argparse
import os
import sys

import numpy as np
from scipy.integrate import quad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/opt/data/paper-tpms-heat/xtpms/tests')
from rev_surface_mesh import SURFACES, ADC_REF, generate_mesh, compute_resolution
from semi_analytical_kappa import principal_curvatures
from mathematica_convergence import compute_kappa

J2_EXACT = {'k1pi': 3.144134475840, 'k2pi': 10.029740423379, 'k3pi': 15.633784921591}

OUTPUT_DIR = '/opt/data/paper-tpms-heat/xtpms/tests/convergence_results'

PERIOD = 2.0


def _wrap(d):
    return d - PERIOD * np.round(d / PERIOD)


# ═══════════════════════════════════════════════════════════════════
# Discrete differential geometry
# ═══════════════════════════════════════════════════════════════════

def area_weighted_normal(mesh):
    v = mesh.vertices
    f = mesh.faces
    e_ab = _wrap(v[f[:, 1]] - v[f[:, 0]])
    e_ac = _wrap(v[f[:, 2]] - v[f[:, 0]])
    fn = np.cross(e_ab, e_ac)          # 2*area * normal
    n = np.zeros((len(v), 3))
    np.add.at(n, f[:, 0], fn)
    np.add.at(n, f[:, 1], fn)
    np.add.at(n, f[:, 2], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return n


def build_rings(mesh):
    """Per-vertex 1-ring neighbor offsets (periodic-wrapped, deduplicated)."""
    v = mesh.vertices
    f = mesh.faces
    nv = len(v)
    rings = [set() for _ in range(nv)]
    for a, b, c in f:
        pa, pb, pc = v[a], v[b], v[c]
        rings[a].add(tuple(np.round(_wrap(pb - pa), 12)))
        rings[a].add(tuple(np.round(_wrap(pc - pa), 12)))
        rings[b].add(tuple(np.round(_wrap(pa - pb), 12)))
        rings[b].add(tuple(np.round(_wrap(pc - pb), 12)))
        rings[c].add(tuple(np.round(_wrap(pa - pc), 12)))
        rings[c].add(tuple(np.round(_wrap(pb - pc), 12)))
    return [np.array(list(r), dtype=np.float64) for r in rings]


def barycentric_area(mesh):
    v = mesh.vertices
    f = mesh.faces
    e_ab = _wrap(v[f[:, 1]] - v[f[:, 0]])
    e_ac = _wrap(v[f[:, 2]] - v[f[:, 0]])
    fa = 0.5 * np.linalg.norm(np.cross(e_ab, e_ac), axis=1)
    A = np.zeros(len(v))
    np.add.at(A, f[:, 0], fa / 3.0)
    np.add.at(A, f[:, 1], fa / 3.0)
    np.add.at(A, f[:, 2], fa / 3.0)
    return A


def quadric_shape_operator(mesh, normal):
    """Per-vertex shape operator (2x2 second fundamental form II) via quadric fit.

    Returns II (n,3) = (II_11, II_12, II_22) in a local orthonormal frame,
    plus H = tr/2 and K = det.
    """
    v = mesh.vertices
    nv = len(v)
    rings = build_rings(mesh)
    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 1.0, 0.0])
    II = np.zeros((nv, 3))
    H = np.zeros(nv)
    K = np.zeros(nv)
    for i in range(nv):
        n = normal[i]
        ring = rings[i]
        if len(ring) < 4:
            continue
        ref = ex if abs(n[0]) < 0.9 else ey
        t1 = np.cross(n, ref)
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        u = ring @ t1
        w = ring @ t2
        z = ring @ n
        # z ~ 0.5 II_11 u^2 + II_12 u w + 0.5 II_22 w^2
        A = np.column_stack([0.5 * u**2, u * w, 0.5 * w**2])
        sol = np.linalg.lstsq(A, z, rcond=None)[0]
        II11, II12, II22 = sol
        II[i] = (II11, II12, II22)
        H[i] = 0.5 * (II11 + II22)
        K[i] = II11 * II22 - II12**2
    return II, H, K


# ═══════════════════════════════════════════════════════════════════
# Analytic q = grad u_bar + p_w (closed form)
# ═══════════════════════════════════════════════════════════════════

def analytic_q(mesh, k):
    R, Rp, Rpp, _, _ = principal_curvatures(k)
    Q = lambda x: np.sqrt(1.0 + Rp(x) ** 2) / R(x)
    I = quad(Q, -1.0, 1.0, limit=300)[0]
    v = mesh.vertices
    x = v[:, 0]
    Rv = R(x)
    Rpv = Rp(x)
    sq = np.sqrt(1.0 + Rpv**2)
    cosT = v[:, 1] / Rv
    sinT = v[:, 2] / Rv
    scale = 2.0 / (Rv * I * sq)
    q = np.column_stack([scale, scale * Rpv * cosT, scale * Rpv * sinT])
    return q, I


# ═══════════════════════════════════════════════════════════════════
# Discrete J2
# ═══════════════════════════════════════════════════════════════════

def compute_discrete_J2(mesh, k):
    normal = area_weighted_normal(mesh)
    II, H, K = quadric_shape_operator(mesh, normal)
    q, _ = analytic_q(mesh, k)
    area = barycentric_area(mesh)
    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 1.0, 0.0])

    integrand = np.zeros(len(q))
    for i in range(len(q)):
        n = normal[i]
        ref = ex if abs(n[0]) < 0.9 else ey
        t1 = np.cross(n, ref)
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        qt = q[i] - (q[i] @ n) * n            # project onto discrete tangent plane
        q1 = qt @ t1
        q2 = qt @ t2
        II11, II12, II22 = II[i]
        IIqq = II11 * q1**2 + 2.0 * II12 * q1 * q2 + II22 * q2**2
        qsq = qt @ qt
        integrand[i] = H[i] * IIqq - K[i] * qsq

    omega = float(np.sum(area))
    surf_int = float(np.sum(integrand * area))
    return 2.0 * surf_int / omega, omega, surf_int


def mesh_h(mesh):
    v = mesh.vertices
    f = mesh.faces
    e0 = _wrap(v[f[:, 1]] - v[f[:, 0]])
    e1 = _wrap(v[f[:, 2]] - v[f[:, 1]])
    e2 = _wrap(v[f[:, 0]] - v[f[:, 2]])
    l0 = np.linalg.norm(e0, axis=1)
    l1 = np.linalg.norm(e1, axis=1)
    l2 = np.linalg.norm(e2, axis=1)
    nn = len(f)
    is_tri1 = np.arange(nn) % 2 == 0
    return float(np.mean(np.where(is_tri1, l2, l0)))


# ═══════════════════════════════════════════════════════════════════
# Reference ratio = kappa_eps/rho_eps  (semi-analytical, Richardson in M)
# ═══════════════════════════════════════════════════════════════════

def reference_ratio(k, eps, N, M1, M2):
    """ratio(eps) via compute_kappa, Richardson-extrapolated O(1/M^2) -> 0.

    ratio(M) = r* + c/M^2  =>  r* = (M2^2 r(M2) - M1^2 r(M1)) / (M2^2 - M1^2)
    """
    R_f, Rp_f, Rpp_f, _, _ = principal_curvatures(k)
    r1 = compute_kappa(k, eps, R_f, Rp_f, Rpp_f, N=N, M=M1)
    r2 = compute_kappa(k, eps, R_f, Rp_f, Rpp_f, N=N, M=M2)
    ratio1 = r1['kappa_eps'] / r1['rho_eps']
    ratio2 = r2['kappa_eps'] / r2['rho_eps']
    rstar = (M2**2 * ratio2 - M1**2 * ratio1) / (M2**2 - M1**2)
    return rstar


# ═══════════════════════════════════════════════════════════════════
# Part A
# ═══════════════════════════════════════════════════════════════════

def part_A(surfaces, target_hs):
    print("=" * 92)
    print("Part A: Discrete J2 (2(Hb-KI) on mesh) h-convergence -> exact J2")
    print("=" * 92)
    results = {}
    for name in surfaces:
        surf = SURFACES[name]
        J2_ref = J2_EXACT[name]
        print(f"\n[{name}] k={surf.k/np.pi:.0f}pi   J2_exact = {J2_ref:.12f}")
        print(f"  {'target_h':>10} {'h':>10} {'nv':>8} {'J2_disc':>14} {'error':>12} {'rate':>7}")
        rows = []
        prev = None
        for th in target_hs:
            Nx, Nt = compute_resolution(surf, th)
            mesh = generate_mesh(surf, Nx, Nt)
            J2, _, _ = compute_discrete_J2(mesh, surf.k)
            err = abs(J2 - J2_ref)
            h = mesh_h(mesh)
            rate = ""
            if prev is not None:
                ph, perr = prev
                if err > 1e-30 and perr > 1e-30:
                    rate = f"{np.log(err/perr)/np.log(h/ph):.2f}"
            print(f"  {th:10.4f} {h:10.6f} {mesh.n_vertices:8d} {J2:14.8f} {err:12.3e} {rate:>7}")
            rows.append((h, err))
            prev = (h, err)
        results[name] = rows
        if len(rows) >= 3:
            hs = np.log([r[0] for r in rows[-3:]])
            es = np.log([r[1] for r in rows[-3:]])
            p = np.polyfit(hs, es, 1)
            print(f"  -> O(h^{p[0]:.2f}) over last 3 points (expected ~2)")
    return results


def plot_part_A(results):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {'k1pi': '#0072B2', 'k2pi': '#D55E00', 'k3pi': '#009E73'}
    labels = {'k1pi': r'$k=\pi$', 'k2pi': r'$k=2\pi$', 'k3pi': r'$k=3\pi$'}
    for name, rows in results.items():
        hs = np.array([r[0] for r in rows])
        errs = np.array([r[1] for r in rows])
        ax.loglog(hs, errs, 'o-', color=colors[name], label=labels[name],
                  markersize=6, linewidth=1.5)
    h_min = min(r[0] for rows in results.values() for r in rows)
    h_max = max(r[0] for rows in results.values() for r in rows)
    e0 = min(r[1] for rows in results.values() for r in rows)
    scale = e0 / h_min ** 2
    ref_h = np.array([h_min, h_min * 0.4])
    ax.loglog(ref_h, scale * ref_h ** 2, 'k--', alpha=0.4, linewidth=1)
    ax.text(ref_h[0] * 1.3, scale * ref_h[0] ** 2, r'$O(h^2)$', fontsize=12, alpha=0.6)
    ax.set_xlabel(r'Mesh size $h$', fontsize=13)
    ax.set_ylabel(r'$|J_2^h - J_2|$', fontsize=13)
    ax.set_title(r'Discrete $J_2$ (with $2(Hb-KI)$ on mesh) convergence', fontsize=14)
    ax.legend(fontsize=12, loc='lower right')
    ax.grid(True, which='both', alpha=0.3)
    ax.invert_xaxis()
    plt.tight_layout()
    p = os.path.join(OUTPUT_DIR, 'J2_discrete_convergence.png')
    plt.savefig(p, dpi=200)
    print(f"\nPart A plot -> {p}")


# ═══════════════════════════════════════════════════════════════════
# Part B
# ═══════════════════════════════════════════════════════════════════

def part_B(surfaces, epsilons, N, M1, M2, target_h):
    print("\n" + "=" * 92)
    print(f"Part B: ratio(eps) - kappa_A - (J2/3) eps^2 = O(eps^4)")
    print(f"  reference: semi-analytical, Richardson(M={M1},{M2}), N={N}")
    print("=" * 92)

    resid_data = {}
    for name in surfaces:
        surf = SURFACES[name]
        k = surf.k
        kA = ADC_REF[name]
        Nx, Nt = compute_resolution(surf, target_h)
        mesh = generate_mesh(surf, Nx, Nt)
        J2d, _, _ = compute_discrete_J2(mesh, k)
        J2e = J2_EXACT[name]
        print(f"\n[{name}] kappa_A = {kA:.15f}")
        print(f"  J2_disc = {J2d:.10f}   J2_exact = {J2e:.10f}   delta = {J2d-J2e:+.3e}")
        print(f"  {'eps':>10} {'ratio':>20} {'resid(disc)':>13} {'resid(exact)':>13}")
        rows = []
        for eps in epsilons:
            ratio = reference_ratio(k, eps, N, M1, M2)
            rd = ratio - kA - (J2d / 3) * eps**2
            re = ratio - kA - (J2e / 3) * eps**2
            print(f"  {eps:10.4f} {ratio:20.15f} {rd:13.4e} {re:13.4e}")
            rows.append((eps, rd, re))
        resid_data[name] = rows
    return resid_data


def plot_part_B(resid_data):
    """resid_data: dict name -> list of (eps, resid_disc, resid_exact)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {'k1pi': '#0072B2', 'k2pi': '#D55E00', 'k3pi': '#009E73'}
    labels = {'k1pi': r'$k=\pi$', 'k2pi': r'$k=2\pi$', 'k3pi': r'$k=3\pi$'}
    for name, rows in resid_data.items():
        eps = np.array([r[0] for r in rows])
        re = np.array([abs(r[2]) for r in rows])
        ax.loglog(eps, re, 'o-', color=colors[name], label=labels[name] + ' (exact $J_2$)',
                  markersize=6, linewidth=1.5)
    # O(eps^4) reference
    e_min = min(abs(r[2]) for rows in resid_data.values() for r in rows)
    eps_min = min(r[0] for rows in resid_data.values() for r in rows)
    scale = e_min / eps_min ** 4
    ref_e = np.array([eps_min, eps_min * 2.5])
    ax.loglog(ref_e, scale * ref_e ** 4, 'k--', alpha=0.4, linewidth=1)
    ax.text(ref_e[0] * 0.8, scale * ref_e[0] ** 4 * 2, r'$O(\epsilon^4)$',
            fontsize=12, alpha=0.6)
    ax.set_xlabel(r'Shell half-thickness $\epsilon$', fontsize=13)
    ax.set_ylabel(r'$|\kappa_\epsilon/(2\epsilon|\omega|/|Y|)-\kappa_A-J_2\epsilon^2/3|$',
                  fontsize=13)
    ax.set_title(r'Second-order ADC correction: residual after $J_2\epsilon^2/3$', fontsize=14)
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, which='both', alpha=0.3)
    ax.invert_xaxis()
    plt.tight_layout()
    p = os.path.join(OUTPUT_DIR, 'second_order_O_eps4.png')
    plt.savefig(p, dpi=200)
    print(f"\nPart B plot -> {p}")


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--surface', default=None, help="k1pi/k2pi/k3pi")
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--part', default='AB', choices=['A', 'B', 'AB'])
    args = ap.parse_args()

    surfaces = [args.surface] if args.surface else ['k1pi', 'k2pi', 'k3pi']

    if args.quick:
        target_hs = [0.1, 0.05, 0.025]
        epsilons = [0.05, 0.025, 0.01, 0.005]
        N, M1, M2 = 10000, 40, 80
        target_h_B = 0.025
    else:
        target_hs = [0.2, 0.1, 0.05, 0.025]
        epsilons = [0.05, 0.025, 0.01, 0.005]
        N, M1, M2 = 10000, 40, 80
        target_h_B = 0.025

    if 'A' in args.part:
        resA = part_A(surfaces, target_hs)
        plot_part_A(resA)
    if 'B' in args.part:
        resB = part_B(surfaces, epsilons, N, M1, M2, target_h_B)
        plot_part_B(resB)


if __name__ == '__main__':
    main()
