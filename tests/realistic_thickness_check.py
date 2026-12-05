#!/usr/bin/env python3
"""Realistic-thickness check: does the J2/3*eps^2 correction actually improve accuracy?

Compares, at realistic half-thickness eps in {0.05 .. 0.30}, the error of
  (a) uncorrected:   kappa_A            (ADC only)
  (b) corrected:     kappa_A + J2/3*eps^2
against the high-precision semi-analytical reference ratio kappa_eps/rho_eps
(Richardson-extrapolated in the z-grid M to kill the O(1/M^2) FD error).

Expansion under test (paper remark rem:asym-higher-order):
    kappa_eps/(2 eps |omega|/|Y|) = kappa_A + J2/3 eps^2 + O(eps^4)
For these revolution surfaces rho_eps == 2 eps |omega|/|Y| exactly (mean K = 0),
so the ratio kappa_eps/rho_eps obeys the same expansion.
"""
import sys
import numpy as np

sys.path.insert(0, '/opt/data/paper-tpms-heat/xtpms/tests')
from rev_surface_mesh import SURFACES, ADC_REF
from semi_analytical_kappa import principal_curvatures
from mathematica_convergence import compute_kappa

J2_EXACT = {'k1pi': 3.144134475840, 'k2pi': 10.029740423379, 'k3pi': 15.633784921591}


def reference_ratio(k, eps, N=2000, M1=48, M2=96):
    """Richardson-extrapolated kappa_eps/rho_eps (kills O(1/M^2) z-FD error)."""
    R_f, Rp_f, Rpp_f, _, _ = principal_curvatures(k)
    r1 = compute_kappa(k, eps, R_f, Rp_f, Rpp_f, N=N, M=M1)
    r2 = compute_kappa(k, eps, R_f, Rp_f, Rpp_f, N=N, M=M2)
    ratio1 = r1['kappa_eps'] / r1['rho_eps']
    ratio2 = r2['kappa_eps'] / r2['rho_eps']
    return (M2**2 * ratio2 - M1**2 * ratio1) / (M2**2 - M1**2)


EPSILONS = [0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30]

print("=" * 100)
print("Does J2/3*eps^2 correction improve accuracy at realistic thickness?")
print("  uncorr = |ratio - kappa_A|,  corr = |ratio - kappa_A - J2/3*eps^2|")
print("=" * 100)

for name in ['k1pi', 'k2pi', 'k3pi']:
    k = SURFACES[name].k
    kA = ADC_REF[name]
    J2 = J2_EXACT[name]
    print(f"\n[{name}]  k={k/np.pi:.0f}pi   kappa_A={kA:.12f}   J2/3={J2/3:.12f}")
    print(f"  {'eps':>7} {'true ratio':>16} {'uncorr err':>12} {'corr err':>12} "
          f"{'improve':>9}  {'uncorr%':>8} {'corr%':>8}")
    print("  " + "-" * 92)
    for eps in EPSILONS:
        ratio = reference_ratio(k, eps)
        err_unc = abs(ratio - kA)
        err_cor = abs(ratio - kA - (J2 / 3) * eps**2)
        impr = err_unc / err_cor if err_cor > 0 else float('inf')
        rel_unc = 100.0 * err_unc / ratio
        rel_cor = 100.0 * err_cor / ratio
        print(f"  {eps:7.3f} {ratio:16.12f} {err_unc:12.4e} {err_cor:12.4e} "
              f"{impr:9.1f}x  {rel_unc:8.4f}% {rel_cor:8.4f}%")
