#!/usr/bin/env python3
"""Higher-order asymptotic expansion: J_2, J_4, J_6 via the closed 1D reduction.

For the revolution surface R(x)=(2+cos kx)/4, p=e^1 (q meridional),
    J_{2k} = (4/(A I^2)) int_{-1}^1 k1^{2k-1}(k1-k2) sqrt(1+R'^2)/R dx,
so that
    kappa_eps/(2 eps |omega|/|Y|) = kappa_A + J2/3 eps^2 + J4/5 eps^4 + J6/7 eps^6 + ...

Verifies:
  1. J2 matches the known exact values (3.144..., 10.029..., 15.633...).
  2. The empirical eps^4 coefficient C4 (= J4/5) matches the residual from
     verify_second_order_discrete Part B.
  3. Subtracting J2/3 + J4/5 + J6/7 makes the residual O(eps^8).
"""
import sys
import numpy as np
from scipy.integrate import quad

sys.path.insert(0, '/opt/data/paper-tpms-heat/xtpms/tests')
from rev_surface_mesh import SURFACES, ADC_REF
from semi_analytical_kappa import principal_curvatures
from mathematica_convergence import compute_kappa

J2_EXACT = {'k1pi': 3.144134475840, 'k2pi': 10.029740423379, 'k3pi': 15.633784921591}


def J_2k(k, order):
    """J_{2k} for a surface of revolution (k = wavenumber, order = k in J_2k)."""
    R, Rp, Rpp, k1f, k2f = principal_curvatures(k)

    def Q(x):
        return np.sqrt(1.0 + Rp(x) ** 2) / R(x)

    def intA(x):
        return R(x) * np.sqrt(1.0 + Rp(x) ** 2)

    I = quad(Q, -1.0, 1.0, limit=300)[0]
    A = quad(intA, -1.0, 1.0, limit=300)[0]

    def integrand(x):
        k1 = k1f(np.array([x]))[0]
        k2 = k2f(np.array([x]))[0]
        return k1 ** (2 * order - 1) * (k1 - k2) * np.sqrt(1.0 + Rp(np.array([x]))[0] ** 2) / R(np.array([x]))[0]

    val = quad(lambda x: integrand(x), -1.0, 1.0, limit=300, epsabs=1e-13, epsrel=1e-13)[0]
    return 4.0 / (A * I ** 2) * val


def reference_ratio(k, eps, N=10000, M1=40, M2=80):
    R_f, Rp_f, Rpp_f, _, _ = principal_curvatures(k)
    r1 = compute_kappa(k, eps, R_f, Rp_f, Rpp_f, N=N, M=M1)
    r2 = compute_kappa(k, eps, R_f, Rp_f, Rpp_f, N=N, M=M2)
    ratio1 = r1['kappa_eps'] / r1['rho_eps']
    ratio2 = r2['kappa_eps'] / r2['rho_eps']
    return (M2**2 * ratio2 - M1**2 * ratio1) / (M2**2 - M1**2)


print("=== J_{2k} coefficients (closed 1D form) ===")
J = {}
for name in ['k1pi', 'k2pi', 'k3pi']:
    k = SURFACES[name].k
    J2 = J_2k(k, 1)
    J4 = J_2k(k, 2)
    J6 = J_2k(k, 3)
    J[name] = {'J2': J2, 'J4': J4, 'J6': J6}
    print(f"[{name}] k={k/np.pi:.0f}pi")
    print(f"   J2 = {J2: .12f}   (exact {J2_EXACT[name]:.12f}, diff {J2-J2_EXACT[name]:+.2e})")
    print(f"   J4 = {J4: .12f}   J4/5 = {J4/5: .12f}")
    print(f"   J6 = {J6: .12f}   J6/7 = {J6/7: .12f}")

print("\n=== Residual order-by-order (k1pi, Richardson reference) ===")
k = SURFACES['k1pi'].k
kA = ADC_REF['k1pi']
J2, J4, J6 = J['k1pi']['J2'], J['k1pi']['J4'], J['k1pi']['J6']
print(f"kappa_A={kA:.15f}  J2/3={J2/3:.12f}  J4/5={J4/5:.12f}  J6/7={J6/7:.12f}")
print(f"{'eps':>10} {'resid(O(eps4))':>15} {'resid(after J4):O(eps6)':>24} {'resid(after J6):O(eps8)':>24}")
for eps in [0.05, 0.025, 0.01, 0.005]:
    ratio = reference_ratio(k, eps)
    r4 = ratio - kA - (J2 / 3) * eps**2
    r6 = r4 - (J4 / 5) * eps**4
    r8 = r6 - (J6 / 7) * eps**6
    print(f"{eps:10.4f} {r4:15.4e} {r6:24.4e} {r8:24.4e}")
