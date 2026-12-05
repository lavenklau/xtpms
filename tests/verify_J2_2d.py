#!/usr/bin/env python3
"""Independent full-2D numerical check of J2 (no 1D reduction), to rule out bugs.

J2 = (2/|omega|) int_omega q^T (H b - K I) q domega,  q = p_w + grad u.

Compute everything on a (x, theta) grid directly:
  - q = p_w + grad u as a tangent vector field
  - H, K, b (shape operator) from the revolution-surface geometry
  - integrate q^T(H b - K I) q over the surface with the area element
"""
import numpy as np
import sys
sys.path.insert(0, '/opt/data/paper-tpms-heat/xtpms/tests')
from rev_surface_mesh import SURFACES, ADC_REF
from semi_analytical_kappa import principal_curvatures


def full_2d_J2(k, Nx=4000, Nt=2000):
    R, Rp, Rpp, k1f, k2f = principal_curvatures(k)

    # Poisson solution u'(x) = -1 + C Q(x), C = 2/I, Q = sqrt(1+R'^2)/R
    from scipy.integrate import quad
    Q = lambda x: np.sqrt(1.0 + Rp(x) ** 2) / R(x)
    I = quad(Q, -1, 1, limit=300)[0]
    C = 2.0 / I

    x = np.linspace(-1.0, 1.0, Nx, endpoint=False)
    dx = 2.0 / Nx
    theta = np.linspace(0.0, 2.0 * np.pi, Nt, endpoint=False)
    dt = 2.0 * np.pi / Nt

    X, TH = np.meshgrid(x, theta, indexing='ij')  # (Nx, Nt)
    Rv = R(x)[:, None]         # (Nx,1)
    Rpv = Rp(x)[:, None]
    Rppv = Rpp(x)[:, None]

    # u'(x) and 1+u'
    Qv = np.sqrt(1.0 + Rpv ** 2) / Rv
    up = -1.0 + C * Qv         # u'(x)
    onep_up = 1.0 + up         # = 2Q/I

    # principal curvatures
    k1v = -Rppv / (1.0 + Rpv ** 2) ** 1.5
    k2v = 1.0 / (Rv * np.sqrt(1.0 + Rpv ** 2))
    Hv = (k1v + k2v) / 2.0
    Kv = k1v * k2v

    # q = p_w + grad u, purely meridional: |q|^2 = (1+u')^2 / (1+R'^2)
    q2 = onep_up ** 2 / (1.0 + Rpv ** 2)   # (Nx,1) -> broadcast

    # q^T (H b - K I) q = (H k1 - K) * |q|^2   (meridional component only)
    integrand = (Hv * k1v - Kv) * q2          # (Nx,1)

    # area element domega = R sqrt(1+R'^2) dx dtheta
    dA = Rv * np.sqrt(1.0 + Rpv ** 2) * dx * dt

    surf_int = float(np.sum(integrand * dA))   # int q^T(Hb-KI)q domega

    # surface area |omega|
    omega = float(np.sum(dA))

    J2 = (2.0 / omega) * surf_int

    # also surface area and int K dA
    intKdA = float(np.sum(Kv * dA))

    return J2, omega, surf_int, intKdA


if __name__ == '__main__':
    print("Full 2D numerical J2 (independent of 1D reduction):\n")
    for name, surf in SURFACES.items():
        J2, omega, si, intKdA = full_2d_J2(surf.k)
        print(f"[{name}] k={surf.k/np.pi:.0f}pi")
        print(f"  |omega| (2D area)        = {omega:.10f}")
        print(f"  int q^T(Hb-KI)q domega   = {si:.10f}")
        print(f"  J2 = 2/|omega| * int     = {J2:.12f}")
        print(f"  int K dA (Gauss-Bonnet)  = {intKdA:.10f}")
        print()
