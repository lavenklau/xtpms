#!/usr/bin/env python3
"""
Verify the conjecture:
    kappa_eps / (2*eps*|omega|) = kappa_A + J2 * eps^2   (+ higher order)

where (raw energy E = |Y|*kappa_eps = 8*kappa_eps, so E/(2eps|omega|) = kappa_eps/rho_eps):

    J2 = (2/|omega|) int_omega (p_w + grad u)^T (H b - K I) (p_w + grad u) domega

Geometry: surface of revolution R(x)=(2+cos kx)/4 around x-axis, p = e1.
All curvature quantities reduced to 1D integrals over x in [-1,1].

Derived (see analysis):
    - tangential projection p_w = P_x/(1+R'^2), so p_w + grad u = (1+u')P_x/(1+R'^2)
    - Poisson: (d/dx)(R/sqrt(1+R'^2) * u') = -(d/dx)(R/sqrt(1+R'^2))
      => u'(x) = -1 + C*Q(x), C=2/I,  Q=sqrt(1+R'^2)/R, I=int Q dx
      => 1+u' = 2Q/I
    - principal curvatures (any normal orientation; J2 is invariant):
        k1 = -R''/(1+R'^2)^{3/2},  k2 = 1/(R sqrt(1+R'^2))
    - H b - K I = diag(H k1 - K, H k2 - K) = diag(k1(k1-k2)/2, k2(k2-k1)/2)
    - (p_w+grad u) is purely meridional, |merid|^2 = (1+u')^2/(1+R'^2) = 4/(R^2 I^2)
    => J2 = (4/(A I^2)) * int_{-1}^{1} k1 (k1-k2) sqrt(1+R'^2)/R dx
       where A = int R sqrt(1+R'^2) dx  (so |omega| = 2*pi*A)
       and kappa_A = 4/(A I)  (closed form, matches ADC_REF)

Also compares the user's u-formula  u(x)=Q/(2I)-1  against the derived u'(x)=2Q/I-1.
"""
import numpy as np
from scipy.integrate import quad
import sys, csv

sys.path.insert(0, '/opt/data/paper-tpms-heat/xtpms/tests')
from rev_surface_mesh import SURFACES, ADC_REF
from semi_analytical_kappa import principal_curvatures


def analyze(k, name):
    R, Rp, Rpp, k1f, k2f = principal_curvatures(k)

    Q = lambda x: np.sqrt(1.0 + Rp(x) ** 2) / R(x)
    int_A = lambda x: R(x) * np.sqrt(1.0 + Rp(x) ** 2)

    I = quad(Q, -1, 1, limit=300)[0]
    A = quad(int_A, -1, 1, limit=300)[0]

    kappa_A = 4.0 / (A * I)          # closed form, kappa=1, p=e1
    ref = ADC_REF[name]

    # correct u' = -1 + 2Q/I  =>  1+u' = 2Q/I
    # user formula (taken literally as u(x)):  u_user = Q/(2I) - 1
    def k1(x):
        return -Rpp(x) / (1.0 + Rp(x) ** 2) ** 1.5

    def k2(x):
        return 1.0 / (R(x) * np.sqrt(1.0 + Rp(x) ** 2))

    # J2 integrand = k1(k1-k2) sqrt(1+R'^2)/R
    def j2_int(x):
        k1v = k1(x); k2v = k2(x)
        return k1v * (k1v - k2v) * np.sqrt(1.0 + Rp(x) ** 2) / R(x)

    J2 = (4.0 / (A * I ** 2)) * quad(j2_int, -1, 1, limit=300)[0]

    print(f"[{name}] k={k/np.pi:.0f}pi")
    print(f"  A = int R sqrt(1+R'^2) dx = {A:.12f}")
    print(f"  I = int sqrt(1+R'^2)/R dx = {I:.12f}")
    print(f"  kappa_A (closed form 4/(A I)) = {kappa_A:.15f}")
    print(f"  ADC_REF (Mathematica 30d)      = {ref:.15f}")
    print(f"  |diff| = {abs(kappa_A - ref):.3e}")
    print(f"  J2 = {J2:.12f}")
    # check the user's u formula against correct u'
    xs = np.linspace(-1, 1, 5, endpoint=False)
    print(f"  u'-formula check (correct u'=2Q/I-1  vs  user Q/(2I)-1):")
    for x in xs:
        q = Q(x)
        corr = 2.0 * q / I - 1.0
        usr = q / (2.0 * I) - 1.0
        print(f"    x={x:+.3f}: correct u'={corr:+.6f}  user={usr:+.6f}")
    return kappa_A, J2, A, I


def empirical_J2(csv_path, kappa_A):
    """Extract [kappa_eps/rho_eps - kappa_A] / eps^2 from CSV (ratio column)."""
    out = []
    with open(csv_path) as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            if row['surface'] != 'k1pi':
                continue
            eps = float(row['eps'])
            ratio = float(row['ratio'])
            out.append((eps, (ratio - kappa_A) / eps ** 2))
    return out


if __name__ == '__main__':
    print("=" * 70)
    print("Analytic J2 and kappa_A for the three surfaces of revolution")
    print("=" * 70)
    res = {}
    for name, surf in SURFACES.items():
        res[name] = analyze(surf.k, name)
        print()

    print("=" * 70)
    print("Empirical [kappa_eps/rho_eps - kappa_A]/eps^2  (k1pi, from mathematica_data.csv)")
    print("=" * 70)
    kappa_A = res['k1pi'][0]
    J2 = res['k1pi'][1]
    emp = empirical_J2(
        '/opt/data/paper-tpms-heat/xtpms/tests/convergence_results/mathematica_data.csv',
        kappa_A)
    print(f"  analytic J2(k1pi) = {J2:.12f}")
    for eps, eJ2 in emp:
        print(f"  eps={eps:8.4f}  ->  {eJ2:+.6f}")
