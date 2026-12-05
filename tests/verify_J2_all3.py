#!/usr/bin/env python3
"""Confirm the factor-3 (coeff = J2/3) for all three surfaces, M=60."""
import numpy as np
import sys
sys.path.insert(0, '/opt/data/paper-tpms-heat/xtpms/tests')
from rev_surface_mesh import SURFACES, ADC_REF
from semi_analytical_kappa import principal_curvatures
from mathematica_convergence import compute_kappa

J2 = {'k1pi': 3.144134475840, 'k2pi': 10.029740423379, 'k3pi': 15.633784921591}

for name in ['k1pi', 'k2pi', 'k3pi']:
    k = SURFACES[name].k
    ref = ADC_REF[name]
    R_f, Rp_f, Rpp_f, _, _ = principal_curvatures(k)
    print(f"[{name}] J2={J2[name]:.12f}  J2/3={J2[name]/3:.12f}")
    for eps in [0.005, 0.002]:
        r = compute_kappa(k, eps, R_f, Rp_f, Rpp_f, N=10000, M=60)
        ratio = r['kappa_eps'] / r['rho_eps']
        coeff = (ratio - ref) / eps ** 2
        print(f"    eps={eps:.4f}  coeff={coeff:.12f}  (J2/3={J2[name]/3:.12f}, diff={coeff-J2[name]/3:+.2e})")
    print()
