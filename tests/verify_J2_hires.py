#!/usr/bin/env python3
"""High-resolution convergence of the empirical eps^2 coefficient vs J2/3."""
import numpy as np
import sys
sys.path.insert(0, '/opt/data/paper-tpms-heat/xtpms/tests')
from rev_surface_mesh import SURFACES, ADC_REF
from semi_analytical_kappa import principal_curvatures
from mathematica_convergence import compute_kappa

J2 = {'k1pi': 3.144134475840, 'k2pi': 10.029740423379, 'k3pi': 15.633784921591}

name = 'k1pi'
k = SURFACES[name].k
ref = ADC_REF[name]
R_f, Rp_f, Rpp_f, _, _ = principal_curvatures(k)

print(f"[{name}] kappa_A={ref:.15f},  J2={J2[name]:.12f},  J2/3={J2[name]/3:.12f}")
print(f"{'eps':>10} {'M':>4} {'ratio':>16} {'[ratio-kA]/eps^2':>18}")
for M in [20, 60, 120]:
    for eps in [0.01, 0.005, 0.002, 0.001]:
        r = compute_kappa(k, eps, R_f, Rp_f, Rpp_f, N=20000, M=M)
        ratio = r['kappa_eps'] / r['rho_eps']
        coeff = (ratio - ref) / eps ** 2
        print(f"{eps:10.4f} {M:4d} {ratio:16.12f} {coeff:18.12f}")
    print()
