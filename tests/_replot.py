#!/usr/bin/env python3
"""Regenerate convergence plot — matching asymptotic_plot style."""
import sys
sys.path.insert(0, '/opt/data/paper-tpms-heat/xtpms/tests')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rev_surface_mesh import SURFACES, ADC_REF, generate_mesh, compute_resolution

import csv
csv_path = '/opt/data/paper-tpms-heat/xtpms/tests/convergence_results/convergence_data.csv'
rows = []
with open(csv_path) as f:
    for r in csv.DictReader(f):
        rows.append(r)

period = 2.0
results = {}
for r in rows:
    name = r['surface']
    target_h = float(r['target_h'])
    error = abs(float(r['kA_11']) - ADC_REF[name])
    surf = SURFACES[name]
    N_x, N_theta = compute_resolution(surf, target_h)
    mesh = generate_mesh(surf, N_x, N_theta)
    v, f_arr = mesh.vertices, mesh.faces
    e0 = v[f_arr[:,1]]-v[f_arr[:,0]]; e0 = e0-period*np.round(e0/period); e0 = np.linalg.norm(e0,axis=1)
    e1 = v[f_arr[:,2]]-v[f_arr[:,1]]; e1 = e1-period*np.round(e1/period); e1 = np.linalg.norm(e1,axis=1)
    e2 = v[f_arr[:,0]]-v[f_arr[:,2]]; e2 = e2-period*np.round(e2/period); e2 = np.linalg.norm(e2,axis=1)
    diagonals = np.where(np.arange(len(f_arr))%2==0, e2, e0)
    h_max = float(np.max(diagonals))
    if name not in results:
        results[name] = []
    results[name].append((h_max, error))

fig, ax = plt.subplots(figsize=(8, 6))
colors = {'k1pi': '#0072B2', 'k2pi': '#D55E00', 'k3pi': '#009E73'}
labels = {'k1pi': r'$k = \pi$', 'k2pi': r'$k = 2\pi$', 'k3pi': r'$k = 3\pi$'}

for name, data in results.items():
    data_sorted = sorted(data, key=lambda x: x[0], reverse=True)
    hs = np.array([d[0] for d in data_sorted])
    errs = np.array([d[1] for d in data_sorted])
    ax.loglog(hs, errs, 'o-', color=colors[name], label=labels[name],
              markersize=6, linewidth=1.5)

# Reference slope: O(h^2)
h_mid = 0.05
ref_h = np.array([0.5, 0.01])
if results.get('k1pi'):
    k1_hs = np.array([d[0] for d in sorted(results['k1pi'], key=lambda x: x[0])])
    k1_errs = np.array([d[1] for d in sorted(results['k1pi'], key=lambda x: x[0])])
    e0_ref = np.interp(h_mid, k1_hs, k1_errs)
    scale = e0_ref / (h_mid ** 2)
    ax.loglog(ref_h, scale * ref_h**2, 'k--', alpha=0.4, linewidth=1)
    ax.text(0.08, scale * 0.08**2 * 1.5, r'$O(h^2)$', fontsize=12, alpha=0.6)

ax.set_xlabel(r'Mesh size $h$', fontsize=13)
ax.set_ylabel(r'$|\kappa_A^h - \kappa_A|$', fontsize=13)
ax.set_title(r'Discrete ADC convergence', fontsize=14)
ax.legend(fontsize=12, loc='lower right')
ax.grid(True, which='both', alpha=0.3)
ax.invert_xaxis()

plt.tight_layout()
plot_path = '/opt/data/paper-tpms-heat/xtpms/tests/convergence_results/convergence_plot.png'
plt.savefig(plot_path, dpi=200)
print("Saved:", plot_path)
