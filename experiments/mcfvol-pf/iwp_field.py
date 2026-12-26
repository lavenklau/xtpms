"""I-WP-like skeletal field: union of 4 cylinders along the body diagonals of the cube.

Field in [0,2pi)^3 (2pi-periodic).  For each body diagonal the squared
distance to the (periodic) line is written with chord functions
      2 - 2 cos(a)  ~=  a^2
so the whole thing stays periodic without images.

usage (import): iwp_field(N, R)  -> distance field, solid where f<0 (tube radius R)
       (CLI):   python iwp_field.py R frac
"""
import sys
import numpy as np


def chord(t):
    return 2.0 - 2.0 * np.cos(t)


def iwp_field(N, R):
    x = np.arange(N) * (2 * np.pi / N)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    A = chord(X - Y)
    B = chord(X - Z)
    C = chord(Y - Z)
    D = chord(X + Z)
    E = chord(X + Y)
    # diagonals: (1,1,1): A,B,C | (1,1,-1): A,D | (1,-1,1): E,B | (-1,1,1): C,E
    d1 = (A + B + C) / 3.0
    d2 = (A + D) / 3.0
    d3 = (E + B) / 3.0
    d4 = (C + E) / 3.0
    m12 = 0.5 * (d1 + d2 - np.abs(d1 - d2))
    m34 = 0.5 * (d3 + d4 - np.abs(d3 - d4))
    return 0.5 * (m12 + m34 - np.abs(m12 - m34)) - R * R


def bisect_R(frac, N=128):
    lo, hi = 0.0, 3.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if (iwp_field(N, mid) < 0).mean() < frac:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


if __name__ == "__main__":
    R, frac = float(sys.argv[1]), float(sys.argv[2])
    print(frac, R)
