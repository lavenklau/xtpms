"""Allen-Cahn (Yang-Lee-Kim) phase-field with an enclosed-volume constraint.

  phi_t = eps*Lap(phi) - W'(phi)/eps + lambda(t),   W = phi^2 (1-phi)^2 / 4
  lambda(t) chosen so that the mean of phi stays at the target volume fraction.

Initial condition: the three-cylinder cross union  f = min(P,Q,R)  with
P = sqrt((y-pi)^2+(z-pi)^2)-R  (coords in [0,2pi] for the period-2 cell).
Isosurface phi=0.5 -> OBJ (padded periodically so it is closed).

usage: pf.py R frac out.obj [N] [maxiter] [eps]
"""
import sys
import numpy as np
from skimage import measure

L = 2.0


def cross_field(N, R):
    x = np.arange(N) * (2 * np.pi / N)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    Xc, Yc, Zc = X - np.pi, Y - np.pi, Z - np.pi
    P = np.sqrt(Yc ** 2 + Zc ** 2) - R
    Q = np.sqrt(Xc ** 2 + Zc ** 2) - R
    Rr = np.sqrt(Xc ** 2 + Yc ** 2) - R
    m1 = 0.5 * (P + Q - np.abs(P - Q))
    return 0.5 * (m1 + Rr - np.abs(m1 - Rr))


def wp(p):
    return 0.5 * p * (1 - p) * (1 - 2 * p)


def main():
    R = float(sys.argv[1])
    frac = float(sys.argv[2])
    out = sys.argv[3]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    maxitr = int(sys.argv[5]) if len(sys.argv) > 5 else 40000
    h = L / N
    eps = float(sys.argv[6]) if len(sys.argv) > 6 else 1.5 * h
    dt = float(sys.argv[7]) if len(sys.argv) > 7 else 0.05

    import os
    if os.environ.get("PF_INIT") == "sphere":
        # start from a ball of the requested volume (thin crosses dissolve at very low
        # fraction: the tube radius is below the critical nucleus size)
        rphys = (3.0 * frac * L ** 3 / (4.0 * np.pi)) ** (1.0 / 3.0)
        x = np.arange(N) * (2 * np.pi / N)
        X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
        rr = np.sqrt((X - np.pi) ** 2 + (Y - np.pi) ** 2 + (Z - np.pi) ** 2)
        phi = 0.5 * (1.0 - np.tanh((rr - rphys * np.pi) / (np.sqrt(2) * eps)))
        print("sphere init r_phys %.4f  mean %.5f (target %.5f)" % (rphys, phi.mean(), frac))
    else:
        import os as _os
        if _os.environ.get("PF_FIELD") == "iwp":
            from iwp_field import iwp_field
            f = iwp_field(N, R)
        else:
            f = cross_field(N, R)
        lo, hi = -6 * eps, 6 * eps
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            m = (0.5 * (1.0 - np.tanh((f - mid) / (np.sqrt(2) * eps)))).mean()
            if m < frac:
                lo = mid
            else:
                hi = mid
        s = 0.5 * (lo + hi)
        phi = 0.5 * (1.0 - np.tanh((f - s) / (np.sqrt(2) * eps)))
    print("init mean %.5f (target %.5f)  eps %.4f dt %.4f N %d" % (phi.mean(), frac, eps, dt, N))

    k = 2 * np.pi * np.fft.fftfreq(N, d=h)
    KX, KY, KZ = np.meshgrid(k, k, k, indexing="ij")
    K2 = (KX ** 2 + KY ** 2 + KZ ** 2)
    denom = 1.0 + dt * eps * K2

    prev = phi.copy()
    for it in range(1, maxitr + 1):
        lam = (frac - phi.mean()) / dt + wp(phi).mean() / eps
        rhs = phi - dt * (wp(phi) / eps - lam)
        phi = np.fft.ifftn(np.fft.fftn(rhs) / denom).real
        np.clip(phi, 0.0, 1.0, out=phi)
        if it % 200 == 0:
            d = np.abs(phi - prev).max()
            print("iter %6d  mean %.6f  dmax %.3e" % (it, phi.mean(), d), flush=True)
            if d < 1e-10 and it > 2000:
                print("converged at", it)
                break
            prev = phi.copy()

    ph = np.pad(phi, 1, mode="wrap")
    verts, faces, _, _ = measure.marching_cubes(ph, level=0.5, spacing=(h, h, h))
    verts = verts - h
    verts = np.mod(verts, L)
    with open(out, "w") as fh:
        for v in verts:
            fh.write("v %.6f %.6f %.6f\n" % (v[0], v[1], v[2]))
        for t in faces:
            fh.write("f %d %d %d\n" % (t[0] + 1, t[1] + 1, t[2] + 1))
    print("wrote", out, len(verts), "v", len(faces), "f  mean %.5f  frac_gt05 %.4f  phi min/max %.3f %.3f" % (phi.mean(), (phi>0.5).mean(), phi.min(), phi.max()))


if __name__ == "__main__":
    main()
