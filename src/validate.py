# (1) shadow: exact Kerr null geodesics (kerr.c, BL coords, DP5(4)) vs Bardeen critical curve used in the render
# (2) deflection: exact equatorial Kerr deflection angle vs the render's weak/intermediate-field formula
import subprocess, json, numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from lens import bardeen, schw_f, DEV as L_DEV
import torch
res = {'shadow': {}, 'deflection': {}}
for a, thd in [(0.85, 60), (0.92, 85), (0.99, 88), (0.998, 45)]:
    out = subprocess.run(['./kerr', 'edge', str(a), str(thd), '1e6', '72'], capture_output=True, text=True).stdout
    P = np.array([[float(x) for x in l.split()[1:]] for l in out.strip().splitlines()])
    al, be = bardeen(a, np.radians(thd), 200001)
    A = np.stack([-al, be], 1); B0, B1 = A[:-1], A[1:]; dv = B1 - B0; L2 = (dv**2).sum(1) + 1e-300
    def segd(q):
        t = np.clip(((q - B0) * dv).sum(1) / L2, 0, 1); return np.min(np.linalg.norm(B0 + t[:, None] * dv - q, axis=1))
    d = np.array([segd(p) for p in P])
    res['shadow'][f'a={a},inc={thd}'] = dict(max_dev_M=float(d.max()), mean_dev_M=float(d.mean()), n=len(P))
    print(a, thd, d.max())
# exact equatorial deflection (E=1, L=b*s, s=+1 prograde, -1 retrograde): phi'(r)/r'(r) integral
def exact(a, b, s):
    Lz = s * b
    R = lambda r: (r * r + a * a - a * Lz)**2 - (r * r - 2 * r + a * a) * (Lz - a)**2
    # turning point: largest root of R
    rs = np.linspace(1.5, b + 5, 20000); v = R(rs); i = np.where(v < 0)[0].max()
    r0 = brentq(R, rs[i], rs[i + 1])
    def f(u):   # r = r0/(1-u^2)... use r = r0 + t^2 substitution for the sqrt singularity: dr = 2t dt
        return 0
    def integrand(t):
        r = r0 / (1 - t * t); dr = 2 * r0 * t / (1 - t * t)**2
        D = r * r - 2 * r + a * a
        num = a * (r * r + a * a - a * Lz) / D + (Lz - a)
        return num / np.sqrt(max(R(r), 1e-300)) * dr
    I, _ = quad(integrand, 0, 1, limit=400, epsabs=1e-12, epsrel=1e-11)
    return abs(2 * I) - np.pi
for a in (0.0, 0.85, 0.998):
    for b in (8, 12, 20, 50, 100, 300):
        for s in ((1, -1) if a else (1,)):
            ex = exact(a, b, s)
            # render formula: 4/b' (1 + 15pi/16 /b'), with effective centre displaced by a (frame dragging):
            bp = b + s * a   # prograde rays see the effective centre farther away -> less deflection
            ap = 4 / bp * float(schw_f(torch.tensor([bp], dtype=torch.float32, device=L_DEV)).cpu())
            res['deflection'][f'a={a},b={b},{"pro" if s > 0 else "retro"}'] = dict(exact=float(ex), model=float(ap), rel_err=float(ap / ex - 1))
            print(a, b, s, ex, ap, ap / ex - 1)
json.dump(res, open('../data/validation.json', 'w'), indent=1)
