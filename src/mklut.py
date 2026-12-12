# exact Schwarzschild deflection LUT: f(b) = alpha_exact(b) / (4M/b), log-spaced b in [b_c*(1+1e-4), 5000] M
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
bc = 3 * np.sqrt(3)
def alpha(b):
    r0 = brentq(lambda r: r**3 - b * b * (r - 2), 3.0, b + 3)
    # u = 1/r: dphi/du = 1/sqrt(1/b^2 - u^2 (1-2u)); substitute u = u0 (1 - t^2)
    u0 = 1 / r0
    g = lambda u: 1 / b**2 - u * u * (1 - 2 * u)
    I, _ = quad(lambda t: 2 * u0 * t / np.sqrt(max(g(u0 * (1 - t * t)), 1e-300)), 0, 1, limit=500, epsabs=1e-13, epsrel=1e-12)
    return 2 * I - np.pi
N = 1024
lb = np.linspace(np.log(bc * 1.0001), np.log(5000.0), N)
f = np.array([alpha(np.exp(x)) / (4 / np.exp(x)) for x in lb])
np.save('../data/schw_lut.npy', np.stack([lb, f]).astype(np.float64))
print(f[:3], f[-3:], 'check b=50:', alpha(50.0), '(PN', 4 / 50 * (1 + 15 * np.pi / 16 / 50), ')')
