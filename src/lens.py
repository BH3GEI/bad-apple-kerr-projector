import os
# Kerr black-hole galaxy lens: cored dark-matter halo (kappa=2 core) + N spinning Kerr black holes.
# Thin-lens equation in main-viewport pixel units (theta, beta in px):
#   beta = theta - alpha_halo(theta) - sum_i alpha_Kerr,i(theta)
# alpha_Kerr,i: weak/intermediate-field Kerr deflection (Schwarzschild 1PN+2PN radial term, spin frame-dragging
# term to O(a) as an effective centre displacement a*M*sin(iota) towards the receding side, Sereno & De Luca 2006),
# rays inside the Bardeen (1973) critical curve are captured (shadow).
import numpy as np, torch, math

SRC = os.environ.get('BA_FRAMES', '../frames/s_%04d.png')
W, H = 2880, 2160          # main viewport (4:3), px
DEV = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
# exact Schwarzschild deflection / (4M/b), log-spaced in b/M (src/mklut.py)
_lut = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/schw_lut.npy'))
LUT_LB = _lut[0]; LUT_F = torch.tensor(_lut[1], dtype=torch.float32, device=DEV)


def schw_f(bM):
    """torch: exact-Schwarzschild correction factor f(b/M)."""
    q = ((bM.clamp_min(5.2).log() - float(LUT_LB[0])) / float(LUT_LB[1] - LUT_LB[0])).clamp(0, 1022.999)
    k = q.long(); w = q - k
    f = LUT_F[k] * (1 - w) + LUT_F[k + 1] * w
    return torch.where(bM >= 5000, 1 + 2.9452431127 / bM, f)


def bardeen(a, th, n=4001):
    """Kerr shadow boundary (alpha, beta) in units of M for observer inclination th (rad)."""
    rm = 2 * (1 + np.cos(2 / 3 * np.arccos(a))); rp = 2 * (1 + np.cos(2 / 3 * np.arccos(-a)))
    r = np.linspace(min(rp, rm), max(rp, rm), n)
    xi = -(r**3 - 3 * r**2 + a * a * r + a * a) / (a * (r - 1))
    eta = r**3 * (4 * a * a - r * (r - 3)**2) / (a * a * (r - 1)**2)
    b2 = eta + a * a * np.cos(th)**2 - xi**2 / np.tan(th)**2
    ok = b2 >= 0
    al = -xi[ok] / np.sin(th); be = np.sqrt(b2[ok])
    return np.concatenate([al, al[::-1], al[:1]]), np.concatenate([be, -be[::-1], be[:1]])


def shadow_polar(a, th, nphi=720):
    """Polar table R(phi) of the shadow boundary about its alpha-midpoint centre c (star-shaped)."""
    al, be = bardeen(a, th)
    c = 0.5 * (al.min() + al.max())
    ang = np.arctan2(be, al - c); rad = np.hypot(al - c, be)
    o = np.argsort(ang); ang, rad = ang[o], rad[o]
    phi = np.linspace(-np.pi, np.pi, nphi, endpoint=False)
    R = np.interp(phi, ang, rad, period=2 * np.pi)
    return c, R


class Galaxy:
    def __init__(self, n=200, seed=7, kappa0=1.9209, rcore=58687.0, period_s=90.0, the0=100.0, rsh0=45.0, trange=(8, 40), heavy=(12, 50, 75)):
        rng = np.random.default_rng(seed)
        self.n = n
        self.kappa0, self.rcore = kappa0, rcore
        self.shear = None
        self.omega = 2 * np.pi / period_s           # solid-body rotation inside the halo core (rad/s)
        self.incl = np.radians(38.0)                # galaxy disc inclination to line of sight
        self.pa = np.radians(20.0)
        # lens length scale: SMBH (M=1) has thetaE=THE0 px and shadow radius ~ RSH0 px
        THE0, RSH0 = the0, rsh0
        self.s = RSH0 / (3 * np.sqrt(3))            # px per M_SMBH
        self.D = (THE0 / self.s)**2 / 4             # effective lens distance in M_SMBH (thetaE^2 = 4 M D s^2)
        # --- black holes: index 0 = central SMBH, rest on two logarithmic spiral arms ---
        r = np.empty(n); ph = np.empty(n); thE = np.empty(n)
        r[0], ph[0], thE[0] = 0.0, 0.0, THE0
        m = n - 1
        arm = rng.integers(0, 2, m)
        t = rng.uniform(0, 1, m) ** 0.8
        rr = 230 + 1450 * t
        k = 0.32                                    # pitch: phi = ln(r/r0)/k
        phi = np.log(rr / 230) / k + np.pi * arm + rng.normal(0, 0.16, m)
        rr = rr * np.exp(rng.normal(0, 0.06, m))
        r[1:], ph[1:] = rr, phi
        thE[1:] = np.exp(rng.uniform(np.log(trange[0]), np.log(trange[1]), m))
        hv = rng.choice(m, heavy[0], replace=False)
        thE[1 + hv] = rng.uniform(heavy[1], heavy[2], heavy[0])
        self.r, self.ph0 = r, ph
        self.M = (thE / THE0) ** 2                  # masses in M_SMBH
        self.thE = thE
        self.a = np.concatenate([[0.99], rng.uniform(0.85, 0.998, m)])
        cosi = np.concatenate([[np.cos(np.radians(88))], rng.uniform(-1, 1, m)])
        self.iota = np.arccos(np.abs(cosi))         # spin inclination to line of sight
        self.spa = np.concatenate([[np.radians(-25)], rng.uniform(-np.pi, np.pi, m)])  # projected spin position angle
        # shadow tables (in units of each hole's M), rotated so Bardeen beta-axis = projected spin axis
        self.sc = np.zeros(n); self.sR = np.zeros((n, 720))
        for i in range(n):
            c, R = shadow_polar(self.a[i], max(self.iota[i], 0.05))
            self.sc[i], self.sR[i] = c, R
        self.kstar = np.pi * (thE**2).sum() / (W * H)   # mean BH convergence over the viewport
        self._t = None

    # projected BH positions (px, relative to main viewport centre; y up) at time t (s)
    def pos(self, t):
        ph = self.ph0 + self.omega * t
        x = self.r * np.cos(ph); y = self.r * np.sin(ph) * np.cos(self.incl)
        c, s = np.cos(self.pa), np.sin(self.pa)
        return np.stack([c * x - s * y, s * x + c * y], 1)

    def tensors(self, t):
        P = self.pos(t)
        sinI = np.sin(self.iota)
        # alpha-axis unit vector in image plane for each hole (perpendicular to projected spin)
        ea = np.stack([np.cos(self.spa), np.sin(self.spa)], 1)
        mpx = self.s * self.M                       # one M of hole i in px
        disp = (self.a * sinI * mpx)[:, None] * ea  # O(a) frame-dragging displacement of the effective centre
        shc = (self.sc * mpx)[:, None] * ea         # shadow centre offset
        f = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device=DEV)
        return dict(P=f(P), thE2=f(self.thE**2), mpx=f(mpx), disp=f(disp), shc=f(shc), ea=f(ea),
                    sR=f(self.sR), rsh=f(self.sR.max(1) * mpx))


_MSL = r'''
#include <metal_stdlib>
using namespace metal;
kernel void defl(device const float* X [[buffer(0)]], device const float* Y [[buffer(1)]],
                 device const float4* holes [[buffer(2)]], device const float* prm [[buffer(3)]],
                 device float* BX [[buffer(4)]], device float* BY [[buffer(5)]], device const float* lut [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    float x = X[i], y = Y[i];
    int n = int(prm[0]); float k0 = prm[1], rc2 = prm[2]; int halo = int(prm[3]); float lut0 = prm[4], dlut = prm[5];
    float bx = x, by = y;
    if (halo) { float r2 = max(x*x + y*y, 1e-6f); float u = r2 / rc2; float kb = k0 * (u < 0.05f ? (1.0f - u * (0.5f - u * (1.0f/3.0f - 0.25f * u))) : log(1.0f + u) / u); bx -= kb * x; by -= kb * y; }
    float ax = 0, ay = 0;
    for (int j = 0; j < n; j++) {
        float4 h = holes[j];
        float dx = x - h.x, dy = y - h.y;
        float b2 = max(dx*dx + dy*dy, 1e-6f);
        float bM = sqrt(b2) / h.w;              // impact parameter in units of this hole's M
        float f;
        if (bM >= 5000.0f) f = 1.0f + 2.9452431127f / bM;
        else { float q = (log(max(bM, 5.2f)) - lut0) / dlut; q = clamp(q, 0.0f, 1022.999f); int k = int(q); float w = q - k; f = lut[k] * (1 - w) + lut[k + 1] * w; }
        float amp = h.z / b2 * f;
        ax += amp * dx; ay += amp * dy;
    }
    BX[i] = bx - ax; BY[i] = by - ay;
}
'''
_lib = None


def deflect_fast(gal, T, X, Y, halo=True, holes=True):
    global _lib
    if _lib is None: _lib = torch.mps.compile_shader(_MSL)
    assert gal.shear is None
    hs = torch.stack([T['P'][:, 0] + T['disp'][:, 0], T['P'][:, 1] + T['disp'][:, 1], T['thE2'], T['mpx']], 1).contiguous()
    prm = torch.tensor([gal.n if holes else 0, float(gal.kappa0), float(gal.rcore)**2, 1 if halo else 0, LUT_LB[0], LUT_LB[1] - LUT_LB[0]], device=DEV, dtype=torch.float32)
    X = X.contiguous(); Y = Y.contiguous(); BX = torch.empty_like(X); BY = torch.empty_like(Y)
    _lib.defl(X, Y, hs, prm, BX, BY, LUT_F)
    return BX, BY


def deflect(gal, T, X, Y, chunk=50, pchunk=1 << 20, halo=True, holes=True):
    """X, Y: flat tensors of image-plane px (y up). Returns beta_x, beta_y (no capture test here)."""
    BX = torch.empty_like(X); BY = torch.empty_like(Y)
    for p0 in range(0, X.numel(), pchunk):
        x = X[p0:p0 + pchunk]; y = Y[p0:p0 + pchunk]
        bx = x.clone(); by = y.clone()
        if halo:   # cored halo kappa0/(1+r^2/rc^2): alpha = <kappa>(<r) * theta (flat core => ~ point reflection)
            r2 = x * x + y * y; rc2 = gal.rcore**2
            kbar = gal.kappa0 * rc2 / r2.clamp_min(1e-6) * torch.log1p(r2 / rc2)
            bx = bx - kbar * x; by = by - kbar * y
            if gal.shear is not None:   # local Taylor terms of the halo potential: shear (g1, g2) + uniform deflection
                g1, g2, a0x, a0y = gal.shear
                bx = bx - (g1 * x + g2 * y + a0x); by = by - (g2 * x - g1 * y + a0y)
        if holes:
            P, thE2, mpx, disp = T['P'], T['thE2'], T['mpx'], T['disp']
            n = P.shape[0]
            for i0 in range(0, n, chunk):
                sl = slice(i0, min(n, i0 + chunk))
                dx = x[None] - (P[sl, 0, None] + disp[sl, 0, None]); dy = y[None] - (P[sl, 1, None] + disp[sl, 1, None])
                b2 = (dx * dx + dy * dy).clamp_min(1e-6)
                amp = thE2[sl, None] / b2 * schw_f(b2.sqrt() / mpx[sl, None])
                bx = bx - (amp * dx).sum(0); by = by - (amp * dy).sum(0)
        BX[p0:p0 + pchunk] = bx; BY[p0:p0 + pchunk] = by
    return BX, BY


def capture_mask(gal, T, w, h, ss, scale, x0=0.0, y0=0.0):
    """Rays inside any hole's Bardeen critical curve are captured. Regular grid (h*ss, w*ss)."""
    cap = torch.zeros(h * ss, w * ss, dtype=torch.bool, device=DEV)
    P = T['P'].cpu().numpy(); shc = T['shc'].cpu().numpy(); rsh = T['rsh'].cpu().numpy(); mpx = T['mpx'].cpu().numpy()
    step = scale / ss
    for i in range(P.shape[0]):
        if rsh[i] < 0.15 * step: continue
        cx = P[i, 0] + shc[i, 0]; cy = P[i, 1] + shc[i, 1]
        # sub-pixel index range in this grid
        ix0 = int(np.floor(((cx - rsh[i]) + W / 2 - x0) / step)); ix1 = int(np.ceil(((cx + rsh[i]) + W / 2 - x0) / step))
        iy0 = int(np.floor((H / 2 - (cy + rsh[i]) - y0) / step)); iy1 = int(np.ceil((H / 2 - (cy - rsh[i]) - y0) / step))
        ix0, iy0 = max(ix0, 0), max(iy0, 0); ix1, iy1 = min(ix1, w * ss), min(iy1, h * ss)
        if ix0 >= ix1 or iy0 >= iy1: continue
        xs = ((torch.arange(ix0, ix1, device=DEV) + 0.5) * step + x0 - W / 2)[None, :]
        ys = (H / 2 - ((torch.arange(iy0, iy1, device=DEV) + 0.5) * step + y0))[:, None]
        ex, ey = T['ea'][i, 0], T['ea'][i, 1]
        qx = xs - cx; qy = ys - cy
        u = qx * ex + qy * ey; v = -qx * ey + qy * ex
        idx = ((torch.atan2(v, u) + math.pi) / (2 * math.pi) * 720).long().clamp(0, 719)
        R = T['sR'][i][idx] * float(mpx[i])
        cap[iy0:iy1, ix0:ix1] |= (u * u + v * v) < R * R
    return cap


def load_src(k):
    from PIL import Image
    a = np.asarray(Image.open(SRC % k).convert('L'), dtype=np.float32) / 255.0
    return a


def source_tensor(k):
    """The physical light source behind the galaxy: Bad Apple frame rotated 180 degrees."""
    a = load_src(k)[::-1, ::-1].copy()
    return torch.tensor(a, device=DEV)[None, None]


def sample(src, bx, by):
    """Sample the source screen (fills W x H px of the source plane, centred); outside = dark vacuum (0)."""
    gx = bx / (W / 2); gy = -by / (H / 2)
    g = torch.stack([gx, gy], -1).reshape(1, 1, -1, 2)
    v = torch.nn.functional.grid_sample(src, g, mode='bilinear', padding_mode='zeros', align_corners=False)
    return v.reshape(-1)


def grid(w, h, ss=1, x0=0, y0=0, scale=1.0):
    """Image-plane px coordinates for an output of w x h pixels covering the main viewport (scale = px per output px)."""
    js = (torch.arange(h * ss, device=DEV, dtype=torch.float32) + 0.5) / ss
    is_ = (torch.arange(w * ss, device=DEV, dtype=torch.float32) + 0.5) / ss
    Y = (H / 2 - (js * scale + y0))[:, None].expand(h * ss, w * ss)
    X = ((is_ * scale + x0) - W / 2)[None, :].expand(h * ss, w * ss)
    return X.reshape(-1), Y.reshape(-1)


def render(gal, T, src, w, h, ss=2, x0=0.0, y0=0.0, scale=None, halo=True, holes=True):
    scale = W / w if scale is None else scale
    X, Y = grid(w, h, ss, x0=x0, y0=y0, scale=scale)
    bx, by = (deflect_fast if DEV.type == 'mps' else deflect)(gal, T, X, Y, halo=halo, holes=holes)
    v = sample(src, bx, by).reshape(h * ss, w * ss)
    if holes:
        v = torch.where(capture_mask(gal, T, w, h, ss, scale, x0, y0), torch.zeros_like(v), v)
    return v.reshape(h, ss, w, ss).mean((1, 3))
