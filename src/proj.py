# Kerr black-hole caustic projector.
# Uniform parallel white beam -> thin gravitational lens (positive mass only) -> screen.
# Screen position x' = x - alpha(x).  Design: optimal transport T = grad(phi) (phi convex) from the uniform beam to the
# 180-degree rotated target; the lens map x' = -T(x) then lands on the upright target, with
#   alpha = x + T(x) = grad(|x|^2/2 + phi),  kappa = 1 + Laplacian(phi)/2 >= 1  (positive mass everywhere).
# Coordinates: lens / screen pixels, centred, y up.  Grid arrays are [row, col] with row 0 at the top.
import math, numpy as np, torch, torch.nn.functional as Fn
DEV = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


class MA:
    """Monge-Ampere solver det(I + Hess u) = rho on an H x W rectangle (Neumann via mirror extension)."""
    def __init__(self, H, W):
        self.H, self.W = H, W
        fy = torch.fft.fftfreq(2 * H, device=DEV) * 2 * math.pi
        fx = torch.fft.rfftfreq(2 * W, device=DEV) * 2 * math.pi
        FY, FX = torch.meshgrid(fy, fx, indexing='ij')
        n = FX**2 + FY**2; n[0, 0] = 1
        self.FX, self.FY, self.n = FX, FY, n
        self.filt = torch.stack([(FX**2 - FY**2) / n, 2 * FX * FY / n])

    def mirror(self, a):
        b = torch.cat([a, a.flip(-1)], -1); return torch.cat([b, b.flip(-2)], -2)

    def inv(self, s): return torch.fft.irfft2(s, s=(2 * self.H, 2 * self.W))

    def solve(self, rho, iters=80):
        """rho: [H,W] target density (mean 1). Returns grad u (2,H,W) and Hessian (3,H,W) in pixel units."""
        r = self.mirror(rho)
        lap = r - 1
        for _ in range(iters):
            sp = torch.fft.rfft2(lap)
            ab = self.inv(self.filt * sp)
            upd = torch.sqrt(ab[0]**2 + ab[1]**2 + 4 * r) - 2
            lap = upd - upd.mean()
        pot = -torch.fft.rfft2(lap) / self.n
        FX, FY = self.FX, self.FY
        out = [self.inv(1j * FX * pot), self.inv(1j * FY * pot), self.inv(-FX * FX * pot), self.inv(-FY * FY * pot), self.inv(-FX * FY * pot)]
        return torch.stack([o[:self.H, :self.W] for o in out])   # ux, uy(row direction), uxx, uyy, uxy


def bilinear(a, y, x):
    """a: [C,H,W]; y,x float pixel coords (row, col) tensors of the same shape -> [C,...]."""
    C, H, W = a.shape
    g = torch.stack([(x + 0.5) / W * 2 - 1, (y + 0.5) / H * 2 - 1], -1).reshape(1, 1, -1, 2)
    return Fn.grid_sample(a[None], g, mode='bilinear', padding_mode='border', align_corners=False).reshape(C, *x.shape)


def design(target, ma, floor=0.06, iters=80, newton=30):
    """target: [H,W] upright brightness in [0,1].  Returns T (row,col) in the ROTATED target for each beam cell."""
    rot = target.flip(0).flip(1)
    rho = floor + (1 - floor) * rot
    rho = rho / rho.mean()
    rho = Fn.avg_pool2d(Fn.pad(rho[None, None], (1, 1, 1, 1), mode='replicate'), 3, 1)[0, 0] * 0.5 + rho * 0.5
    return ot_map(rho, ma, iters, newton), rho


def ot_map(rho, ma, iters=80, newton=30):
    """Optimal-transport map from the uniform density to rho (mean 1) on ma's grid: returns (row, col) per cell."""
    H, W = rho.shape
    d = ma.solve(rho, iters)
    ux, uy, uxx, uyy, uxy = d
    Y, X = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32), torch.arange(W, device=DEV, dtype=torch.float32), indexing='ij')
    # map target point y -> y + grad u(y) is uniform; invert by damped Newton: find y with y + grad u(y) = X
    x, y = X.clone(), Y.clone()
    for _ in range(12):                      # damped fixed-point warm start: x = X - grad u(x)
        s = bilinear(d[:2], y, x)
        x = (0.5 * x + 0.5 * (X - s[0])).clamp(0, W - 1); y = (0.5 * y + 0.5 * (Y - s[1])).clamp(0, H - 1)
    for _ in range(newton):
        s = bilinear(d, y, x)
        ex = x + s[0] - X; ey = y + s[1] - Y
        a = 1 + s[2]; b = s[4]; dd = 1 + s[3]
        det = (a * dd - b * b).clamp_min(0.02)
        x = (x - 0.86 * ((dd * ex - b * ey) / det).clamp(-18, 18)).clamp(0, W - 1)
        y = (y - 0.86 * ((a * ey - b * ex) / det).clamp(-18, 18)).clamp(0, H - 1)
    def newton_steps(x, y, n):
        for _ in range(n):
            s = bilinear(d, y, x)
            ex = x + s[0] - X; ey = y + s[1] - Y
            a = 1 + s[2]; b = s[4]; dd = 1 + s[3]
            det = (a * dd - b * b).clamp_min(0.02)
            x = (x - 0.86 * ((dd * ex - b * ey) / det).clamp(-18, 18)).clamp(0, W - 1)
            y = (y - 0.86 * ((a * ey - b * ex) / det).clamp(-18, 18)).clamp(0, H - 1)
        return x, y
    for _ in range(4):                       # repair: restart failed cells from the mean of solved neighbours
        s = bilinear(d[:2], y, x)
        bad = ((x + s[0] - X)**2 + (y + s[1] - Y)**2) > 0.25
        if not bool(bad.any()): break
        good = (~bad).float()[None, None]
        num = Fn.avg_pool2d(torch.stack([x - X, y - Y])[None] * good, 9, 1, 4); den = Fn.avg_pool2d(good, 9, 1, 4).clamp_min(1e-6)
        off = (num / den)[0]
        x = torch.where(bad, (X + off[0]).clamp(0, W - 1), x); y = torch.where(bad, (Y + off[1]).clamp(0, H - 1), y)
        x, y = newton_steps(x, y, 40)
    return torch.stack([y, x])


def lens_fields(T):
    """From the transport map, build the lens deflection alpha (2,H,W in (x right, y up) px) and kappa."""
    _, H, W = T.shape
    Y, X = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float32), torch.arange(W, device=DEV, dtype=torch.float32), indexing='ij')
    cx, cy = (W - 1) / 2, (H - 1) / 2
    bx, by = X - cx, cy - Y                          # beam position, centred, y up
    tx, ty = T[1] - cx, cy - T[0]                    # rotated-target point (centred)
    sx, sy = -tx, -ty                                # screen point (point reflection)
    ax, ay = bx - sx, by - sy                        # alpha = x - x'
    # kappa = div(alpha)/2 by central differences
    dax = torch.zeros_like(ax); day = torch.zeros_like(ay)
    dax[:, 1:-1] = (ax[:, 2:] - ax[:, :-2]) / 2; day[1:-1] = (ay[:-2] - ay[2:]) / 2
    dax[:, 0] = ax[:, 1] - ax[:, 0]; dax[:, -1] = ax[:, -1] - ax[:, -2]      # one-sided at the border (fix: border kappa was 0)
    day[0] = ay[0] - ay[1]; day[-1] = ay[-2] - ay[-1]
    kappa = 0.5 * (dax + day)
    return torch.stack([ax, ay]), kappa


def splat(sx, sy, w, Hs, Ws):
    """Bilinear photon splat of rays at screen coords (centred px, y up) into an Hs x Ws irradiance map."""
    c = sx + (Ws - 1) / 2; r = (Hs - 1) / 2 - sy
    c0 = torch.floor(c); r0 = torch.floor(r); fc = c - c0; fr = r - r0
    c0 = c0.long(); r0 = r0.long()
    img = torch.zeros(Hs * Ws, device=DEV)
    for dr, dc, ww in ((0, 0, (1 - fr) * (1 - fc)), (0, 1, (1 - fr) * fc), (1, 0, fr * (1 - fc)), (1, 1, fr * fc)):
        rr = r0 + dr; cc = c0 + dc
        ok = (rr >= 0) & (rr < Hs) & (cc >= 0) & (cc < Ws)
        img.index_put_(((rr * Ws + cc)[ok],), (w * ww)[ok], accumulate=True)
    return img.reshape(Hs, Ws)


# ---------------- discrete Kerr black holes ----------------
_KSRC = r'''
#include <metal_stdlib>
using namespace metal;
// rays: (x,y) lens px. holes: float4 (cx, cy, thetaE^2, M_px), hole centre already includes O(a) frame-dragging shift.
// shadow: float4 (scx, scy, ex, ey) shadow centre and alpha-axis unit vector; sR: 720 polar radii (units of M) per hole.
kernel void kdefl(device const float* X [[buffer(0)]], device const float* Y [[buffer(1)]],
                  device const float4* holes [[buffer(2)]], device const float4* shd [[buffer(3)]],
                  device const float* sR [[buffer(4)]], device const float* lut [[buffer(5)]],
                  device const float* prm [[buffer(6)]], device float* AX [[buffer(7)]], device float* AY [[buffer(8)]],
                  device float* CAP [[buffer(9)]], uint i [[thread_position_in_grid]]) {
    float x = X[i], y = Y[i];
    int n = int(prm[0]); float lut0 = prm[1], dlut = prm[2], rmax = prm[3];
    float ax = 0, ay = 0, cap = 0;
    for (int j = 0; j < n; j++) {
        float4 h = holes[j];
        float dx = x - h.x, dy = y - h.y;
        float b2 = max(dx*dx + dy*dy, 1e-8f);
        float bM = sqrt(b2) / h.w;
        float f;
        if (bM >= 5000.0f) f = 1.0f + 2.9452431127f / bM;
        else { float q = (log(max(bM, 5.2f)) - lut0) / dlut; q = clamp(q, 0.0f, 1022.999f); int k = int(q); float w = q - k; f = lut[k] * (1 - w) + lut[k + 1] * w; }
        float amp = h.z / b2 * f;
        ax += amp * dx; ay += amp * dy;
        float4 s = shd[j];
        float qx = x - s.x, qy = y - s.y; float r2 = qx*qx + qy*qy; float rm = rmax * h.w;
        if (r2 < rm * rm) {
            float u = qx * s.z + qy * s.w, v = -qx * s.w + qy * s.z;
            int idx = clamp(int((atan2(v, u) + M_PI_F) / (2 * M_PI_F) * 720.0f), 0, 719);
            float R = sR[j * 720 + idx] * h.w;
            if (r2 < R * R) cap = 1;
        }
    }
    AX[i] = ax; AY[i] = ay; CAP[i] = cap;
}
'''
_klib = None


class Holes:
    """N Kerr black holes: positions (centred lens px, y up), Einstein radii, spins, spin orientation."""
    def __init__(self, pos, thE, a, iota, spa, shadow_ratio):
        import lens as L
        self.n = len(thE)
        self.pos, self.thE, self.a, self.iota, self.spa = pos, thE, a, iota, spa
        self.mpx = shadow_ratio * thE / (3 * math.sqrt(3))        # 1 M in px (shadow radius = shadow_ratio * thetaE)
        # shadow tables per distinct (a, iota) bucket to save time
        self.sR = np.zeros((self.n, 720), np.float32); self.sc = np.zeros(self.n, np.float32)
        cache = {}
        for i in range(self.n):
            key = (round(float(a[i]), 3), round(float(max(iota[i], 0.05)), 2))
            if key not in cache: cache[key] = L.shadow_polar(key[0], key[1])
            self.sc[i], self.sR[i] = cache[key]
        self.rmax = float(self.sR.max())

    def deflect(self, X, Y):
        import lens as L
        global _klib
        if _klib is None: _klib = torch.mps.compile_shader(_KSRC)
        ea = np.stack([np.cos(self.spa), np.sin(self.spa)], 1)
        disp = (self.a * np.sin(self.iota) * self.mpx)[:, None] * ea
        hc = self.pos + disp
        sc = self.pos + (self.sc * self.mpx)[:, None] * ea
        f = lambda v: torch.tensor(np.ascontiguousarray(v, dtype=np.float32), device=DEV)
        holes = f(np.concatenate([hc, (self.thE**2)[:, None], self.mpx[:, None]], 1))
        shd = f(np.concatenate([sc, ea], 1))
        prm = f([self.n, L.LUT_LB[0], L.LUT_LB[1] - L.LUT_LB[0], self.rmax])
        X = X.contiguous(); Y = Y.contiguous()
        AX = torch.empty_like(X); AY = torch.empty_like(X); CAP = torch.empty_like(X)
        _klib.kdefl(X, Y, holes, shd, f(self.sR), L.LUT_F, prm, AX, AY, CAP)
        return AX, AY, CAP > 0


def iso_deflection(kappa):
    """Deflection (2,H,W; x right, y up) of the mass kappa*cell inside the grid only (isolated, FFT with 2x padding)."""
    H, W = kappa.shape
    P, Q = 2 * H, 2 * W
    gy = torch.arange(P, device=DEV, dtype=torch.float32); gy = torch.where(gy >= H, gy - P, gy)
    gx = torch.arange(Q, device=DEV, dtype=torch.float32); gx = torch.where(gx >= W, gx - Q, gx)
    GY, GX = torch.meshgrid(gy, gx, indexing='ij')
    R2 = GX**2 + GY**2; R2[0, 0] = 1e30
    kx = GX / R2 / math.pi; ky = -GY / R2 / math.pi            # y up: row offset +1 = y offset -1
    pad = torch.zeros(P, Q, device=DEV); pad[:H, :W] = kappa
    D = torch.fft.rfft2(pad)
    ax = torch.fft.irfft2(D * torch.fft.rfft2(kx), s=(P, Q))[:H, :W]
    ay = torch.fft.irfft2(D * torch.fft.rfft2(ky), s=(P, Q))[:H, :W]
    return torch.stack([ax, ay])


def place_holes(kappa, n, rng, jitter=0.5):
    """Equal-mass holes whose number density follows kappa (stratified inverse-CDF sampling). Returns centred px (y up), m."""
    k = kappa.clamp_min(0).cpu().numpy().astype(np.float64)
    H, W = k.shape
    tot = k.sum()
    rows = k.sum(1); cdf_r = np.concatenate([[0], np.cumsum(rows)]) / tot
    g = int(round(math.sqrt(n * H / W))); gw = int(math.ceil(n / g))
    pts = []
    for i in range(g):
        u = (i + 0.5 + jitter * (rng.random() - 0.5)) / g
        r = np.interp(u, cdf_r, np.arange(H + 1))
        ri = min(int(r), H - 1)
        row = k[ri]; cdf_c = np.concatenate([[0], np.cumsum(row)]); cdf_c /= cdf_c[-1]
        m = gw
        v = (np.arange(m) + 0.5 + jitter * (rng.random(m) - 0.5)) / m
        c = np.interp(v, cdf_c, np.arange(W + 1))
        pts.append(np.stack([c, np.full(m, r)], 1))
    p = np.concatenate(pts)[:n]
    pos = np.stack([p[:, 0] - 0.5 - (W - 1) / 2, (H - 1) / 2 - (p[:, 1] - 0.5)], 1)
    return pos, tot / len(p)


def r2_seeds(n, seed=0.5):
    g = 1.32471795724474602596
    a1, a2 = 1 / g, 1 / g**2
    i = np.arange(1, n + 1)
    return np.stack([(seed + a1 * i) % 1, (seed + a2 * i) % 1], 1)


def place_kr(kappa, seeds):
    """Knothe-Rosenblatt map of fixed quasi-random seeds (u,v in [0,1)) to the density kappa -> centred px (y up)."""
    k = kappa.clamp_min(0).cpu().numpy().astype(np.float64)
    H, W = k.shape
    rows = k.sum(1); cr = np.concatenate([[0], np.cumsum(rows)]); tot = cr[-1]; cr /= tot
    r = np.interp(seeds[:, 1], cr, np.arange(H + 1))
    ri = np.clip(r.astype(int), 0, H - 1)
    cc = np.concatenate([np.zeros((H, 1)), np.cumsum(k, 1)], 1); cc /= np.maximum(cc[:, -1:], 1e-300)
    # vectorised interp per row
    flat = (cc + np.arange(H)[:, None]).ravel()                 # monotone across rows
    q = seeds[:, 0] + ri
    j = np.searchsorted(flat, q, side='right') - 1
    j = np.clip(j, 0, flat.size - 2)
    col = j % (W + 1); x0 = flat[j]; x1 = flat[j + 1]
    c = col + np.where(x1 > x0, (q - x0) / np.maximum(x1 - x0, 1e-300), 0)
    c = np.clip(c, 0, W)
    pos = np.stack([c - 0.5 - (W - 1) / 2, (H - 1) / 2 - (r - 0.5)], 1)
    return pos, tot / len(seeds)


def place_kr_t(kappa, seeds):
    """GPU Knothe-Rosenblatt placement. seeds: torch (N,2) in [0,1). Returns centred px (y up) torch, mass per hole."""
    k = kappa.clamp_min(0).float()
    H, W = k.shape
    rows = k.sum(1)
    cr = torch.cat([torch.zeros(1, device=k.device), torch.cumsum(rows, 0)]); tot = float(cr[-1]); cr = cr / cr[-1]
    u, v = seeds[:, 0].contiguous(), seeds[:, 1].contiguous()
    j = (torch.searchsorted(cr, v, right=True) - 1).clamp(0, H - 1)
    r = j.float() + (v - cr[j]) / (cr[j + 1] - cr[j]).clamp_min(1e-12)
    ri = r.long().clamp(0, H - 1)
    cc = torch.cat([torch.zeros(H, 1, device=k.device), torch.cumsum(k, 1)], 1)
    cc = cc / cc[:, -1:].clamp_min(1e-30)
    flat = (cc + torch.arange(H, device=k.device, dtype=torch.float32)[:, None]).reshape(-1).contiguous()
    q = (u + ri.float()).contiguous()
    jj = (torch.searchsorted(flat, q, right=True) - 1).clamp(0, flat.numel() - 2)
    col = jj % (W + 1); x0 = flat[jj]; x1 = flat[jj + 1]
    c = (col.float() + torch.where(x1 > x0, (q - x0) / (x1 - x0).clamp_min(1e-12), torch.zeros_like(q))).clamp(0, W)
    pos = torch.stack([c - 0.5 - (W - 1) / 2, (H - 1) / 2 - (r - 0.5)], 1)
    return pos, tot / seeds.shape[0]
