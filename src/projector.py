# Kerr black-hole caustic projector: per-frame lens design + P3M forward photon tracing.
import math, time, numpy as np, torch, torch.nn.functional as Fn
from PIL import Image
import lens as L, proj as P, p3m

H, W = 480, 640          # lens aperture (= beam) in lens px; screen shows the same area
PAD = 320                # band of outer mass around the aperture
B = 8                    # outer-mass block size (lens px)
THE = 0.4                # Einstein radius of every hole (lens px)
SHADOW = 0.08            # shadow radius / Einstein radius
FLOOR = 0.06             # irradiance floor of the dark parts in the design target
FIT_TOL = 0.8            # px rms: continue the external-band fit until below this
FIT_MAX = 300


class Projector:
    def __init__(self, n_seed_cap=24_000_000, seed=1, the=None, jit=0.8):
        self.ma = P.MA(H, W)
        self.Hb, self.Wb = H + 2 * PAD, W + 2 * PAD
        self.field = p3m.Field(self.Hb, self.Wb, h=1 / 3, sigma=0.4)
        self.w_out = None
        rng = np.random.default_rng(seed)
        self.seeds = P.r2_seeds(n_seed_cap)
        self.jit = rng.uniform(-0.5, 0.5, (n_seed_cap, 2)) * jit
        if the is not None: self.the = the
        else: self.the = THE
        self.bucket = rng.integers(0, 64, n_seed_cap)
        self.spa = rng.uniform(-np.pi, np.pi, n_seed_cap)
        self.a = p3m.A_B[self.bucket // 8]; self.iota = p3m.I_B[self.bucket % 8]
        self.m = math.pi * self.the**2
        self.mab = P.MA(self.Hb, self.Wb)
        self.inside = torch.zeros(self.Hb, self.Wb, device=L.DEV, dtype=torch.bool)
        self.inside[PAD:PAD + H, PAD:PAD + W] = True

    @staticmethod
    def clean(f):
        """Remove the source's corner logo box (rows 3-45, cols 3-98) and the grey 1-px left border by
        blending the nearest clean row below and column to the right."""
        f = f.copy()
        f[:, 0] = f[:, 1]
        r0, r1, c0, c1 = 2, 46, 2, 99
        below = f[r1, c0:c1][None, :]; right = f[r0:r1, c1][:, None]
        wy = (np.arange(r0, r1)[:, None] - r0 + 1) / (r1 - r0 + 1); wx = (np.arange(c0, c1)[None, :] - c0 + 1) / (c1 - c0 + 1)
        f[r0:r1, c0:c1] = (below * wy * (1 - wx) + right * wx * (1 - wy)) / np.maximum(wy * (1 - wx) + wx * (1 - wy), 1e-6)
        f[:r0, :c1] = f[r0:r0 + 1, :c1]
        return f

    def target(self, k):
        a = Image.fromarray((self.clean(L.load_src(k)) * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS)
        return torch.tensor(np.asarray(a), dtype=torch.float32, device=L.DEV) / 255

    def design(self, k, fit_iters=120):
        tg = self.target(k)
        T, rho = P.design(tg, self.ma)
        alpha, kappa = P.lens_fields(T)
        kin = kappa.clamp_min(0)
        big0 = torch.zeros(self.Hb, self.Wb, device=L.DEV); big0[PAD:PAD + H, PAD:PAD + W] = kin
        a_in = P.iso_deflection(big0)[:, PAD:PAD + H, PAD:PAD + W]
        tgt = (alpha - a_in).detach()
        if self.w_out is None:
            self.w_out = torch.full((self.Hb // B, self.Wb // B), math.log(math.exp(2.0) - 1), device=L.DEV)
            fit_iters = max(fit_iters, 300)
        w = self.w_out.clone().requires_grad_(True)
        opt = torch.optim.Adam([w], lr=0.05)
        mask = (~self.inside).float()
        it = 0
        while True:                                   # adaptive: at least fit_iters, continue until rms <= FIT_TOL (max FIT_MAX)
            ko = Fn.softplus(w).repeat_interleave(B, 0).repeat_interleave(B, 1) * mask
            a = P.iso_deflection(ko)[:, PAD:PAD + H, PAD:PAD + W]
            loss = (a - tgt).pow(2).sum(0).mean()
            opt.zero_grad(); loss.backward(); opt.step(); it += 1
            if it >= fit_iters and (it >= FIT_MAX or (it % 20 == 0 and float(loss.detach().sqrt()) <= FIT_TOL)): break
        self.fit_its = it
        self.w_out = w.detach()
        ko = (Fn.softplus(self.w_out).repeat_interleave(B, 0).repeat_interleave(B, 1) * mask).detach()
        self.kbig = big0 + ko
        self.fit_rms = float(loss.detach().sqrt())
        self.tg = tg
        return self.kbig

    def place(self, the_out=1.0):
        """Holes inside the beam aperture (thetaE = self.the) placed by a smooth OT map of fixed seeds onto kappa_in;
        outer-band holes (thetaE = the_out) by Knothe-Rosenblatt on the band. All masses > 0."""
        kin = self.kbig[PAD:PAD + H, PAD:PAD + W]
        m_in = math.pi * self.the**2
        n_in = int(round(float(kin.sum()) / m_in))
        sd = torch.tensor((self.seeds[:n_in] + self.jit[:n_in] / math.sqrt(n_in)) % 1.0, dtype=torch.float32, device=L.DEV)
        rho = kin.clamp_min(0.02 * float(kin.mean())); rho = rho / rho.mean()
        Tm = P.ot_map(rho, self.ma, iters=60, newton=20)
        rc = P.bilinear(Tm, sd[:, 1] * H - 0.5, sd[:, 0] * W - 0.5)
        pin = torch.stack([rc[1] - (W - 1) / 2, (H - 1) / 2 - rc[0]], 1)
        m_in = float(kin.sum()) / n_in
        kout = self.kbig.clone(); kout[PAD:PAD + H, PAD:PAD + W] = 0
        m_out = math.pi * the_out**2
        n_out = int(round(float(kout.sum()) / m_out))
        so = torch.tensor(P.r2_seeds(n_out, seed=0.123), dtype=torch.float32, device=L.DEV)
        pout, m_out = P.place_kr_t(kout, so)
        pos = torch.cat([pin, pout])
        mass = torch.cat([torch.full((n_in,), m_in, device=L.DEV), torch.full((n_out,), m_out, device=L.DEV)])
        thE = (mass / math.pi).sqrt()
        n = n_in + n_out
        self.n, self.n_in, self.n_out = n, n_in, n_out
        self.field.long_range(pos, mass)
        bk = np.concatenate([self.bucket[:n_in], self.bucket[-n_out:]]); spa = np.concatenate([self.spa[:n_in], self.spa[-n_out:]])
        a = np.concatenate([self.a[:n_in], self.a[-n_out:]]); io = np.concatenate([self.iota[:n_in], self.iota[-n_out:]])
        self.field.set_holes(pos, thE, bk, spa, a, io, SHADOW * thE / (3 * math.sqrt(3)))
        self.pos = pos; self.pin = pin

    def shoot(self, Hs, Ws, rays_per_px=3, chunk=1 << 23, lens=True, view=0.97):
        """Uniform beam over the whole aperture; screen shows the central `view` fraction. Returns irradiance (1 = beam)."""
        S = Ws / (W * view)                         # screen px per lens px
        q = rays_per_px
        ny, nx = int(round(H * S * q)), int(round(W * S * q))
        img = torch.zeros(Hs, Ws, device=L.DEV)
        w = 1.0 / (q * q)
        cap_tot = 0.0; inside = 0.0
        rows_per = max(1, chunk // nx)
        jx = (torch.arange(nx, device=L.DEV, dtype=torch.float32) + 0.5) / (S * q) - W / 2
        for r0 in range(0, ny, rows_per):
            r1 = min(ny, r0 + rows_per)
            jy = H / 2 - (torch.arange(r0, r1, device=L.DEV, dtype=torch.float32) + 0.5) / (S * q)
            YY, XX = torch.meshgrid(jy, jx, indexing='ij')
            bx = XX.flatten(); by = YY.flatten()
            if lens:
                al = self.field.sample_long(bx, by)
                sx, sy, cap = self.field.short_range(bx, by)
                ax = al[0] + sx; ay = al[1] + sy
                ww = torch.where(cap, torch.zeros_like(bx), torch.full_like(bx, w))
                cap_tot += float(cap.float().sum())
                ox, oy = (bx - ax) * S, (by - ay) * S
            else:
                ww = torch.full_like(bx, w); ox, oy = bx * S, by * S
            img += P.splat(ox, oy, ww, Hs, Ws)
        self.cap_frac = cap_tot / (ny * nx)
        return img
