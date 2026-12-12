# P3M deflection for millions of equal-mass Kerr black holes (lens px units, centred, y up).
#   alpha(x) = alpha_long(x) + sum_{|x-x_i|<rc} thetaE^2 d/|d|^2 [ f(|d|/M) - (1 - exp(-|d|^2 / 2 sigma^2)) ]
# alpha_long = deflection of the Gaussian(sigma)-smoothed hole density (CIC deposit + FFT), exact identity in 2D.
# f = exact Schwarzschild deflection / weak-field value (LUT). Frame dragging O(a): hole centre shifted by a M sin(iota).
# Rays inside the Bardeen critical curve of a hole are captured.
import math, numpy as np, torch, torch.nn.functional as Fn
import lens as L
DEV = L.DEV

_SRC = r'''
#include <metal_stdlib>
using namespace metal;
kernel void short_range(device const float* X [[buffer(0)]], device const float* Y [[buffer(1)]],
    device const float4* hol [[buffer(2)]], device const float4* shd [[buffer(3)]], device const int* bkt [[buffer(4)]],
    device const float* sR [[buffer(5)]], device const int* cstart [[buffer(6)]], device const float* lut [[buffer(7)]],
    device const float* prm [[buffer(8)]], device float* AX [[buffer(9)]], device float* AY [[buffer(10)]], device float* CAP [[buffer(11)]],
    uint i [[thread_position_in_grid]]) {
    float x = X[i], y = Y[i];
    float x0 = prm[0], y0 = prm[1], cs = prm[2]; int ncx = int(prm[3]), ncy = int(prm[4]);
    float rc2 = prm[5] * prm[5], inv2s2 = prm[6], lut0 = prm[7], dlut = prm[8], rmax = prm[9];
    int cx = int(floor((x - x0) / cs)), cy = int(floor((y - y0) / cs));
    float ax = 0, ay = 0, cap = 0;
    for (int dy = -1; dy <= 1; dy++) { int yy = cy + dy; if (yy < 0 || yy >= ncy) continue;
      for (int dx = -1; dx <= 1; dx++) { int xx = cx + dx; if (xx < 0 || xx >= ncx) continue;
        int c = yy * ncx + xx;
        for (int j = cstart[c]; j < cstart[c + 1]; j++) {
            float4 h = hol[j];
            float ddx = x - h.x, ddy = y - h.y; float b2 = ddx*ddx + ddy*ddy;
            if (b2 >= rc2) continue;
            b2 = max(b2, 1e-10f);
            float bM = sqrt(b2) / h.w, f;
            if (bM >= 5000.0f) f = 1.0f + 2.9452431127f / bM;
            else { float q = (log(max(bM, 5.2f)) - lut0) / dlut; q = clamp(q, 0.0f, 1022.999f); int k = int(q); float w = q - k; f = lut[k] * (1 - w) + lut[k + 1] * w; }
            float amp = h.z / b2 * (f - (1.0f - exp(-b2 * inv2s2)));
            ax += amp * ddx; ay += amp * ddy;
            float4 s = shd[j];
            float qx = x - s.x, qy = y - s.y, r2 = qx*qx + qy*qy, rm = rmax * h.w;
            if (r2 < rm * rm) {
                float u = qx * s.z + qy * s.w, v = -qx * s.w + qy * s.z;
                int idx = clamp(int((atan2(v, u) + M_PI_F) / (2 * M_PI_F) * 720.0f), 0, 719);
                float R = sR[bkt[j] * 720 + idx] * h.w;
                if (r2 < R * R) cap = 1;
            }
        }
      }
    }
    AX[i] = ax; AY[i] = ay; CAP[i] = cap;
}
'''
_lib = None

# spin buckets: (a, iota) grid shared by all holes
A_B = np.linspace(0.85, 0.998, 8)
I_B = np.radians(np.linspace(10, 90, 8))
_tabs = None


def spin_tables():
    global _tabs
    if _tabs is None:
        sc = np.zeros(64, np.float32); sR = np.zeros((64, 720), np.float32)
        for ia, a in enumerate(A_B):
            for ii, io in enumerate(I_B):
                c, R = L.shadow_polar(a, io); sc[ia * 8 + ii] = c; sR[ia * 8 + ii] = R
        _tabs = (sc, sR)
    return _tabs


class Field:
    """Big lens domain [x0,x0+Wb) x [y0,y0+Hb) (centred lens px, y up) holding all holes."""
    def __init__(self, Hb, Wb, h=0.5, sigma=0.6, rc_sig=5.0):
        self.Hb, self.Wb, self.h, self.sigma = Hb, Wb, h, sigma
        self.rc = rc_sig * sigma
        self.x0, self.y0 = -Wb / 2, -Hb / 2
        self.mh, self.mw = int(round(Hb / h)), int(round(Wb / h))
        P, Q = 2 * self.mh, 2 * self.mw
        gy = torch.arange(P, device=DEV, dtype=torch.float32); gy = torch.where(gy >= self.mh, gy - P, gy) * h
        gx = torch.arange(Q, device=DEV, dtype=torch.float32); gx = torch.where(gx >= self.mw, gx - Q, gx) * h
        GY, GX = torch.meshgrid(gy, gx, indexing='ij')
        R2 = GX**2 + GY**2; R2[0, 0] = 1e30
        # kernel for a unit point mass per cell: alpha = (1/pi) m d/|d|^2 ; rows go downward -> y = -row
        self.KX = torch.fft.rfft2(GX / R2 / math.pi); self.KY = torch.fft.rfft2(GY / R2 / math.pi)
        fy = torch.fft.fftfreq(P, d=h, device=DEV) * 2 * math.pi; fx = torch.fft.rfftfreq(Q, d=h, device=DEV) * 2 * math.pi
        FY, FX = torch.meshgrid(fy, fx, indexing='ij')
        self.G = torch.exp(-(FX**2 + FY**2) * sigma**2 / 2)
        self.ncx = int(math.ceil(Wb / self.rc)); self.ncy = int(math.ceil(Hb / self.rc))

    def long_range(self, pos, m):
        """pos: (N,2) torch (x,y up). Deposit CIC (mass m each) on mesh (row 0 = top), Gaussian smooth, FFT deflection."""
        c = (pos[:, 0] - self.x0) / self.h - 0.5; r = (self.Hb / 2 - pos[:, 1]) / self.h - 0.5   # mesh coords (cell centres at integer)
        c0 = torch.floor(c); r0 = torch.floor(r); fc = c - c0; fr = r - r0; c0 = c0.long(); r0 = r0.long()
        grid = torch.zeros(self.mh * self.mw, device=DEV)
        for dr, dc, w in ((0, 0, (1 - fr) * (1 - fc)), (0, 1, (1 - fr) * fc), (1, 0, fr * (1 - fc)), (1, 1, fr * fc)):
            rr = r0 + dr; cc = c0 + dc; ok = (rr >= 0) & (rr < self.mh) & (cc >= 0) & (cc < self.mw)
            grid.index_put_(((rr * self.mw + cc)[ok],), (m * w)[ok], accumulate=True)
        pad = torch.zeros(2 * self.mh, 2 * self.mw, device=DEV); pad[:self.mh, :self.mw] = grid.reshape(self.mh, self.mw)
        D = torch.fft.rfft2(pad) * self.G
        ax = torch.fft.irfft2(D * self.KX, s=pad.shape)[:self.mh, :self.mw]
        ay = -torch.fft.irfft2(D * self.KY, s=pad.shape)[:self.mh, :self.mw]
        self.along = torch.stack([ax, ay])     # (2, mh, mw), mesh row 0 = top

    def sample_long(self, X, Y):
        gx = (X - self.x0) / self.Wb * 2 - 1; gy = (self.Hb / 2 - Y) / self.Hb * 2 - 1
        g = torch.stack([gx, gy], -1).reshape(1, 1, -1, 2)
        return Fn.grid_sample(self.along[None], g, mode='bicubic', padding_mode='border', align_corners=False).reshape(2, -1)

    def set_holes(self, pos, thE, bucket, spa, a, iota, mpx):
        """Sort holes into cells; build GPU arrays. pos (N,2) torch; others numpy/torch (N,)."""
        global _lib
        if _lib is None: _lib = torch.mps.compile_shader(_SRC)
        sc_tab, sR_tab = spin_tables()
        N = pos.shape[0]
        f = lambda v: torch.as_tensor(v, dtype=torch.float32, device=DEV)
        ea = torch.stack([torch.cos(f(spa)), torch.sin(f(spa))], 1)
        mp = f(mpx) * torch.ones(N, device=DEV)
        thE = f(thE) * torch.ones(N, device=DEV)
        hc = pos + (f(a) * torch.sin(f(iota)) * mp)[:, None] * ea
        sc = pos + (f(sc_tab)[torch.as_tensor(bucket, device=DEV).long()] * mp)[:, None] * ea
        cx = ((hc[:, 0] - self.x0) / self.rc).floor().clamp(0, self.ncx - 1).long()
        cy = ((hc[:, 1] - self.y0) / self.rc).floor().clamp(0, self.ncy - 1).long()
        cid = cy * self.ncx + cx
        order = torch.argsort(cid)
        cid = cid[order]
        counts = torch.bincount(cid, minlength=self.ncx * self.ncy)
        cstart = torch.zeros(self.ncx * self.ncy + 1, dtype=torch.int32, device=DEV); cstart[1:] = torch.cumsum(counts, 0).int()
        the2 = thE**2
        self.hol = torch.cat([hc, the2[:, None], mp[:, None]], 1)[order].contiguous()
        self.shd = torch.cat([sc, ea], 1)[order].contiguous()
        self.bkt = torch.as_tensor(bucket, device=DEV).int()[order].contiguous()
        self.sR = f(sR_tab).contiguous(); self.cstart = cstart.contiguous()
        self.rmax = float(sR_tab.max())

    def short_range(self, X, Y):
        prm = torch.tensor([self.x0, self.y0, self.rc, self.ncx, self.ncy, self.rc, 1 / (2 * self.sigma**2),
                            L.LUT_LB[0], L.LUT_LB[1] - L.LUT_LB[0], self.rmax], dtype=torch.float32, device=DEV)
        X = X.contiguous(); Y = Y.contiguous()
        AX = torch.empty_like(X); AY = torch.empty_like(X); CAP = torch.empty_like(X)
        _lib.short_range(X, Y, self.hol, self.shd, self.bkt, self.sR, self.cstart, L.LUT_F, prm, AX, AY, CAP)
        return AX, AY, CAP > 0
