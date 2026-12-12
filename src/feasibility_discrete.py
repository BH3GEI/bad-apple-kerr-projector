import sys, time, math, numpy as np, torch
from PIL import Image
import lens as L, proj as P
H, W = 360, 480; S = 2; Hs, Ws = H * S, W * S
ma = P.MA(H, W); k = 3393
tg = torch.tensor(np.asarray(Image.fromarray((L.load_src(k) * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS)), dtype=torch.float32, device=P.DEV) / 255
T, rho = P.design(tg, ma); alpha, kappa = P.lens_fields(T)
kap = kappa.clamp_min(0)
aiso = P.iso_deflection(kap)
Hext = alpha - aiso
print('ext field rms %.2f px, alpha rms %.1f' % (float(Hext.norm(dim=0).pow(2).mean().sqrt()), float(alpha.norm(dim=0).pow(2).mean().sqrt())))
r = 4
yy = (torch.arange(H * r, device=P.DEV) + 0.5) / r - 0.5; xx = (torch.arange(W * r, device=P.DEV) + 0.5) / r - 0.5
YY, XX = torch.meshgrid(yy, xx, indexing='ij')
bx = (XX - (W - 1) / 2).flatten(); by = ((H - 1) / 2 - YY).flatten()
he = P.bilinear(Hext, YY, XX).reshape(2, -1)
w = torch.full_like(bx, S * S / (r * r))
up = torch.nn.functional.interpolate(tg[None, None], (Hs, Ws), mode='bilinear')[0, 0]
def corr(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / (a.norm() * b.norm()))
def blur(a, s): return torch.nn.functional.avg_pool2d(a[None, None], s, s)[0, 0]
rng = np.random.default_rng(0)
outs = []
# continuous reference (iso conv + ext) to check consistency
ai = P.bilinear(aiso, YY, XX).reshape(2, -1)
img = P.splat((bx - ai[0] - he[0]) * S, (by - ai[1] - he[1]) * S, w, Hs, Ws)
print('continuous(iso+ext) corr', corr(img, up)); outs.append(img)
for spec in sys.argv[1:]:
    n, fr = spec.split(':'); n = int(n); fr = float(fr)
    pos, m = P.place_kr(kap * fr, P.r2_seeds(n))
    thE = np.full(n, math.sqrt(m / math.pi))
    hs = P.Holes(pos, thE, rng.uniform(0.85, 0.998, n), np.arccos(rng.uniform(0, 1, n)), rng.uniform(-np.pi, np.pi, n), 0.08)
    t0 = time.time(); ax, ay, cap = hs.deflect(bx, by); torch.mps.synchronize(); dt = time.time() - t0
    sm = P.bilinear(aiso * (1 - fr), YY, XX).reshape(2, -1)
    ww = torch.where(cap, torch.zeros_like(w), w)
    img = P.splat((bx - ax - sm[0] - he[0]) * S, (by - ay - sm[1] - he[1]) * S, ww, Hs, Ws)
    print(n, fr, 'thetaE %.2f px' % thE[0], 'defl %.2fs' % dt, 'corr %.3f' % corr(img, up), 'corr(4x4 blur) %.3f' % corr(blur(img, 4), blur(up, 4)), 'captured %.4f' % float(cap.float().mean()), 'flux_out/in %.4f' % float(img.sum() / w.sum()))
    outs.append(img)
vs = [(o / o.quantile(0.99)).clamp(0, 1).cpu().numpy() for o in outs]
while len(vs) % 2: vs.append(np.zeros_like(vs[0]))
im = np.concatenate([np.concatenate(vs[i:i + 2], 1) for i in range(0, len(vs), 2)], 0)
Image.fromarray((im * 255).astype(np.uint8)).save('../out/dtest.jpg', quality=85)
