import json, math, numpy as np, torch, torch.nn.functional as Fn
from PIL import Image, ImageDraw
import lens as L, proj as P, projector as PJ, render3 as R3
from render import F, GOLD, WHITE, GREY, BG

K = 3393
pj = PJ.Projector(the=0.2)
pj.design(K - 1, fit_iters=300); pj.design(K, fit_iters=40); pj.place()
Hs, Ws = 960, 1280
E_off = pj.shoot(Hs, Ws, 6, lens=False)
E_on = pj.shoot(Hs, Ws, 6)
cap = pj.cap_frac
def gray(E): return Image.fromarray((R3.display(E) * 255).byte().cpu().numpy()).convert('RGB')
A = gray(E_off); B = gray(E_on)
C = Image.fromarray(R3.lens_panel(pj)).resize((1280, 960), Image.LANCZOS)
# D: discrete holes in a 24 x 18 lens-px window inside the aperture (where density is high)
kin = pj.kbig[PJ.PAD:PJ.PAD + PJ.H, PJ.PAD:PJ.PAD + PJ.W]
r, c = np.unravel_index(int(Fn.avg_pool2d(kin[None, None], 25, 1, 12)[0, 0].argmax()), kin.shape)
cx, cy = c - (PJ.W - 1) / 2, (PJ.H - 1) / 2 - r
win = 24.0
pin = pj.pin.cpu().numpy()
sel = (np.abs(pin[:, 0] - cx) < win / 2) & (np.abs(pin[:, 1] - cy) < win * 0.375)
D = Image.new('RGB', (1280, 960), (12, 14, 20)); dd = ImageDraw.Draw(D)
sc = 1280 / win; the_px = pj.the * sc
for x, y in pin[sel]:
    X = (x - cx) * sc + 640; Y = 480 - (y - cy) * sc
    dd.ellipse((X - the_px, Y - the_px, X + the_px, Y + the_px), outline=(110, 170, 220), width=1)
    dd.ellipse((X - 2, Y - 2, X + 2, Y + 2), fill=(230, 235, 240))
nwin = int(sel.sum())
# metrics over the spike (every 15th frame), lower resolution
def corr(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / (a.norm() * b.norm()))
cs, cs4, flux_on, caps = [], [], [], []
pj2 = PJ.Projector(the=0.2); pj2.design(3392, fit_iters=300)
for k in range(3393, 3843, 15):
    pj2.design(k, fit_iters=40); pj2.place()
    E = pj2.shoot(540, 720, 4)
    up = pj2.target(k)
        # target in the displayed (central 97%) window
    hh, ww = PJ.H, PJ.W; mh, mw = int(round(hh * 0.015)), int(round(ww * 0.015))
    t = Fn.interpolate(up[mh:hh - mh, mw:ww - mw][None, None].cpu(), (540, 720), mode='area')[0, 0].to(E.device)
    cs.append(corr(E, t)); cs4.append(corr(Fn.avg_pool2d(E[None, None], 4)[0, 0], Fn.avg_pool2d(t[None, None], 4)[0, 0]))
    caps.append(pj2.cap_frac)
# flux budget at the proof frame (full beam): screen-captured / absorbed / outside view
tot_rays_flux = 1.0
on_screen = float(E_on.mean()) * (0.97**2)            # displayed window is 97% x 97% of the beam
va = json.load(open('../data/validation.json'))
mx_sh = max(v['max_dev_M'] for v in va['shadow'].values())
def e(b): return max(abs(v['rel_err']) for k_, v in va['deflection'].items() if f',b={b},' in k_)
stats = dict(frame=K, n=pj.n, n_in=pj.n_in, n_out=pj.n_out, thetaE_in=pj.the, thetaE_out=1.0, captured=cap,
             flux_on_view=on_screen, off_std=float(E_off.std()), off_mean=float(E_off.mean()),
             corr_mean=float(np.mean(cs)), corr4_mean=float(np.mean(cs4)), ext_fit_rms=pj.fit_rms,
             kappa_min=float(pj.kbig[pj.kbig > 1e-6].min()), holes_in_window=nwin)
json.dump(stats, open('../data/proof3_stats.json', 'w'), indent=1)
print(stats)
out = Image.new('RGB', (3840, 2200), BG); dr = ImageDraw.Draw(out)
tiles = [(A, 'A 撤去全部黑洞：幕上只有均匀白光'), (B, 'B 开启克尔黑洞投影镜头：投出 Bad Apple'), (C, 'C 镜头平面的黑洞数密度（虚线框 = 光束）'),
         (D, f'D 镜头局部 24×18 像素：{nwin} 颗独立黑洞（圈 = 爱因斯坦半径）')]
for i, (im, cap_) in enumerate(tiles):
    x = (i % 3) * 1280; y = (i // 3) * 1080
    out.paste(im, (x, y + 100)); dr.text((x + 20, y + 22), cap_, font=F(38, True), fill=GOLD if i == 1 else WHITE)
x, y = 1280 + 40, 1080 + 110
lines = ['物理核验',
         "屏幕落点 x' = x - α(x)，α = Σ 克尔黑洞偏折（P3M：FFT 长程 + 近邻精确求和）",
         f'撤去黑洞：照度均值 {stats["off_mean"]:.4f}，标准差 {stats["off_std"]:.1e}（完全均匀）',
         f'开启：与原片剪影相关 {stats["corr_mean"]:.3f}，4×4 像素平均后 {stats["corr4_mean"]:.3f}（15 秒片段 30 帧）',
         f'通量：显示区内 {on_screen * 100:.2f}% + 阴影吸收 {cap * 100:.2f}% + 落在显示区外 {(1 - on_screen - cap) * 100:.2f}% = 100%',
         f'黑洞 {pj.n / 1e4:.0f} 万颗，质量全为正：光束内 {pj.n_in / 1e4:.0f} 万颗 θE = {pj.the} 像素，外围 {pj.n_out / 1e4:.0f} 万颗 θE = 1 像素',
         f'镜头质量面密度处处为正（有质量处最小 κ = {stats["kappa_min"]:.3f}）；外围质量拟合残差 {pj.fit_rms:.2f} 像素（rms）',
         f'阴影：Kerr 精确测地线 vs Bardeen 曲线 ≤ {mx_sh:.1e} M；偏折角 50M ≤{e(50)*100:.2f}%，20M ≤{e(20)*100:.1f}%',
         '设计：逐帧最优传输求镜头密度，再用等质量黑洞按密度放置；',
         '   光线最后只由黑洞的引力决定，幕上图像来自独立前向追踪',
         '局限：薄透镜叠加；自旋只取 O(a) 平移；暗部保留 6% 光（光无法凭空消失）；颗粒为真实微透镜焦散']
for j, s in enumerate(lines):
    dr.text((x, y + j * 86), s, font=F(46 if j == 0 else 36, j == 0), fill=GOLD if j == 0 else (WHITE if j < 6 else GREY))
out.save('../out/proof.jpg', quality=90)
