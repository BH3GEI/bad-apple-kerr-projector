import os
# v3 compositor: Kerr black-hole caustic projector.  Only light: uniform parallel white beam (no pattern).
import sys, subprocess, time, math, numpy as np, torch, torch.nn.functional as Fn
from PIL import Image, ImageDraw
import lens as L, projector as PJ
from render import F, OW, OH, SBX, PW, PH, PX, TOPY, BOTY, BG, WHITE, GREY, GOLD, CYAN, FPS

WHITE_AT = 1.6           # irradiance (in units of the unlensed beam) shown as full white
AUDIO = os.environ.get('BA_AUDIO', '../audio.m4a')


def display(E):
    return ((1 - torch.exp(-1.6 * E)) / (1 - math.exp(-1.6 * WHITE_AT))).clamp(0, 1)


def static_layer(nholes):
    im = Image.new('RGB', (OW - SBX, OH), BG); d = ImageDraw.Draw(im)
    x = 80
    d.text((x, 40), '克尔黑洞投影仪', font=F(80, True), fill=GOLD)
    d.text((x, 140), '纯引力焦散成像', font=F(52), fill=WHITE)
    d.text((x, TOPY + PH + 14), '① 光源：均匀平行白光，无任何图案', font=F(42, True), fill=WHITE)
    y = TOPY + PH + 92
    lines = [('② 光穿过克尔黑洞镜头', WHITE, 44, True),
             (f'   约 {nholes} 万颗，自旋 a = 0.85–0.998', GREY, 38, False),
             ('   黑洞本身不发光', GREY, 38, False),
             ('③ 引力偏折把光聚到亮处、排空暗处', WHITE, 42, True),
             ('   → 幕上投出 Bad Apple', GOLD, 44, True)]
    for s, c, sz, b in lines:
        d.text((x, y), s, font=F(sz, b), fill=c); y += sz + 24
    d.text((x, BOTY - 72), '④ 镜头构型：黑洞分布', font=F(44, True), fill=WHITE)
    y = BOTY + PH + 26
    for i in range(36):                                  # density legend
        c = colormap(torch.tensor([i / 35.0]))[0]
        d.rectangle((x + i * 8, y + 14, x + i * 8 + 8, y + 40), fill=tuple(int(v * 255) for v in c))
    d.text((x + 310, y), '疏 → 密（虚线框 = 光束范围）', font=F(38), fill=GREY)
    for yy in (TOPY, BOTY):
        d.rectangle((x - 3, yy - 3, x + PW + 2, yy + PH + 2), outline=(70, 72, 80), width=3)
    return np.asarray(im).copy()


def colormap(t):
    """dark blue -> cyan -> white (no glow, purely a density map)."""
    t = t.clamp(0, 1)[..., None]
    c0 = torch.tensor([0.05, 0.06, 0.10]); c1 = torch.tensor([0.10, 0.35, 0.60]); c2 = torch.tensor([0.55, 0.85, 0.95]); c3 = torch.tensor([1.0, 1.0, 1.0])
    c0, c1, c2, c3 = [c.to(t.device) for c in (c0, c1, c2, c3)]
    return torch.where(t < 0.4, c0 + (c1 - c0) * (t / 0.4), torch.where(t < 0.8, c1 + (c2 - c1) * ((t - 0.4) / 0.4), c2 + (c3 - c2) * ((t - 0.8) / 0.2)))


def lens_panel(pj):
    """Hole number density on the lens plane (counts per lens px^2), full big grid scaled into the panel."""
    k = pj.kbig
    dens = torch.zeros_like(k)
    # number density = kappa / (mass per hole): inner and outer holes have different masses
    m_in = math.pi * pj.the**2; m_out = math.pi * 1.0**2
    dens = k / m_out
    dens[PJ.PAD:PJ.PAD + PJ.H, PJ.PAD:PJ.PAD + PJ.W] = k[PJ.PAD:PJ.PAD + PJ.H, PJ.PAD:PJ.PAD + PJ.W] / m_in
    # panel shows the region 1.25x the aperture
    Hb, Wb = k.shape
    ch, cw = int(PJ.H * 1.25), int(PJ.W * 1.25)
    r0, c0 = (Hb - ch) // 2, (Wb - cw) // 2
    sub = dens[r0:r0 + ch, c0:c0 + cw]
    sub = Fn.interpolate(sub[None, None], (PH, PW), mode='area')[0, 0]
    t = torch.log1p(sub) / math.log1p(float(dens.max()))
    img = colormap(t).permute(2, 0, 1)
    out = (img * 255).byte().permute(1, 2, 0).cpu().numpy().copy()
    pil = Image.fromarray(out); d = ImageDraw.Draw(pil)
    bx0 = (PW - PW / 1.25) / 2; by0 = (PH - PH / 1.25) / 2
    for i in range(0, int(PW / 1.25), 16):                 # dashed aperture outline
        d.line((bx0 + i, by0, bx0 + i + 8, by0), fill=(255, 200, 90), width=2); d.line((bx0 + i, PH - by0, bx0 + i + 8, PH - by0), fill=(255, 200, 90), width=2)
    for i in range(0, int(PH / 1.25), 16):
        d.line((bx0, by0 + i, bx0, by0 + i + 8), fill=(255, 200, 90), width=2); d.line((PW - bx0, by0 + i, PW - bx0, by0 + i + 8), fill=(255, 200, 90), width=2)
    return np.asarray(pil)


BEAM = np.full((PH, PW, 3), 245, np.uint8)


def frame(pj, k, static, q=3):
    pj.design(k, fit_iters=40)
    pj.place()
    E = pj.shoot(OH, SBX, q)
    out = np.empty((OH, OW, 3), np.uint8)
    out[:, :SBX] = (display(E) * 255 + 0.5).byte().cpu().numpy()[..., None]
    out[:, SBX:] = static
    out[TOPY:TOPY + PH, PX:PX + PW] = BEAM
    out[BOTY:BOTY + PH, PX:PX + PW] = lens_panel(pj)
    pj.last_E = E
    return out


def encode(k0, k1, path, q=3, bitrate='20M', audio=True, log=None):
    pj = PJ.Projector(the=0.2)
    pj.design(max(k0 - 1, 0), fit_iters=300)
    static = static_layer(560)
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{OW}x{OH}', '-r', str(FPS), '-i', '-']
    if audio:
        cmd += ['-ss', f'{k0 / FPS:.4f}', '-t', f'{(k1 - k0) / FPS:.4f}', '-i', AUDIO]
    cmd += ['-c:v', 'libx264', '-preset', 'slow', '-b:v', bitrate, '-maxrate', bitrate, '-bufsize', '40M',
            '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv']
    if audio: cmd += ['-c:a', 'aac', '-b:a', '192k', '-shortest']
    cmd += [path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    stats = []
    for k in range(k0, k1):
        p.stdin.write(frame(pj, k, static, q).tobytes())
        stats.append((k, pj.n, pj.n_in, pj.n_out, pj.cap_frac, float(pj.last_E.mean()), pj.fit_rms, pj.fit_its))
        if (k - k0) % 30 == 0: print(k, f'{time.time() - t0:.1f}s', stats[-1], flush=True)
    p.stdin.close(); p.wait()
    if log: np.savetxt(log, np.array(stats), fmt='%.6g', header='frame n n_in n_out captured_frac mean_irradiance ext_fit_rms_px fit_iters')


if __name__ == '__main__':
    if sys.argv[1] == 'still':
        pj = PJ.Projector(the=0.2); st = static_layer(560)
        for k in map(int, sys.argv[2:]):
            pj.design(k - 1, fit_iters=300)
            t0 = time.time(); fr = frame(pj, k, st); print(k, time.time() - t0, pj.n)
            Image.fromarray(fr).save(f'../out/v3_{k}.png')
    elif sys.argv[1] == 'enc':
        encode(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], audio=sys.argv[5] != 'noaudio' if len(sys.argv) > 5 else True,
               log=sys.argv[6] if len(sys.argv) > 6 else None)
