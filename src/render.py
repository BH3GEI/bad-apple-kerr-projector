import os
# 4K compositor: main viewport (lensed image, 2880x2160) + sidebar 960x2160 (legend, source window, galaxy map).
import sys, subprocess, time, math, numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
import lens as L

FONT = '/System/Library/Fonts/Hiragino Sans GB.ttc'
def F(sz, bold=False): return ImageFont.truetype(FONT, sz, index=1 if bold else 0)
OW, OH = 3840, 2160
SBX = L.W                      # sidebar x0
PW, PH = 800, 600              # small windows
PX = SBX + 80
TOPY, BOTY = 240, 1430         # window y positions
BG = (10, 11, 16); WHITE = (235, 235, 235); GREY = (150, 152, 160); GOLD = (240, 180, 70); CYAN = (90, 200, 255); ORANGE = (255, 120, 60)
FPS = 30


def static_layer(gal):
    im = Image.new('RGB', (OW - SBX, OH), BG); d = ImageDraw.Draw(im)
    x = 80
    d.text((x, 40), '克尔黑洞星系', font=F(80, True), fill=GOLD)
    d.text((x, 140), '引力透镜成像', font=F(52), fill=WHITE)
    d.text((x, TOPY + PH + 14), '① 星系后方的光源：原片倒立', font=F(44, True), fill=WHITE)
    y = TOPY + PH + 96
    lines = [('② 光穿过旋转星系，被引力偏折', WHITE, 44, True),
             ('   暗物质晕 + 200 颗自转克尔黑洞', GREY, 40, False),
             ('③ 光线交叉，像再翻转 180°', WHITE, 44, True),
             ('   → 左侧看到正立的 Bad Apple', GOLD, 44, True),
             ('黑点 = 黑洞阴影（光被吞没）', GREY, 40, False)]
    for s, c, sz, b in lines:
        d.text((x, y), s, font=F(sz, b), fill=c); y += sz + 28
    d.text((x, BOTY - 72), '④ 黑洞位置与临界曲线', font=F(44, True), fill=WHITE)
    y = BOTY + PH + 26
    d.ellipse((x, y + 12, x + 24, y + 36), fill=(255, 225, 150)); d.text((x + 34, y), '黑洞', font=F(38), fill=GREY)
    d.line((x + 150, y + 26, x + 186, y + 26), fill=ORANGE, width=7); d.text((x + 196, y), '临界曲线', font=F(38), fill=ORANGE)
    d.line((x + 390, y + 26, x + 426, y + 26), fill=CYAN, width=7); d.text((x + 436, y), '焦散线（源平面）', font=F(38), fill=CYAN)
    for yy in (TOPY, BOTY):
        d.rectangle((x - 3, yy - 3, x + PW + 2, yy + PH + 2), outline=(70, 72, 80), width=3)
    return np.asarray(im).copy()


def galaxy_map(gal, T, src, k):
    """Bottom window: critical curves (image plane) and caustics (source plane) from the Jacobian of the lens map."""
    sc = 2                                      # grid oversampling vs panel
    gw, gh = PW * sc, PH * sc
    X, Y = L.grid(gw, gh, 1, scale=L.W / gw)
    bx, by = L.deflect_fast(gal, T, X, Y)
    bx = bx.reshape(gh, gw); by = by.reshape(gh, gw)
    h = L.W / gw
    dxx = (bx[:, 1:] - bx[:, :-1])[:-1] / h; dyx = (by[:, 1:] - by[:, :-1])[:-1] / h
    dxy = (bx[:-1] - bx[1:])[:, :-1] / h; dyy = (by[:-1] - by[1:])[:, :-1] / h   # y up = row decreasing
    det = dxx * dyy - dxy * dyx
    s = det > 0
    crit = (s[:-1, :-1] != s[1:, :-1]) | (s[:-1, :-1] != s[:-1, 1:])
    big = det.abs()[:-1, :-1] < 1e3             # ignore jumps across the singular centres
    crit = crit & big
    cap = L.capture_mask(gal, T, gw, gh, 1, h)[:-2, :-2]
    crit = crit & ~cap
    img = torch.zeros(3, PH, PW, device=L.DEV)
    # faint background: the observed image, dimmed
    img += torch.tensor([0.07, 0.075, 0.10], device=L.DEV)[:, None, None]
    cm = torch.nn.functional.max_pool2d(crit.float()[None, None], 2, 2)[0, 0]
    cm = torch.nn.functional.pad(cm, (0, PW - cm.shape[1], 0, PH - cm.shape[0]))
    # caustics: map critical points through the lens equation
    iy, ix = torch.nonzero(crit, as_tuple=True)
    cx = bx[iy, ix]; cy = by[iy, ix]
    px = ((cx + L.W / 2) / L.W * PW).long(); py = ((L.H / 2 - cy) / L.H * PH).long()
    ok = (px >= 0) & (px < PW) & (py >= 0) & (py < PH)
    ca = torch.zeros(PH * PW, device=L.DEV); ca[py[ok] * PW + px[ok]] = 1
    ca = ca.reshape(PH, PW)
    for c, m in (((90, 200, 255), ca), ((255, 120, 60), cm)):
        col = torch.tensor(c, device=L.DEV, dtype=torch.float32)[:, None, None] / 255
        img = img * (1 - m[None]) + col * m[None]
    out = (img.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy().copy()
    # holes: dots sized by Einstein radius, tick along projected spin axis
    pil = Image.fromarray(out); d = ImageDraw.Draw(pil)
    P = T['P'].cpu().numpy(); ea = T['ea'].cpu().numpy()
    for i in range(gal.n):
        x = (P[i, 0] + L.W / 2) / L.W * PW; y = (L.H / 2 - P[i, 1]) / L.H * PH
        r = max(1.6, gal.thE[i] / L.W * PW * 0.55)
        hue = (gal.a[i] - 0.85) / 0.148
        col = (255, int(200 + 40 * hue), int(110 + 120 * hue))
        d.ellipse((x - r, y - r, x + r, y + r), fill=col)
        if gal.thE[i] > 30:   # projected spin axis
            sx, sy = -ea[i, 1], -ea[i, 0]
            L2 = r + 6
            d.line((x - sx * L2, y - sy * L2, x + sx * L2, y + sy * L2), fill=col, width=2)
    return np.asarray(pil)


def source_window(k):
    a = L.load_src(k)[::-1, ::-1]
    im = Image.fromarray((a * 255).astype(np.uint8)).resize((PW, PH), Image.BILINEAR).convert('RGB')
    return np.asarray(im)


def frame(gal, k, static, ss=2):
    t = k / FPS
    T = gal.tensors(t)
    src = L.source_tensor(k)
    main = L.render(gal, T, src, L.W, L.H, ss=ss)
    out = np.empty((OH, OW, 3), np.uint8)
    out[:, :SBX] = (main.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()[..., None]
    out[:, SBX:] = static
    out[TOPY:TOPY + PH, PX:PX + PW] = source_window(k)
    out[BOTY:BOTY + PH, PX:PX + PW] = galaxy_map(gal, T, src, k)
    return out


def encode(k0, k1, path, ss=2, bitrate='20M', audio=True, scale=None):
    gal = L.Galaxy(); static = static_layer(gal)
    vf = ['-vf', f'scale={scale}:flags=lanczos'] if scale else []
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{OW}x{OH}', '-r', str(FPS), '-i', '-']
    if audio:
        cmd += ['-ss', f'{k0 / FPS:.4f}', '-t', f'{(k1 - k0) / FPS:.4f}', '-i', os.environ.get('BA_AUDIO', '../audio.m4a')]
    cmd += vf + ['-c:v', 'libx264', '-preset', 'slow', '-b:v', bitrate, '-maxrate', bitrate, '-bufsize', '40M',
                 '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv']
    if audio: cmd += ['-c:a', 'aac', '-b:a', '192k', '-shortest']
    cmd += [path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for k in range(k0, k1):
        p.stdin.write(frame(gal, k, static, ss).tobytes())
        if (k - k0) % 30 == 0: print(k, f'{time.time() - t0:.1f}s', flush=True)
    p.stdin.close(); p.wait()


if __name__ == '__main__':
    if sys.argv[1] == 'still':
        gal = L.Galaxy(); st = static_layer(gal)
        for k in map(int, sys.argv[2:]):
            t0 = time.time(); fr = frame(gal, k, st); print(k, time.time() - t0)
            Image.fromarray(fr).save(f'../out/still_{k}.png')
    elif sys.argv[1] == 'enc':
        encode(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], audio=len(sys.argv) < 6 or sys.argv[5] != 'noaudio')
