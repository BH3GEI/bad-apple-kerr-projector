# bad-apple-kerr-projector

用克尔黑洞群当投影仪镜头：一束完全均匀的白色平行光穿过约 558 万颗克尔黑洞，只靠引力偏折，在幕上投出 Bad Apple!!。撤去黑洞，幕上是一片均匀的白光。

视频：（发布后补充）

## 物理模型

薄透镜近似，长度以镜头平面像素为单位：

- 光线在镜头平面的位置为 x，幕上落点 x' = x − α(x)，α = Σᵢ αᵢ(x)。
- 单颗黑洞：αᵢ = θ_E,i² · f(bᵢ/Mᵢ) · (x − xᵢ − dᵢ)/|x − xᵢ − dᵢ|²。其中 f(b) = 精确史瓦西偏折角 ÷ (4M/b)，由 `src/mklut.py` 数值积分制表；dᵢ = aᵢ Mᵢ sin ιᵢ 是参考系拖曳的 O(a) 等效平移；自旋 a = 0.85–0.998。
- 落入 Bardeen 临界曲线（克尔黑洞阴影）内的光线被吸收，按 (a, ι) 分 64 档预制极坐标表。
- 幕上亮度为落点计数，每帧约 6000 万条光线（4K 画面每像素 9 条）。

## 镜头设计

1. 最优传输：求解 Monge–Ampère 方程 det(Hess φ(x)) · ρ(x') = 1（FFT 迭代，`src/proj.py`），得到从均匀光束到目标图像旋转 180° 后的映射 T = ∇φ。取 x' = −T(x)，即光线越过焦点后翻转。此时 α = x + ∇φ，面密度 κ = 1 + ½Δφ ≥ 1，处处为正质量。
2. 外场：上述 α 减去光束内质量单独产生的偏折后剩余一个调和场，由光束外一圈正质量抵消（softplus 参数化，Adam 拟合，残差约 1.5 像素 rms）。
3. 离散化：按面密度放置等质量黑洞。光束内约 487 万颗（θ_E = 0.2 像素），用固定准随机种子经最优传输映射放置，并加固定抖动，帧间连续；外圈约 71 万颗（θ_E = 1 像素）。
4. 偏折计算：P3M（`src/p3m.py`）。长程部分为高斯平滑后的 CIC 沉积 + FFT，短程部分在 5σ 内用 Metal 核逐颗精确求和，两部分之和在二维中严格等于点质量偏折。

## 校验

| 项目 | 结果 |
|---|---|
| 撤去黑洞，幕上照度 | 均值 1.0000，标准差 2.2 × 10⁻⁵ |
| 开启，与原片剪影相关（15 秒片段 30 帧） | 0.943；4×4 像素平均后 0.973 |
| 通量（帧 3393） | 显示区内 92.57% + 阴影吸收 1.16% + 显示区外 6.27% = 100% |
| 阴影边界：精确零测地线（`src/kerr.c`）vs Bardeen 曲线 | 最大偏差 1.6 × 10⁻⁴ M |
| 偏折角 vs 精确赤道克尔积分 | b = 50 M ≤ 0.09%，20 M ≤ 0.7%，8 M ≤ 15% |
| 少量黑洞直接求和（`src/feasibility_discrete.py`） | 1k 颗 0.34，16k 颗 0.53，65k 颗 0.58 |

数值见 `data/validation.json` 和 `data/proof3_stats.json`。

## 局限

- 薄透镜叠加，不是多体时空中的完整测地线积分。
- 自旋效应只保留 O(a) 平移；离黑洞 8 M 处偏折角误差约 15%。
- 暗部保留约 6% 的光：引力只能改变光的去向，不能让光消失。
- 画面中的细颗粒是大量点质量产生的微透镜焦散。

## 运行

环境：macOS + Apple Silicon（Metal 核经 PyTorch MPS 调用；`kerr.c` 使用 libdispatch）。在 Python 3.12、torch 2.15、numpy 2.5、Pillow 13、scipy 1.18 下测试。

```bash
pip install torch numpy pillow scipy
cd src
cc -O3 -o kerr kerr.c -lm          # 精确测地线，仅校验需要
python mklut.py                     # 史瓦西偏折表（仓库已附 data/schw_lut.npy）
python validate.py                  # 阴影与偏折角校验 -> data/validation.json

# 帧：原版影绘剪影，664×498 灰度 PNG，编号从 0 开始（仓库不附带）
export BA_FRAMES=/path/to/frames/s_%04d.png
export BA_AUDIO=/path/to/audio.m4a
python render3.py still 3393                          # 单帧 -> ../out/v3_3393.png
python render3.py enc 3393 3843 ../out/spike.mp4      # 片段，4K
python proof3.py                                      # 对照图与指标 -> ../out/proof.jpg
```

在 M3 Max 上约 2.3 秒/帧。`lens.py` 和 `render.py` 中另有早期方案（暗物质晕 + 少量黑洞折射倒立光源）的代码，本方案只用到其中的通用函数。

## 许可

代码以 MIT 许可发布。Bad Apple!! 原曲与影绘版权归原作者所有，仓库不包含任何画面或音频素材。
