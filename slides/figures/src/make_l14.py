import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from figstyle import *
import numpy as np
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon

# ---------- Figure 1: video -> causal 3D VAE latent -> tokens ----------
fig, ax = plt.subplots(figsize=(12, 4.6), dpi=160)
ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis('off')

def stack(x0, y0, w, h, n, dx, dy, colors, alpha=1.0, lw=0.8):
    for i in range(n):
        c = colors(i)
        ax.add_patch(Rectangle((x0 + i*dx, y0 + i*dy), w, h, fc=c, ec=INK, lw=lw, alpha=alpha, zorder=10+i))

# (1) raw frames: 81 frames drawn as 17 slabs (first frame + 16 groups of 5 shown as groups of 4 conceptually)
grp = lambda i: ORANGE if i == 0 else ['#cfe0f5', '#a9c8ee'][((i-1)//4) % 2]
stack(0.3, 0.9, 1.5, 2.0, 17, 0.085, 0.06, grp)
ax.text(1.65, 4.05, '原始视频', ha='center', fontsize=12, color=INK, weight='bold')
ax.text(1.65, 0.45, '81 帧 × 480 × 832 × 3', ha='center', fontsize=10, color=INK)
ax.text(1.65, 0.12, '第 1 帧单独；之后每 4 帧一组', ha='center', fontsize=9, color=GRAY)

def arrow(x1, x2, y, label, sub):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle='-|>', mutation_scale=18, lw=1.6, color=INK))
    ax.text((x1+x2)/2, y+0.28, label, ha='center', fontsize=10.5, color=INK, weight='bold')
    ax.text((x1+x2)/2, y-0.42, sub, ha='center', fontsize=9, color=GRAY)

arrow(3.55, 5.0, 1.9, '因果 3D VAE', '压缩 4×8×8\n通道 3 → 16')

# (2) latent: 21 latent frames, smaller
lat = lambda i: ORANGE if i == 0 else '#a9c8ee'
stack(5.3, 1.25, 0.75, 1.0, 21, 0.06, 0.045, lat)
ax.text(5.95, 4.05, 'Latent', ha='center', fontsize=12, color=INK, weight='bold')
ax.text(6.25, 0.45, '21 × 60 × 104 × 16', ha='center', fontsize=10, color=INK)
ax.text(6.25, 0.12, r'$T^\prime = 1 + 80/4 = 21$', ha='center', fontsize=9.5, color=GRAY)

arrow(7.65, 9.0, 1.9, 'Patchify', 'patch 1×2×2\n线性投影到 d 维')

# (3) token sequence
xs, ys = 9.25, 1.0
for r in range(7):
    for c in range(10):
        col = ORANGE if r == 0 and c < 3 else BLUE
        ax.add_patch(Rectangle((xs + c*0.22, ys + (6-r)*0.3), 0.18, 0.24, fc=col, ec='none', alpha=0.85))
ax.text(10.35, 4.05, 'Token 序列', ha='center', fontsize=12, color=INK, weight='bold')
ax.text(10.35, 0.45, r'$N = 21\times30\times52 = 32{,}760$', ha='center', fontsize=10.5, color=INK)
ax.text(10.35, 0.12, '对比：DiT-XL/2 生成 256² 图像只有 256 个', ha='center', fontsize=9, color=GRAY)

ax.text(6.0, -0.35, '橙色 = 第一帧：图像就是"1 帧视频"，图像与视频共用同一个 latent 空间',
        ha='center', fontsize=9.5, color=ORANGE)
fig.savefig(OUT + 'L14_video_latent_tokens.png', bbox_inches='tight', facecolor='white')
plt.close(fig)

# ---------- Figure 2: attention cost ratio + noise shift ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
ax = axes[0]
N = np.logspace(2, 5.3, 200)
for d, c in [(1152, GRAY), (3072, GREEN), (5120, BLUE)]:
    ax.loglog(N, N/(6*d), color=c, lw=2, label=f'd = {d}')
ax.axhline(1, color=INK, lw=0.8, ls='--')
ax.text(130, 1.15, 'attention = 线性层', fontsize=9, color=INK)
pts = [(256, 1152, 'DiT-XL/2\n256² 图像'), (32760, 5120, 'Wan 14B\n480p 81 帧'),
       (75600, 5120, 'Wan 14B\n720p 81 帧'), (118800, 3072, 'HunyuanVideo\n720p 129 帧')]
txt = [(120, 0.1), (22000, 0.13), (90000, 0.13), (9000, 9)]
for (n, d, lab), xy in zip(pts, txt):
    r = n/(6*d)
    ax.scatter([n], [r], s=40, color=ORANGE, zorder=5, edgecolor=INK, lw=0.6)
    ax.annotate(f'{lab}\n比值 {r:.2f}', (n, r), xytext=xy, fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle='-', color=GRAY, lw=0.7))
from matplotlib.ticker import FuncFormatter, FixedLocator
ax.xaxis.set_major_locator(FixedLocator([1e2, 1e3, 1e4, 1e5]))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: {1e2: '100', 1e3: '1k', 1e4: '10k', 1e5: '100k'}.get(v, '')))
ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10]))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: '')); ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))
ax.set_xlabel('token 数 N'); ax.set_ylabel('attention / 线性层  =  N / (6d)')
ax.set_title('(a) D2：每个 block 中 attention 与线性层的算力比', fontsize=11, color=INK)
ax.legend(loc='lower right', fontsize=9, frameon=False)
ax.grid(alpha=0.25, which='both'); ax.spines[['top', 'right']].set_visible(False)

ax = axes[1]
s = np.linspace(0, 1, 300)
for k, c in [(1, GRAY), (2, GREEN), (4, BLUE), (np.sqrt(128), ORANGE)]:
    lab = 'k = 1（不变）' if k == 1 else (f'k = {k:.0f}' if k < 5 else f'k = {k:.1f}（256 → 32,760 token）')
    ax.plot(s, k*s/(1+(k-1)*s), color=c, lw=2, label=lab)
ax.set_xlabel(r'参考设置的噪声比例 $\sigma_n$'); ax.set_ylabel(r'匹配后的噪声比例 $\sigma_m$')
ax.set_title(r'(b) D3：noise shift  $\sigma_m = k\sigma_n / (1+(k-1)\sigma_n)$,  $k=\sqrt{m/n}$', fontsize=11, color=INK)
ax.legend(loc='lower right', fontsize=9, frameon=False)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=0.25); ax.spines[['top', 'right']].set_visible(False)
ax.text(0.03, 0.93, 'token 越多 → 同一位置要加更多噪声', fontsize=9, color=INK)
fig.tight_layout()
fig.savefig(OUT + 'L14_attention_cost_noise_shift.png', bbox_inches='tight', facecolor='white')
