import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from figstyle import *
import numpy as np, torch, torch.nn as nn
torch.manual_seed(0); np.random.seed(0)
D = 16; th = 2*np.pi/40
Q, _ = np.linalg.qr(np.random.randn(D, D)); E = torch.tensor(Q[:, :2], dtype=torch.float32)
def emb(a): return torch.stack([a.cos(), a.sin()], 1) @ E.T
def mlp(): return nn.Sequential(nn.Linear(D,256), nn.SiLU(), nn.Linear(256,256), nn.SiLU(), nn.Linear(256,D))
def train(sig, iters=4000):
    m = mlp(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for i in range(iters):
        a = torch.rand(512)*2*np.pi; x = emb(a); y = emb(a+th)
        loss = ((m(x + sig*torch.randn_like(x)) - y)**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return m
def offman(x):
    p = x @ E
    return torch.sqrt(((x - p @ E.T)**2).sum(1) + (p.norm(dim=1) - 1)**2)
@torch.no_grad()
def roll(m, H=1000, noise=0.02, n=64):
    g = torch.Generator().manual_seed(1)
    x = emb(torch.rand(n, generator=g)*2*np.pi); d = [offman(x)]
    for _ in range(H):
        x = m(x) + noise*torch.randn(x.shape, generator=g); d.append(offman(x))
    return torch.stack(d).numpy(), (x @ E).numpy()
m0 = train(0.0); m1 = train(0.1)
d0, p0 = roll(m0); d1, p1 = roll(m1)
print('mean dist at 10/100/1000:', d0.mean(1)[[10,100,1000]], d1.mean(1)[[10,100,1000]])

fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=160, gridspec_kw={'width_ratios': [1.1, 1.2, 0.9]})
ax = axes[0]; Hs = np.arange(1, 101); eps = 0.01
for L, c in [(0.95, GREEN), (1.0, GRAY), (1.03, ORANGE), (1.06, RED)]:
    e = eps*Hs if L == 1 else eps*(L**Hs - 1)/(L - 1)
    ax.plot(Hs, e, color=c, lw=2, label=f'L = {L:g}')
ax.set_yscale('log')
from matplotlib.ticker import FuncFormatter, FixedLocator
ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10]))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))
ax.set_xlabel('rollout 步数 H'); ax.set_ylabel(r'误差上界 $e_H$')
ax.set_title(r'(a) K2：$e_H \leq \varepsilon\,(L^H-1)/(L-1)$,  $\varepsilon=0.01$', fontsize=11, color=INK)
ax.legend(frameon=False, fontsize=9, loc='lower right'); ax.grid(alpha=0.25, which='both'); ax.spines[['top','right']].set_visible(False)
ax.text(4, 3, 'L < 1：误差有界\nL > 1：误差指数增长', fontsize=9, color=INK)

ax = axes[1]; s = np.arange(d0.shape[0])
for d, c, lab in [(d0, RED, '训练时无噪声增强'), (d1, BLUE, '训练时上下文噪声增强（σ = 0.1）')]:
    ax.plot(s, d.mean(1), color=c, lw=2, label=lab)
    ax.fill_between(s, np.percentile(d, 10, 1), np.percentile(d, 90, 1), color=c, alpha=0.15, lw=0)
ax.set_xlabel('rollout 步数'); ax.set_ylabel('偏离数据流形的距离')
ax.set_title('(b) K3：toy 实验，每步预测带少量误差（std 0.02）', fontsize=11, color=INK)
ax.legend(frameon=False, fontsize=9, loc='upper left'); ax.grid(alpha=0.25); ax.spines[['top','right']].set_visible(False)

ax = axes[2]; t = np.linspace(0, 2*np.pi, 200)
ax.plot(np.cos(t), np.sin(t), color=GRAY, lw=6, alpha=0.3, label='数据流形（单位圆）')
ax.scatter(p0[:, 0], p0[:, 1], s=10, color=RED, label='无增强')
ax.scatter(p1[:, 0], p1[:, 1], s=10, color=BLUE, label='噪声增强')
ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
lim = max(1.25, np.abs(p0).max()*1.05); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_title('(c) 1000 步后的状态\n（投影到圆所在平面）', fontsize=11, color=INK)
ax.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=3, columnspacing=0.8, handletextpad=0.3)
fig.tight_layout()
fig.savefig(OUT + 'L16_rollout_drift.png', bbox_inches='tight', facecolor='white')
