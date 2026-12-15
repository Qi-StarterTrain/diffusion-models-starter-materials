import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from figstyle import *
import numpy as np, torch, torch.nn as nn
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch, FancyArrowPatch
torch.manual_seed(0); np.random.seed(0)

# ================= Figure 1: multimodal actions =================
H = 16
def demo(start, side):
    # start (x, 0) -> waypoint (side*0.45, 0.5) -> goal (0, 1), smooth quadratic Bezier
    s = torch.linspace(0, 1, H+1)[1:, None]
    p0 = torch.stack([start, torch.zeros_like(start)], -1)[:, None]
    p1 = torch.stack([side*0.9, torch.full_like(start, 0.5)], -1)[:, None]
    p2 = torch.tensor([0.0, 1.0])
    return (1-s)**2*p0 + 2*(1-s)*s*p1 + s**2*p2           # (B, H, 2)
def batch(B):
    st = (torch.rand(B)-0.5)*0.4
    side = torch.where(torch.rand(B) < 0.5, -1.0, 1.0)
    return st[:, None], demo(st, side).reshape(B, -1)
def net(i, o): return nn.Sequential(nn.Linear(i,256), nn.SiLU(), nn.Linear(256,256), nn.SiLU(), nn.Linear(256,256), nn.SiLU(), nn.Linear(256,o))
reg = net(1, 2*H); fm = net(1+2*H+16, 2*H)
def temb(t):
    f = torch.exp(-np.log(1000)*torch.arange(8)/8); a = t[:, None]*100*f
    return torch.cat([a.sin(), a.cos()], -1)
o1 = torch.optim.Adam(reg.parameters(), 1e-3); o2 = torch.optim.Adam(fm.parameters(), 1e-3)
for it in range(6000):
    obs, A = batch(512)
    l1 = ((reg(obs)-A)**2).mean(); o1.zero_grad(); l1.backward(); o1.step()
    eps = torch.randn_like(A); t = torch.rand(512)
    At = t[:, None]*A + (1-t[:, None])*eps
    l2 = ((fm(torch.cat([obs, At, temb(t)], -1)) - (A-eps))**2).mean(); o2.zero_grad(); l2.backward(); o2.step()
print('losses', l1.item(), l2.item())
@torch.no_grad()
def sample(obs, n, steps=10):
    o = obs.expand(n, 1); A = torch.randn(n, 2*H)
    for i in range(steps):
        t = torch.full((n,), i/steps); A = A + fm(torch.cat([o, A, temb(t)], -1))/steps
    return A.reshape(n, H, 2).numpy()
s0 = torch.tensor([[0.05]])
fms = sample(s0, 24); r = reg(s0).detach().reshape(H, 2).numpy()
demos = torch.cat([demo(s0[0], torch.tensor([-1.0])), demo(s0[0], torch.tensor([1.0]))]).numpy()
hit = lambda tr: (np.linalg.norm(tr - np.array([0, 0.5]), axis=-1) < 0.2).any(-1)
print('FM collisions', hit(fms).mean(), 'reg collision', hit(r[None])[0], 'FM left/right', (fms[:, 7, 0] < 0).mean())

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), dpi=160)
for ax, title in zip(axes, ['(a) MSE 回归：学到条件均值', '(b) Flow Matching：采样落在某一个模式']):
    ax.add_patch(Circle((0, 0.5), 0.2, fc='#555555', ec='none', alpha=0.85))
    ax.text(0, 0.5, '障碍', ha='center', va='center', color='white', fontsize=10)
    ax.scatter([0], [1.0], marker='*', s=220, color=GREEN, zorder=6); ax.text(0.07, 1.03, '目标', fontsize=10, color=GREEN)
    ax.scatter([s0.item()], [0], s=40, color=INK, zorder=6); ax.text(s0.item()+0.06, -0.04, '起点（观测）', fontsize=9, color=INK)
    for d in demos:
        ax.plot(*np.vstack([[s0.item(), 0], d]).T, color=GRAY, lw=5, alpha=0.35, solid_capstyle='round')
    ax.set_xlim(-0.75, 0.75); ax.set_ylim(-0.3, 1.12); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(title, fontsize=11.5, color=INK)
axes[0].plot(*np.vstack([[s0.item(), 0], r]).T, color=RED, lw=2.2, marker='o', ms=3)
axes[0].text(0.3, 0.12, '两种示教的"平均"\n直接撞上障碍', fontsize=9.5, color=RED)
for tr in fms:
    axes[1].plot(*np.vstack([[s0.item(), 0], tr]).T, color=BLUE, lw=1.0, alpha=0.7)
axes[1].text(-0.74, -0.29, f'24 个样本，10 步积分：左 {int((fms[:,7,0]<0).sum())} 条 / 右 {int((fms[:,7,0]>0).sum())} 条\n（{int(hit(fms).sum())} 条穿过障碍：模式之间仍有少量"漏"出的样本）', fontsize=9, color=BLUE, va='bottom')
axes[0].plot([], [], color=GRAY, lw=5, alpha=0.35, label='示教（左绕 / 右绕各一半）')
axes[0].legend(frameon=False, fontsize=9, loc='lower left')
fig.tight_layout()
fig.savefig(OUT + 'L17_multimodal_actions.png', bbox_inches='tight', facecolor='white')
plt.close(fig)

# ================= Figure 2: pi0 architecture + block-causal mask =================
fig = plt.figure(figsize=(13, 5.2), dpi=160)
ax = fig.add_axes([0.0, 0.0, 0.56, 1.0]); ax.set_xlim(0, 8.6); ax.set_ylim(0, 7.4); ax.axis('off')
C_IMG, C_TXT, C_ST, C_ACT = '#9fc3ef', '#c7dbf5', '#f9c09b', ORANGE
def tok(x, y, c, n, w=0.3, gap=0.05):
    for i in range(n): ax.add_patch(Rectangle((x+i*(w+gap), y), w, 0.42, fc=c, ec=INK, lw=0.5))
    return x + n*(w+gap)
x = 0.3; y = 1.0
x1 = tok(x, y, C_IMG, 6); x2 = tok(x1+0.1, y, C_TXT, 3); x3 = tok(x2+0.25, y, C_ST, 1); x4 = tok(x3+0.25, y, C_ACT, 7)
ax.text((x+x1)/2, y-0.38, '图像 token\n（最多 3 个相机）', ha='center', va='top', fontsize=9)
ax.text((x1+x2)/2+0.05, y-0.38, '语言', ha='center', va='top', fontsize=9)
ax.text((x2+x3)/2+0.12, y-0.38, '状态 $q_t$', ha='center', va='top', fontsize=9)
ax.text((x3+x4)/2+0.12, y-0.38, r'带噪动作 $A^\tau$（50 个）+ $\tau$', ha='center', va='top', fontsize=9)
# transformer body: two weight sets
ax.add_patch(FancyBboxPatch((0.25, 2.0), x2-0.2, 3.0, boxstyle='round,pad=0.05', fc=LIGHT, ec=BLUE, lw=1.5))
ax.text((0.25+x2)/2, 3.75, 'VLM 权重\nPaliGemma 3B', ha='center', va='center', fontsize=11, color=BLUE, weight='bold')
ax.text((0.25+x2)/2, 2.65, 'SigLIP + Gemma 2B\n（互联网知识来自这里）', ha='center', va='center', fontsize=8.5, color=INK)
ax.add_patch(FancyBboxPatch((x2+0.2, 2.0), x4-x2-0.25, 3.0, boxstyle='round,pad=0.05', fc='#fdeee4', ec=ORANGE, lw=1.5))
ax.text((x2+x4)/2+0.1, 3.75, '动作专家\n~300M', ha='center', va='center', fontsize=11, color=ORANGE, weight='bold')
ax.text((x2+x4)/2+0.1, 2.65, '同样的层数、更窄的宽度\n每层与 VLM 一起做 attention', ha='center', va='center', fontsize=8.5, color=INK)
for xa in [(0.25+x2)/2, (x2+x4)/2+0.1]:
    ax.add_patch(FancyArrowPatch((xa, 1.5), (xa, 1.95), arrowstyle='-|>', mutation_scale=12, color=INK, lw=1))
ax.add_patch(FancyArrowPatch(((x2+x4)/2+0.1, 5.1), ((x2+x4)/2+0.1, 5.6), arrowstyle='-|>', mutation_scale=14, color=INK, lw=1.2))
ax.text((x2+x4)/2+0.1, 5.7, r'速度场 $v_\theta(A^\tau, o_t)$，$50 \times d$', ha='center', va='bottom', fontsize=10.5, color=INK)
ax.text((x2+x4)/2+0.1, 6.2, r'Euler 10 步：$A \leftarrow A + 0.1\,v_\theta$', ha='center', va='bottom', fontsize=9, color=GRAY)
ax.text(4.3, 7.05, '(a) π0：一个 transformer，两套权重（按 token 类型路由）', ha='center', fontsize=11.5, color=INK)
ax.text((0.25+x2)/2, 5.45, 'KV 只算一次，10 步复用', ha='center', fontsize=9, color=BLUE, va='bottom')

# mask
ax2 = fig.add_axes([0.62, 0.1, 0.36, 0.78])
groups = [('图像', 6, C_IMG), ('语言', 3, C_TXT), ('状态', 1, C_ST), ('动作', 7, C_ACT)]
n = sum(g[1] for g in groups); blk = np.concatenate([[i]*g[1] for i, g in enumerate(groups)])
blk = np.where(blk == 1, 0, blk)            # image + text form one block
M = (blk[None, :] <= blk[:, None]).astype(float)   # row = query, col = key
ax2.imshow(M, cmap=matplotlib.colors.ListedColormap(['#f2f2f2', '#2f5f9e']), vmin=0, vmax=1)
edges = np.cumsum([0] + [g[1] for g in groups]) - 0.5
for e in edges[[0, 2, 3, 4]]:
    ax2.axhline(e, color='white', lw=2); ax2.axvline(e, color='white', lw=2)
ax2.set_xticks([]); ax2.set_yticks([])
for (name, k, c), s0_ in zip(groups, edges[:-1]):
    ax2.add_patch(Rectangle((s0_, -1.6), k, 0.9, fc=c, ec='none', clip_on=False))
    ax2.add_patch(Rectangle((-1.6, s0_), 0.9, k, fc=c, ec='none', clip_on=False))
    ax2.text(s0_+k/2, -2.0, name, ha='center', va='bottom', fontsize=9)
    ax2.text(-1.9, s0_+k/2, name, ha='right', va='center', fontsize=9)
ax2.set_xlabel('key（被看的 token）', fontsize=9.5); ax2.set_ylabel('query（发起 attention 的 token）', fontsize=9.5, labelpad=52)
ax2.set_title('(b) 块状因果 attention mask（深色 = 可以看）', fontsize=11.5, color=INK, pad=42)
fig.savefig(OUT + 'L17_pi0_architecture_mask.png', bbox_inches='tight', facecolor='white')
