# Derivation 08: Consistency Models 推导

> 对应 L13 内容。本手稿推导：
> - Consistency function 的存在性与唯一性
> - 边界条件的参数化技巧
> - CD 为什么"局部一致 ⇒ 全局正确"（误差界）
> - CT 为什么不需要 teacher（score 的单样本估计）
> - 多步采样与距离函数的选择
>
> 与 L13 讲义中 📐 标记的对应关系：D1 → §3，D2 → §4，D3 → §5

---

## §1 设置

沿用 CM 论文 / EDM 的 VE 记号：加噪 $`x_t = x_0 + t\,\epsilon`$，$`\epsilon \sim \mathcal{N}(0, I)`$，$`t`$ 即噪声标准差，$`t \in [\epsilon, T]`$（$`\epsilon = 0.002`$ 是为数值稳定取的下界，$`T = 80`$）。

> 记号提醒：$`\epsilon`$ 同时用作"时间下界"和"高斯噪声"，按 CM 论文惯例，从上下文区分。

对应的 probability flow ODE（L06，取 $`\sigma(t) = t`$）：
```math
\frac{dx_t}{dt} = -\dot\sigma(t)\,\sigma(t)\,\nabla_x \log p_t(x_t) = -t\,\nabla_x \log p_t(x_t)
```

用去噪器 $`D(x, t) = \mathbb{E}[x_0 \mid x_t = x]`$ 表示（Tweedie：$`\nabla \log p_t(x) = (D(x, t) - x)/t^2`$）：
```math
\frac{dx_t}{dt} = \frac{x_t - D(x_t, t)}{t}
```

ODE 解轨迹 $`\{x_t\}_{t \in [\epsilon, T]}`$ 由任一时刻的值唯一确定。

---

## §2 Consistency Function 定义

### 2.1 形式定义

$`f: \mathbb{R}^d \times [\epsilon, T] \to \mathbb{R}^d`$ 称为 **consistency function**，如果：

**Property 1 (Self-consistency)**：对同一 PF-ODE 轨迹上的两个点
```math
f(x_t, t) = f(x_{t'}, t'), \quad \forall\, t, t' \in [\epsilon, T]
```

**Property 2 (Boundary)**：
```math
f(x_\epsilon, \epsilon) = x_\epsilon
```

---

### 2.2 存在性与唯一性

**命题**：给定 PF-ODE（向量场 Lipschitz，解存在唯一），consistency function 存在且唯一。

**存在**：定义 $`f(x, t)`$ = 以 $`(x, t)`$ 为初值、沿 ODE 解到 $`\epsilon`$ 得到的点。同一条轨迹上的点解到 $`\epsilon`$ 得到同一个点，满足 Property 1；$`t = \epsilon`$ 时不用走，满足 Property 2。

**唯一**：设 $`g`$ 也满足两条性质。任取 $`(x, t)`$，记其轨迹在 $`\epsilon`$ 处的点为 $`x_\epsilon`$。由 Property 1，$`g(x, t) = g(x_\epsilon, \epsilon)`$；由 Property 2，$`g(x_\epsilon, \epsilon) = x_\epsilon = f(x, t)`$。∎

**为什么两条都需要**：只有 Property 1 时，任意常数函数 $`f \equiv c`$ 都满足（平凡解）。Property 2 把输出锚定在轨迹终点，排除了平凡解。

---

## §3 边界条件的参数化〔L13 D1〕

### 3.1 朴素参数化的问题

设 $`f_\theta(x, t) = F_\theta(x, t)`$（直接用网络）。要满足边界条件只能靠 loss 去逼近，没有保证，训练时也容易滑向平凡解。

CM 论文给了两种保证边界条件的做法：

(a) 分段定义：$`f_\theta(x, \epsilon) = x`$，$`t \gt \epsilon`$ 时 $`f_\theta(x, t) = F_\theta(x, t)`$。缺点是在 $`\epsilon`$ 处不连续。

(b) skip 结构（实际使用）：
```math
f_\theta(x, t) = c_{\text{skip}}(t)\, x + c_{\text{out}}(t)\, F_\theta\big(c_{\text{in}}(t)\, x,\ c_{\text{noise}}(t)\big)
```
只要 $`c_{\text{skip}}, c_{\text{out}}`$ 可微且 $`c_{\text{skip}}(\epsilon) = 1, c_{\text{out}}(\epsilon) = 0`$，边界条件就对任意 $`\theta`$ 精确成立，而且 $`f_\theta`$ 处处可微。

---

### 3.2 具体选择

在 EDM 预条件的基础上把 $`t`$ 平移 $`\epsilon`$：
```math
c_{\text{skip}}(t) = \frac{\sigma_{\text{data}}^2}{(t - \epsilon)^2 + \sigma_{\text{data}}^2}, \qquad
c_{\text{out}}(t) = \frac{\sigma_{\text{data}}\,(t - \epsilon)}{\sqrt{\sigma_{\text{data}}^2 + t^2}}, \qquad
c_{\text{in}}(t) = \frac{1}{\sqrt{t^2 + \sigma_{\text{data}}^2}}
```
其中 $`\sigma_{\text{data}} = 0.5`$。

### 3.3 验证 boundary

在 $`t = \epsilon`$ 处：
- $`c_{\text{skip}}(\epsilon) = \sigma_{\text{data}}^2 / (0 + \sigma_{\text{data}}^2) = 1`$ ✓
- $`c_{\text{out}}(\epsilon) = \sigma_{\text{data}} \cdot 0 / \sqrt{\cdot} = 0`$ ✓

所以 $`f_\theta(x, \epsilon) = 1 \cdot x + 0 = x`$ ✓

**对比**：EDM 原式 $`c_{\text{out}}(t) = \sigma_{\text{data}}\, t / \sqrt{\sigma_{\text{data}}^2 + t^2}`$ 在 $`t = \epsilon`$ 处约为 $`\epsilon`$，不为 0，边界条件只近似成立。因为 $`\epsilon`$ 很小，两者在其他 $`t`$ 上几乎一样。

---

## §4 Consistency Distillation (CD)〔L13 D2〕

### 4.1 训练目标

设 teacher 给出 score $`s_\phi(x, t) \approx \nabla \log p_t(x)`$（或等价的去噪器 $`D_\phi`$）。离散网格 $`\epsilon = t_1 \lt t_2 \lt \dots \lt t_N = T`$：

```math
\mathcal{L}_{\text{CD}}^N(\theta, \theta^-; \phi) = \mathbb{E}_{n, x_0, \epsilon}\Big[\lambda(t_n)\, d\big(f_\theta(x_{t_{n+1}}, t_{n+1}),\ f_{\theta^-}(\hat{x}^\phi_{t_n}, t_n)\big)\Big]
```

其中：
- $`x_{t_{n+1}} = x_0 + t_{n+1}\epsilon`$
- $`\hat{x}^\phi_{t_n}`$ 由 teacher 从 $`t_{n+1}`$ 沿 ODE 走一步到 $`t_n`$。以 Euler 为例：
```math
\hat{x}^\phi_{t_n} = x_{t_{n+1}} + (t_n - t_{n+1}) \cdot \big(-t_{n+1}\, s_\phi(x_{t_{n+1}}, t_{n+1})\big) = x_{t_{n+1}} + (t_{n+1} - t_n)\, t_{n+1}\, s_\phi(x_{t_{n+1}}, t_{n+1})
```
  （score 指向数据方向，所以从高噪声走向低噪声时是**加上** score。）用去噪器写：$`\hat{x}^\phi_{t_n} = x_{t_{n+1}} + (t_n - t_{n+1})\,\frac{x_{t_{n+1}} - D_\phi(x_{t_{n+1}}, t_{n+1})}{t_{n+1}}`$
- $`\theta^-`$：目标网络参数，$`\theta^- \leftarrow \text{stopgrad}(\mu\theta^- + (1-\mu)\theta)`$
- $`d`$：距离（L2、L1、LPIPS 等），$`\lambda`$：权重（原论文取 1）

---

### 4.2 主定理：局部一致 ⇒ 全局正确

**Theorem (CM 论文 Thm 1)**：设
- $`\Delta t = \max_n |t_{n+1} - t_n|`$
- teacher score 精确（$`s_\phi = \nabla \log p_t`$），ODE 求解器局部截断误差为 $`O((t_{n+1} - t_n)^{p+1})`$
- $`f_\theta(\cdot, t_n)`$ 关于 $`x`$ 是 $`L`$-Lipschitz
- $`\mathcal{L}_{\text{CD}}^N(\theta, \theta; \phi) = 0`$，$`d`$ 满足 $`d(x, y) = 0 \Leftrightarrow x = y`$

则
```math
\sup_{n,\, x} \big\| f_\theta(x, t_n) - f(x, t_n) \big\|_2 = O\big((\Delta t)^p\big)
```

---

### 4.3 证明

**Step 1：loss 为 0 ⇒ 逐点一致。** 因为 $`x_{t_{n+1}}`$ 的分布支撑整个空间（加了高斯噪声）且 $`d \ge 0`$，loss 为 0 意味着对几乎所有 $`x`$：
```math
f_\theta(x, t_{n+1}) = f_\theta\big(\hat{x}^\phi_{t_n}(x), t_n\big)
```

**Step 2：定义误差。** 取一条真实 ODE 轨迹 $`\{x_{t}\}`$，令
```math
e_n = f_\theta(x_{t_n}, t_n) - f(x_{t_n}, t_n)
```
由边界条件（两者在 $`\epsilon`$ 处都是恒等映射）：$`e_1 = 0`$。

**Step 3：递推。** 由 Step 1 和真实 $`f`$ 沿轨迹不变（$`f(x_{t_{n+1}}, t_{n+1}) = f(x_{t_n}, t_n)`$）：
```math
e_{n+1} = f_\theta(\hat{x}^\phi_{t_n}, t_n) - f(x_{t_n}, t_n)
= \big[f_\theta(\hat{x}^\phi_{t_n}, t_n) - f_\theta(x_{t_n}, t_n)\big] + e_n
```

**Step 4：估计。** 方括号由 Lipschitz 性和求解器局部误差控制：
```math
\big\|f_\theta(\hat{x}^\phi_{t_n}, t_n) - f_\theta(x_{t_n}, t_n)\big\| \le L\,\|\hat{x}^\phi_{t_n} - x_{t_n}\| = L \cdot O\big((t_{n+1} - t_n)^{p+1}\big)
```

**Step 5：累加。**
```math
\|e_n\| \le \sum_{i=1}^{n-1} L \cdot O\big((t_{i+1} - t_i)^{p+1}\big) \le L \cdot O\big((\Delta t)^{p}\big) \sum_{i} (t_{i+1} - t_i) = O\big((\Delta t)^p\big) \cdot (T - \epsilon)
```
∎

**解读**：误差界与"全局截断误差"的经典分析完全相同——每段引入 $`O((\Delta t)^{p+1})`$，共 $`O(1/\Delta t)`$ 段。边界条件是递推的起点，没有它 $`e_1`$ 就不为 0，整个论证失效。

---

### 4.4 目标网络 $`\theta^-`$ 的作用

- 原版 CD/CT 用 EMA 目标网络（$`\mu`$ 接近 1），类似 DQN 的 target network、BYOL：目标变化慢，训练更稳定
- 定理里取的是 $`\theta^- = \theta`$，EMA 只是优化上的技巧
- **防止坍缩靠的是边界条件，不是 EMA**（§2.2）
- iCT（§8）发现去掉 EMA（$`\theta^- = \text{stopgrad}(\theta)`$）反而更好

---

### 4.5 训练代码

```python
def cd_train_step(student, student_ema, teacher_D, opt, sigmas, mu=0.95):
    """sigmas: 升序网格 t_1 = eps < ... < t_N = T"""
    x0 = sample_data()
    n = torch.randint(0, N - 1, (B,))
    t_n, t_np1 = sigmas[n], sigmas[n + 1]

    x_np1 = x0 + t_np1.view(-1, 1, 1, 1) * torch.randn_like(x0)

    with torch.no_grad():
        # teacher 沿 PF-ODE 走一步 Euler：dx/dt = (x - D(x, t)) / t
        d = (x_np1 - teacher_D(x_np1, t_np1)) / t_np1.view(-1, 1, 1, 1)
        x_n = x_np1 + (t_n - t_np1).view(-1, 1, 1, 1) * d
        target = f(student_ema, x_n, t_n)          # 目标网络，不回传梯度

    loss = distance(f(student, x_np1, t_np1), target)
    opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():                           # EMA 更新目标网络
        for p, p_ema in zip(student.parameters(), student_ema.parameters()):
            p_ema.mul_(mu).add_(p, alpha=1 - mu)
```

其中 `f(model, x, t)` 是 §3 的参数化。完整可运行版本见 nb10。

---

## §5 Consistency Training (CT)〔L13 D3〕

### 5.1 score 的单样本估计

CD 中唯一用到 teacher 的地方是 score $`\nabla \log p_t(x_t)`$。由于 $`p_t(x) = \int p(x \mid x_0)\, p_{\text{data}}(x_0)\, dx_0`$，
```math
\nabla_x \log p_t(x) = \frac{\int \nabla_x p(x \mid x_0)\, p_{\text{data}}(x_0)\, dx_0}{p_t(x)} = \mathbb{E}\big[\nabla_x \log p(x \mid x_0) \,\big|\, x_t = x\big]
```
（与 L12 / derive_07 Lemma 1 同一原理：边缘量 = 条件量的后验期望。）

而 $`p(x \mid x_0) = \mathcal{N}(x_0, t^2 I)`$，所以
```math
\nabla_x \log p(x \mid x_0) = -\frac{x - x_0}{t^2}
```
是 $`\nabla \log p_t(x)`$ 的**无偏估计**（对后验 $`p(x_0 \mid x_t)`$ 取期望）。

---

### 5.2 代入 Euler 步

在 $`x_{t_{n+1}} = x_0 + t_{n+1}\epsilon`$ 处，score 估计为
```math
-\frac{x_{t_{n+1}} - x_0}{t_{n+1}^2} = -\frac{\epsilon}{t_{n+1}}
```

代入 §4.1 的 Euler 步：
```math
\hat{x}_{t_n} = x_{t_{n+1}} + (t_{n+1} - t_n)\, t_{n+1} \cdot \Big(-\frac{\epsilon}{t_{n+1}}\Big) = x_0 + t_{n+1}\epsilon - (t_{n+1} - t_n)\,\epsilon = \boxed{x_0 + t_n\,\epsilon}
```

**结论**：CT 中"同一个 $`\epsilon`$ 加到两个噪声水平"不是拍脑袋的 trick，它**恰好等于**"用单样本 score 估计走一步 Euler"。nb10 中有数值验证。

---

### 5.3 训练目标

```math
\mathcal{L}_{\text{CT}}^N(\theta, \theta^-) = \mathbb{E}_{n, x_0, \epsilon}\Big[\lambda(t_n)\, d\big(f_\theta(x_0 + t_{n+1}\epsilon, t_{n+1}),\ f_{\theta^-}(x_0 + t_n\epsilon, t_n)\big)\Big]
```

---

### 5.4 为什么可以把真实 score 换成估计

注意：$`x_0 + t_n\epsilon`$ 与 $`x_0 + t_{n+1}\epsilon`$ **不在同一条 PF-ODE 轨迹上**。PF-ODE 轨迹由边缘 score 决定；单个 $`x_0`$ 给出的只是一个随机估计。所以不能说"两点近似在同一轨迹上"。

能换的原因在于 $`\Delta t \to 0`$ 时的展开。记 $`\Delta = t_{n+1} - t_n`$，目标为 $`f_{\theta^-}(x_{t_{n+1}} + \Delta\, t_{n+1}\, s,\ t_n)`$。对 $`\Delta`$ 做 Taylor 展开：
```math
f_{\theta^-}(x_{t_{n+1}} + \Delta\, t_{n+1}\, s,\ t_n) = f_{\theta^-}(x_{t_{n+1}}, t_n) + \Delta\, t_{n+1}\, \frac{\partial f_{\theta^-}}{\partial x}\, s + O(\Delta^2)
```
一阶项对 $`s`$ **线性**。再对 $`d`$ 在 $`f_\theta(x_{t_{n+1}}, t_{n+1})`$ 附近展开，loss 的 $`O(\Delta)`$ 项中 $`s`$ 也以线性形式出现。对 $`x_0 \mid x_{t_{n+1}}`$ 取期望时，无偏估计的期望就是真实 score，所以两个 loss 在 $`O(\Delta)`$ 阶一致。

**Theorem (CM 论文 Thm 2)**：若 $`s_\phi = \nabla \log p_t`$（精确 score）、teacher 用 Euler 步、$`d`$ 与 $`f_{\theta^-}`$ 二阶可微，则
```math
\mathcal{L}_{\text{CD}}^N(\theta, \theta^-; \phi) = \mathcal{L}_{\text{CT}}^N(\theta, \theta^-) + o(\Delta t)
```

**代价**：
- 有限 $`\Delta t`$ 下高阶项不再一致，CT 是有偏的
- 单样本估计方差大
- 这两点导致原版 CT 明显差于 CD，需要更细的网格（大 $`N`$）和 iCT 的技巧

---

### 5.5 原版 CT 的 $`N`$ 与 $`\mu`$ 课程

- $`N`$ 小：$`\Delta t`$ 大，偏差大，但方差小、收敛快
- $`N`$ 大：偏差小，但方差大、收敛慢

原版 CT 让 $`N(k)`$ 随训练步数 $`k`$ 增大，EMA 衰减 $`\mu(k)`$ 相应调整：先快速收敛到一个粗糙解，再逐步细化。

---

## §6 距离函数选择

### 6.1 L2 / L1

最简单：$`d(x, y) = \|x - y\|_2^2`$ 或 $`\|x - y\|_1`$。在像素空间上视觉质量一般。

### 6.2 LPIPS

$`d(x, y) = \text{LPIPS}(x, y)`$：用预训练网络（如 VGG）的特征计算距离。

- 原版 CM 在图像上效果最好
- 慢（每步多一次特征网络前向）
- 需要在图像空间计算（latent CM 不直接适用）
- **评估偏差**：LPIPS 和 FID 都依赖 ImageNet 预训练特征，用 LPIPS 训练可能让 FID 偏乐观（iCT 的论点之一）

### 6.3 Pseudo-Huber（iCT）

```math
d(x, y) = \sqrt{\|x - y\|_2^2 + c^2} - c, \qquad c = 0.00054\sqrt{d}
```

- $`\|x - y\| \ll c`$ 时 $`\approx \|x - y\|^2 / (2c)`$（L2）
- $`\|x - y\| \gg c`$ 时 $`\approx \|x - y\|`$（L1），对离群样本更稳健
- 不需要额外网络，便宜；iCT 中效果优于 LPIPS

---

## §7 多步采样

### 7.1 算法（CM 论文 Alg. 1）

```python
@torch.no_grad()
def cm_sample(f, taus, T=80.0, eps=0.002):
    """taus: T > tau_1 > tau_2 > ...；NFE = 1 + len(taus)"""
    x = torch.randn(shape) * T
    x0 = f(x, T)
    for tau in taus:
        z = torch.randn_like(x0)
        x = x0 + (tau**2 - eps**2) ** 0.5 * z      # 加噪到 tau（方差补到 tau²）
        x0 = f(x, tau)
    return x0
```

### 7.2 机制

每步先一步预测 $`x_0`$，再**重新加噪**到一个较低的噪声水平，在那里再预测一次：
- 第一次预测的误差被新加的噪声部分"冲掉"
- 噪声水平越低，$`f_\theta`$ 的任务越简单，预测越准

加噪的方差是 $`\tau^2 - \epsilon^2`$ 而不是 $`\tau^2`$：因为 $`f`$ 输出的是 $`x_\epsilon`$，它本身已经带有方差 $`\epsilon^2`$ 的噪声。

### 7.3 与 DDIM 的差别

- DDIM：每步沿 ODE **前进一小段**（$`t \to t - \Delta t`$），确定性
- CM 多步：每步**一步到底**再部分加噪，有随机性
- 多步 CM 质量随步数增加，但很快饱和（通常 2–4 步）；中间噪声水平 $`\tau`$ 的选择影响较大

---

## §8 iCT 的改进（Song & Dhariwal, ICLR 2024）

| 改动 | 原版 | iCT |
|------|------|-----|
| 目标网络 | EMA | $`\theta^- = \text{stopgrad}(\theta)`$ |
| 距离 | LPIPS | Pseudo-Huber |
| $`N`$ 课程 | 缓慢增长 | 从 10 开始指数倍增，到 1280 封顶 |
| 噪声采样 | 均匀选 $`n`$ | 按 log-normal（$`P_{\text{mean}} = -1.1, P_{\text{std}} = 2.0`$）分配概率 |
| 权重 | $`\lambda = 1`$ | $`\lambda(t_n) = 1 / (t_{n+1} - t_n)`$ |

关于去掉 EMA：iCT 分析指出，在 $`\Delta t \to 0`$ 的极限下，EMA 目标网络会让训练目标偏离 consistency function 的正确梯度方向；取 $`\mu = 0`$ 时这个问题消失。注意这里去掉的是**目标网络**的 EMA，最终评估用的模型权重仍然可以做 EMA。

---

## §9 自查题

1. 写出 consistency function 的两条性质，并说明只有 self-consistency 时会出现什么平凡解
2. 验证 §3.2 的参数化在 $`t = \epsilon`$ 处退化为恒等映射；若 $`c_{\text{out}}`$ 分子用 $`t`$ 会怎样？
3. 复述 Thm 1 的证明：边界条件在哪一步用到？Lipschitz 条件在哪一步用到？
4. 推导：用 $`-(x_t - x_0)/t^2`$ 代替 score 后，Euler 一步恰好得到 $`x_0 + t_n\epsilon`$
5. 为什么 $`x_0 + t_n\epsilon`$ 与 $`x_0 + t_{n+1}\epsilon`$ 不在同一条 PF-ODE 轨迹上，CT 却仍然有效？
6. 多步采样中，为什么加噪方差是 $`\tau^2 - \epsilon^2`$？
7. 比较 L2、LPIPS、Pseudo-Huber 的优缺点

---

## §10 参考

- Song, Dhariwal, Chen, Sutskever, *Consistency Models*, ICML 2023
- Song & Dhariwal, *Improved Techniques for Training Consistency Models*, ICLR 2024
- Karras et al., *Elucidating the Design Space of Diffusion-Based Generative Models* (EDM), NeurIPS 2022
- Luo et al., *Latent Consistency Models*, 2023
