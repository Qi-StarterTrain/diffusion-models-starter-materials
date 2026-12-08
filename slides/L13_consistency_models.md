# L13: Consistency Models 与一步生成（W12）

> **目标**：理解"一步生成"为什么可能、怎么训练、代价是什么——实时图像生成与机器人控制的关键
> **前置**：L06 (Score SDE / probability flow ODE)，L07 (DDIM)，L12 (Flow Matching)，paper note 09 (EDM)
> **核心问题**：DDPM 几百步、DDIM/DPM-Solver 十几步、FM 十步左右，能否再压缩到 **1 步**？

---

## §1 课程定位

如果 DDIM / DPM-Solver 是"少 NFE 革命"（更好的 ODE 求解器），一步生成就是"**直接学 ODE 的解**"。

为什么重要：
- **实时交互式生成**：边画边出图、视频流实时风格化
- **机器人控制**：动作要在几十毫秒内生成（§11）
- **端侧部署**：手机、边缘设备上每多一步都是延迟和功耗

### 本讲关键推导一览

正文中用 📐 **D1**–**D3** 标出对应位置。完整推导见 `derivations/derive_08_consistency.md`。

| # | 推导 | 结论 | 讲义位置 | derive_08 | 课上处理 |
|---|------|------|----------|-----------|----------|
| D1 | **边界条件的参数化** | $`f_\theta = c_{\text{skip}}(t)\,x + c_{\text{out}}(t)\,F_\theta`$，$`c_{\text{skip}}(\epsilon)=1, c_{\text{out}}(\epsilon)=0`$ ⇒ 边界条件对任意 $`\theta`$ 自动成立 | §3.3 | §3 | 讲结论 |
| D2 | **局部一致 ⇒ 全局正确**（CM Thm 1） | CD loss 为 0 时，$`\sup \lVert f_\theta - f \rVert = O((\Delta t)^p)`$ | §4.4 | §4 | **板书**：误差逐段累加 |
| D3 | **CT 为什么不需要 teacher**（CM Thm 2） | 用无偏估计 $`-(x_t - x_0)/t^2`$ 代替 score，Euler 一步**恰好**落在 $`x_0 + t_n \epsilon`$ | §5.1 | §5 | **板书**：三行推导 |

### 40 分钟讲法建议

| 时间 | 内容 | 要点 |
|------|------|------|
| 0–5 | §2 问题 | 一步生成 = 学 ODE 的流映射；直接蒸馏为什么贵 |
| 5–12 | §3 定义与参数化 | self-consistency + 边界条件；D1 |
| 12–20 | §4 CD | 算法 + D2（局部一致如何推出全局正确） |
| 20–27 | §5 CT | **D3**：全讲最漂亮的推导 |
| 27–31 | §6 采样 + nb10 演示 | 1 步 vs 多步；同一噪声 → teacher 与 student 生成同一个数字 |
| 31–37 | §8–§10 | iCT、LCM、少步方法全景表 |
| 37–40 | §11 + 收尾 | 机器人；与 L12 的关系 |

---

## §2 问题：一步生成 = 学 ODE 的流映射

### 2.1 GAN 是一步的，为什么还要扩散？

- GAN：一步生成，但对抗训练不稳定、容易模式坍缩
- 扩散：训练稳定（回归 loss）、覆盖全部模式，但要多步采样

**目标**：保留扩散的训练稳定性，推理接近 GAN 的速度。

---

### 2.2 回顾：probability flow ODE（VE / EDM 记号）

本讲沿用 Consistency Models 论文的记号：加噪 $`x_t = x_0 + t\,\epsilon`$（$`t`$ 就是噪声标准差 $`\sigma`$，即 EDM 的 VE 设置），$`t \in [\epsilon, T]`$，$`T = 80`$，$`\epsilon = 0.002`$。对应的 PF-ODE：
```math
\frac{dx_t}{dt} = -t\, \nabla_x \log p_t(x_t) = \frac{x_t - D(x_t, t)}{t}
```
其中 $`D(x, t) = \mathbb{E}[x_0 \mid x_t = x]`$ 是去噪器（第二个等号来自 Tweedie 公式）。

```
x_T ~ N(0, T² I) ──── ODE ────→ x_ε ≈ data
```

ODE 是确定性的：给定 $`x_T`$，$`x_\epsilon`$ 唯一确定。所以存在一个**流映射**（flow map）
```math
f(x_t, t) = x_\epsilon \quad \text{（从 } (x_t, t) \text{ 沿 ODE 走到 } \epsilon \text{）}
```

**一步生成 = 学会 $`f`$**：$`x_\epsilon = f(x_T, T)`$，只需一次网络前向。

---

### 2.3 最直接的做法为什么贵

**直接蒸馏**（Luhman & Luhman 2021）：用 teacher 把大量 $`x_T`$ 解 ODE 到 $`x_\epsilon`$，再回归 $`f_\theta(x_T) \approx x_\epsilon`$。

问题：每个训练样本都要完整跑一遍几十步的 ODE，数据生成成本极高；而且只学了 $`t = T`$ 这一个起点。

**Consistency Models 的思路**：不去生成完整轨迹，只要求**轨迹上相邻两点的输出一致**。

---

## §3 Consistency Function

### 3.1 定义

$`f: \mathbb{R}^d \times [\epsilon, T] \to \mathbb{R}^d`$ 是 **consistency function**，如果：

**(1) Self-consistency**：同一条 PF-ODE 轨迹上的任意两点映射到同一输出
```math
f(x_t, t) = f(x_{t'}, t'), \quad \forall\, t, t' \in [\epsilon, T]
```

**(2) 边界条件**：
```math
f(x_\epsilon, \epsilon) = x_\epsilon
```

两条合起来，$`f`$ 就是 §2.2 的流映射：沿轨迹不变，且在 $`\epsilon`$ 处等于轨迹终点。

---

### 3.2 为什么需要边界条件

只有 self-consistency 时，**常数函数** $`f \equiv c`$ 也满足——这是平凡解，模型会坍缩到它。边界条件把输出"钉"在数据上，排除了平凡解。

---

### 3.3 参数化

> 📐 **D1 边界条件的参数化**（derive_08 §3）

直接用网络 $`F_\theta(x, t)`$ 很难保证 $`F_\theta(x, \epsilon) = x`$。CM 论文借用 EDM 的 skip 结构：
```math
f_\theta(x, t) = c_{\text{skip}}(t)\, x + c_{\text{out}}(t)\, F_\theta\big(c_{\text{in}}(t)\, x,\ t\big)
```
```math
c_{\text{skip}}(t) = \frac{\sigma_{\text{data}}^2}{(t - \epsilon)^2 + \sigma_{\text{data}}^2}, \qquad c_{\text{out}}(t) = \frac{\sigma_{\text{data}}\,(t - \epsilon)}{\sqrt{\sigma_{\text{data}}^2 + t^2}}, \qquad c_{\text{in}}(t) = \frac{1}{\sqrt{t^2 + \sigma_{\text{data}}^2}}
```

代入 $`t = \epsilon`$：$`c_{\text{skip}} = 1`$，$`c_{\text{out}} = 0`$，于是 $`f_\theta(x, \epsilon) = x`$ **对任意 $`\theta`$ 成立**。

注意分子是 **$`t - \epsilon`$** 而不是 $`t`$：若写成 EDM 原式（分子用 $`t`$），$`c_{\text{out}}(\epsilon) \neq 0`$，边界条件只是近似成立。$`\sigma_{\text{data}} = 0.5`$。

---

## §4 训练方式 1：Consistency Distillation (CD)

### 4.1 思路

已有训好的扩散模型（teacher，给出 score $`s_\phi`$ 或去噪器 $`D_\phi`$）。在离散网格 $`\epsilon = t_1 < t_2 < \dots < t_N = T`$ 上，让 student 在**相邻两点**输出一致，相邻点之间用 teacher 走**一步** ODE 连接。

---

### 4.2 算法

```
1. 采样 x_0 ~ data，n ~ U{1, ..., N-1}，ε ~ N(0, I)
2. 加噪到 t_{n+1}：           x_{t_{n+1}} = x_0 + t_{n+1} · ε
3. teacher 沿 ODE 走一步：      x̂_{t_n} = x_{t_{n+1}} + (t_n - t_{n+1}) · Φ(x_{t_{n+1}}, t_{n+1}; φ)
                              （Euler：Φ = -t · s_φ = (x - D_φ(x, t)) / t）
4. Loss = λ(t_n) · d( f_θ(x_{t_{n+1}}, t_{n+1}),  f_{θ⁻}(x̂_{t_n}, t_n) )
5. θ⁻ ← stopgrad( μ θ⁻ + (1 - μ) θ )
```

- $`f_{\theta^-}`$ 是**目标网络**（target network）：与 student 同结构，参数是 student 的 EMA，**不回传梯度**。这和强化学习里的 target network、自监督里的 BYOL 是同一个思路
- 距离 $`d`$：原论文用 L2、L1 和 LPIPS，图像上 LPIPS 最好
- student 通常用 teacher 的权重初始化

---

### 4.3 网格 $`N`$ 的取舍

- $`N`$ 大：相邻点近，teacher 一步 ODE 误差小，但"一致性"要传递很多段才能从 $`T`$ 传到 $`\epsilon`$，训练慢
- $`N`$ 小：传递快，但每段的 ODE 误差大

原论文 CD 在 CIFAR-10 上用 $`N = 18`$（与 EDM 采样网格相同），teacher 用 Heun 二阶求解器。

---

### 4.4 为什么"相邻一致"就够了

> 📐 **D2 局部一致 ⇒ 全局正确**（CM 论文 Thm 1；derive_08 §4）

**定理**：设 teacher 求解器每步局部误差为 $`O((\Delta t)^{p+1})`$（Euler: $`p = 1`$，Heun: $`p = 2`$），$`f_\theta`$ 关于 $`x`$ 是 $`L`$-Lipschitz。若 CD loss 为 0（取 $`\theta^- = \theta`$），则
```math
\sup_{n, x} \big\| f_\theta(x, t_n) - f(x, t_n) \big\| = O\big((\Delta t)^p\big)
```

**证明思路**（沿真实轨迹逐段累加误差）：
- 记 $`e_n = f_\theta(x_{t_n}, t_n) - f(x_{t_n}, t_n)`$，$`x_{t_n}`$ 在真实 ODE 轨迹上
- 边界条件：$`e_1 = 0`$
- loss 为 0：$`f_\theta(x_{t_{n+1}}, t_{n+1}) = f_\theta(\hat{x}_{t_n}, t_n)`$；真实 $`f`$ 沿轨迹不变：$`f(x_{t_{n+1}}, t_{n+1}) = f(x_{t_n}, t_n)`$
- 相减：
```math
e_{n+1} = \underbrace{f_\theta(\hat{x}_{t_n}, t_n) - f_\theta(x_{t_n}, t_n)}_{\le\, L \,\|\hat{x}_{t_n} - x_{t_n}\| \,=\, O((\Delta t)^{p+1})} + e_n
```
- 累加 $`N - 1 \sim 1/\Delta t`$ 段：$`\|e_N\| = O((\Delta t)^{p})`$ ∎

**直觉**：边界条件提供"锚点"，一致性把锚点的正确性**一段一段传到** $`t = T`$，每段只引入一步 ODE 的局部误差。

---

## §5 训练方式 2：Consistency Training (CT)

CD 需要预训练的 teacher；CT **不需要**，可以从头训。

### 5.1 核心推导

> 📐 **D3 CT 为什么不需要 teacher**（CM 论文 Thm 2；derive_08 §5）

CD 里唯一用到 teacher 的地方是 score $`s_\phi(x_t, t) \approx \nabla \log p_t(x_t)`$。CT 把它换成**单样本无偏估计**：
```math
\nabla \log p_t(x_t) = \mathbb{E}\big[\nabla_{x_t} \log p(x_t \mid x_0) \,\big|\, x_t\big] = \mathbb{E}\Big[-\frac{x_t - x_0}{t^2} \,\Big|\, x_t\Big]
```
（与 L12 D2 同一个原理：边缘量 = 条件量的后验期望。）

把这个估计代入 CD 的 Euler 步。设 $`x_{t_{n+1}} = x_0 + t_{n+1}\epsilon`$：
```math
-t_{n+1} \cdot \Big(-\frac{x_{t_{n+1}} - x_0}{t_{n+1}^2}\Big) = \frac{t_{n+1}\epsilon}{t_{n+1}} = \epsilon
```
```math
\hat{x}_{t_n} = x_{t_{n+1}} + (t_n - t_{n+1})\cdot \epsilon = x_0 + t_{n+1}\epsilon + (t_n - t_{n+1})\epsilon = \boxed{x_0 + t_n \epsilon}
```

**这就是 CT"用同一个 $`\epsilon`$ 加两种噪声"的来源**：它恰好是"用单样本 score 估计走一步 Euler"。

---

### 5.2 为什么可以换（以及代价）

- 注意 $`x_0 + t_n\epsilon`$ 与 $`x_0 + t_{n+1}\epsilon`$ **并不在同一条 PF-ODE 轨迹上**（PF-ODE 轨迹由边缘 score 决定，不是由单个 $`x_0`$ 决定）
- 能换的原因：$`\Delta t \to 0`$ 时，目标 $`f_{\theta^-}(\hat{x}_{t_n}, t_n)`$ 对 score 是**一阶线性**的，无偏估计的期望与真实 score 一致，偏差只在高阶项
- CM 论文 Thm 2：若 teacher score 精确、用 Euler 步，则 $`\mathcal{L}_{\text{CD}}^N = \mathcal{L}_{\text{CT}}^N + o(\Delta t)`$
- **代价**：单样本估计方差大，$`\Delta t`$ 有限时有偏，所以 CT 原版明显比 CD 差（§7），需要 iCT 的一系列技巧补回来（§8）

---

### 5.3 算法

```
1. 采样 x_0 ~ data，n ~ U{1, ..., N-1}，ε ~ N(0, I)
2. Loss = λ(t_n) · d( f_θ(x_0 + t_{n+1} ε, t_{n+1}),  f_{θ⁻}(x_0 + t_n ε, t_n) )   ← 同一个 ε
3. 更新 θ；θ⁻ 按 EMA 更新（原版）或直接取 stopgrad(θ)（iCT）
```

原版 CT 还让 $`N`$ 和 EMA 衰减率 $`\mu`$ 随训练逐步变化（$`N`$ 从小到大）：前期 $`N`$ 小，收敛快；后期 $`N`$ 大，偏差小。

---

### 5.4 CD vs CT

| 维度 | CD | CT |
|------|----|----|
| 需要 teacher | 是 | 否 |
| score 来源 | teacher 的 $`s_\phi`$ | 单样本估计 $`-(x_t - x_0)/t^2`$ |
| 质量上限 | 受 teacher 限制 | 不受 teacher 限制 |
| 原版质量 | 较高 | 较低（方差 + 有限 $`\Delta t`$ 偏差） |
| 改进后（iCT） | — | 1 步质量反超原版 CD（§7） |
| 适用 | 已有扩散模型，想加速 | 从头训一个少步模型 |

---

## §6 采样

### 6.1 一步采样

```math
x_T \sim \mathcal{N}(0, T^2 I), \qquad \hat{x}_\epsilon = f_\theta(x_T, T)
```

### 6.2 多步采样（CM 论文 Alg. 1）

一步的误差可以用"去噪 → 重新加噪 → 再去噪"来修正：
```python
@torch.no_grad()
def cm_sample(f, taus, T=80.0, eps=0.002):
    """taus: T > tau_1 > tau_2 > ... ，NFE = 1 + len(taus)"""
    x = torch.randn(shape) * T
    x0 = f(x, T)                                   # 第 1 步：一步到 x_0
    for tau in taus:
        z = torch.randn_like(x0)
        x = x0 + (tau**2 - eps**2) ** 0.5 * z      # 加噪到较低的 tau
        x0 = f(x, tau)                             # 再一步到 x_0
    return x0
```

- 每一步都是"一步到底"，然后把**部分**噪声加回去，在更低的噪声水平上再预测一次
- 与 DDIM 不同：DDIM 每步只前进一小段，CM 每步都直接预测 $`x_0`$
- 原论文 2 步明显好于 1 步，再往后收益递减，且中间噪声水平 $`\tau`$ 需要调

### 6.3 零样本编辑

多步采样中可以在每次加噪前**替换已知部分**（类似 L08 / SDEdit 的思路），无需额外训练即可做 inpainting、上色、超分、笔画引导编辑、插值。

---

## §7 实验结果

原论文与 iCT 在两个标准数据集上的 FID（越低越好）：

| 方法 | CIFAR-10 1 步 | CIFAR-10 2 步 | ImageNet 64 1 步 | ImageNet 64 2 步 |
|------|------|------|------|------|
| CD（LPIPS，原论文） | 3.55 | 2.93 | 6.20 | 4.70 |
| CT（原论文） | 8.70 | 5.83 | 13.0 | 11.1 |
| **iCT**（Song & Dhariwal 2024） | **2.83** | **2.46** | **4.02** | **3.20** |

参照：EDM teacher 在 CIFAR-10 上用 35 NFE 约为 2。

结论：
- 原版 CT 明显差于 CD
- iCT 改进后，**不用 teacher 的 1 步 CT 反超了原版 CD**，接近多步扩散模型

---

## §8 Improved Consistency Training (iCT)

Song & Dhariwal, *Improved Techniques for Training Consistency Models*, ICLR 2024。关键改动：

| 改动 | 原版 CT | iCT | 原因 |
|------|---------|-----|------|
| 目标网络 $`\theta^-`$ | EMA of $`\theta`$ | **$`\text{stopgrad}(\theta)`$，去掉 EMA** | 分析表明 EMA 目标网络在 $`\Delta t \to 0`$ 时引入偏差 |
| 距离 $`d`$ | LPIPS | **Pseudo-Huber** | LPIPS 依赖 ImageNet 特征，会让 FID 评估偏乐观；pseudo-Huber 便宜且稳健 |
| 离散步数 $`N`$ | 缓慢增长 | **指数课程**：从 10 开始倍增到 1280 | 后期需要很小的 $`\Delta t`$ |
| 噪声采样 | 均匀选 $`n`$ | **log-normal**（偏向中等噪声） | 把训练集中在最难的噪声段 |
| loss 权重 | 均匀 | $`\lambda(t_n) = 1 / (t_{n+1} - t_n)`$ | 平衡不同 $`\Delta t`$ 的 loss 尺度 |

Pseudo-Huber 距离：
```math
d(x, y) = \sqrt{\|x - y\|_2^2 + c^2} - c, \qquad c = 0.00054\sqrt{d}
```
小误差时近似 L2，大误差时近似 L1，对离群样本更稳健。

后续：**ECT**（Geng et al. 2024）从预训练扩散模型初始化来加速 CT；**sCM**（Lu & Song 2024）把 CT/CD 推广到连续时间（$`\Delta t \to 0`$ 的极限）并扩展到十亿级参数。

---

## §9 Latent Consistency Model (LCM)

Luo et al. 2023 把 CD 搬到 Stable Diffusion 上。

### 9.1 三个关键设计

1. **Latent 空间**：在 SD 的 VAE latent 上做 CD（与 L09 同一思路），不用 LPIPS
2. **Guided distillation**：teacher 走的那一步 ODE 使用**带 CFG 的**噪声预测
   ```math
   \tilde\epsilon = (1 + w)\,\epsilon_\phi(z_t, c) - w\,\epsilon_\phi(z_t, \varnothing)
   ```
   $`w`$ 在一个范围内随机采样，并作为条件输入 student。蒸馏后的 student **一次前向就包含了 CFG 的效果**，推理时不再需要两次前向
3. **Skipping-step**：相邻点不是相差 1 个 DDPM 时间步，而是相差 $`k`$ 步（默认 $`k = 20`$），teacher 用 DDIM 等求解器一次跨过去。一致性传递所需的段数大大减少，收敛快得多

效果：1–4 步出图（原 SD 需 25–50 步）。

### 9.2 LCM-LoRA

Luo et al. 后续技术报告：把 LCM 的蒸馏结果用 **LoRA** 训练和保存（L10）。
- 装上 LCM-LoRA → 4 步左右出图；卸下 → 恢复原模型的多步采样
- 可直接套到同一底模的各种微调模型上，也能与风格 LoRA 线性组合
- 支持 SD 1.5、SDXL 等底模

### 9.3 一个误解

SDXL Turbo、SD3 Turbo **不是** consistency 方法，它们用的是**对抗蒸馏**（见 §10）。

---

## §10 少步生成方法全景

| 方法 | 代表工作 | 核心思想 | 需要 teacher | 判别器 | 典型步数 |
|------|---------|---------|-------------|--------|---------|
| 更好的求解器 | DDIM, DPM-Solver (L07) | 高阶 ODE 求解 | 不训练 | 否 | 10–25 |
| 渐进蒸馏 | Progressive Distillation (Salimans & Ho 2022) | 每轮让 student 一步 = teacher 两步，步数反复减半 | 是 | 否 | 4–8 |
| 拉直轨迹 | Rectified Flow reflow (L12), InstaFlow | 重新配对让轨迹变直，再蒸馏 | 是 | 否 | 1–2 |
| 一致性 | CM / iCT / LCM / sCM | 学 ODE 流映射，相邻一致 | CD 要，CT 不要 | 否 | 1–4 |
| 对抗蒸馏 | ADD (SDXL Turbo), LADD (SD3 Turbo) | 对抗 loss + 蒸馏 loss | 是 | **是** | 1–4 |
| 分布匹配 | DMD / DMD2 | 让 student 输出分布匹配 teacher（用两个 score 的差作梯度） | 是 | DMD2 加了 | 1–4 |
| 平均速度 | MeanFlow (Geng et al. 2025) | 直接学区间 $`[r, t]`$ 上的平均速度，一步跨完整个区间 | 否 | 否 | 1 |

几点观察：
- **CM 是"流映射"类方法的起点**：后续的 CTM（任意时刻到任意时刻）、Shortcut Models、MeanFlow 都在学"跳一大步"的映射
- 对抗 / 分布匹配方法往往 1 步视觉质量更好，但训练更复杂
- 与 L12 的关系：FM 负责训练好底模，少步方法负责把它压到 1–4 步

---

## §11 与 VLA / Embodied 的连接

### 11.1 实时机器人控制

机器人控制频率通常在 10–50 Hz，每次动作生成只有几十毫秒预算：
- **Diffusion Policy**（Chi et al. 2023）：原版需要几十到上百步去噪，延迟高
- **Consistency Policy**（Prasad et al. 2024）：把 Diffusion Policy 蒸馏成 1–3 步的一致性模型，推理速度提升一个数量级，成功率接近 teacher
- π0（L17）走的是另一条路：用 Flow Matching 只积分 10 步，配合 action chunking 摊薄延迟

### 11.2 实时交互生成

**StreamDiffusion**（Kodaira et al. 2023）是一套实时交互式生成**管线**：用 LCM / SD-Turbo 等少步模型，加上流水线批处理、残差 CFG 等工程优化，在单张高端 GPU 上实现每秒数十帧的图生图，可用于摄像头画面实时风格化。

---

## §12 课后任务

### 必做
1. 跑通 nb10：EDM teacher → CD 蒸馏 → CT 从头训练，比较 1 步与 2 步结果
2. 推导 D3（不看讲义）：从 CD 的 Euler 步出发，代入 score 的单样本估计
3. 在 nb10 中观察：同一个初始噪声下，CD student 1 步生成的数字和 teacher 35 NFE 生成的数字是不是"同一个"？为什么？

### 进阶
4. 在 nb10 中把 CD 的 teacher 步从 Euler 换成 Heun，比较 1 步质量
5. 把 nb10 的 CT 改回原版设置（EMA 目标网络、L2、固定 $`N`$），和 iCT 设置对比
6. 用 diffusers 加载 LCM-LoRA，比较 SD 4 步 vs 原模型 25 步，再尝试与一个风格 LoRA 组合
7. 读 MeanFlow 论文，说明它和 consistency function 有什么联系

---

## §13 FAQ

**Q1：Consistency Model 是 GAN 吗？**

A：**不是**。CM 没有判别器，loss 是回归式的 self-consistency；它学的是一个确定的映射（ODE 流映射），而 GAN 学的是任意一个能骗过判别器的映射。但对抗蒸馏（ADD、LADD）确实把 GAN 和扩散结合了起来，见 §10。

---

**Q2：CD 的 student 能超过 teacher 吗？**

A：纯 CD 的 student 在学 teacher 的 ODE 流映射，通常会**略差于** teacher 的多步采样（ODE 误差 + 拟合误差），但这不是定理。CT 不依赖 teacher，iCT 已经超过了原版 CD；加入对抗 loss 的蒸馏方法（如 DMD2）甚至可以在 1 步上超过 teacher 的多步结果。

---

**Q3：为什么 CM 不会坍缩到常数输出？**

A：因为边界条件（D1）。$`f_\theta(x, \epsilon) = x`$ 是参数化保证的，一致性又把这个"锚点"一段段传到大噪声端（D2）。常数函数不满足边界条件，被排除了。

---

**Q4：为什么 LCM-LoRA 能套到不同的微调模型上？**

A：同一底模的各种微调模型权重相差不大，而 LCM-LoRA 学到的是"从多步采样到少步采样"的那部分权重增量，近似与具体微调无关。所以一次蒸馏，可以加到同一底模的很多微调模型上。效果会因模型差异而打折扣，但通常可用。

---

**Q5：Consistency 与 Flow Matching 是什么关系？**

A：**互补**。
- FM（L12）是训练框架，决定底模学到的 ODE 是什么样子；轨迹越直，越容易压缩
- CM 是"压缩"框架：给定一个 ODE，学它的流映射
- 常见流水线：FM 训底模 → CD / 对抗蒸馏压到 1–4 步

---

## §14 参考资源

- Song, Dhariwal, Chen, Sutskever, *Consistency Models*, ICML 2023（**原论文**）
- Song & Dhariwal, *Improved Techniques for Training Consistency Models*, ICLR 2024（iCT）
- Lu & Song, *Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models*, 2024（sCM）
- Luo et al., *Latent Consistency Models*, 2023；Luo et al., *LCM-LoRA: A Universal Stable-Diffusion Acceleration Module*, 2023
- Salimans & Ho, *Progressive Distillation for Fast Sampling of Diffusion Models*, ICLR 2022
- Sauer et al., *Adversarial Diffusion Distillation*, 2023（SDXL Turbo）；Sauer et al., *Fast High-Resolution Image Synthesis with Latent Adversarial Diffusion Distillation*, 2024（SD3 Turbo）
- Yin et al., *One-step Diffusion with Distribution Matching Distillation*, CVPR 2024（DMD）
- Kim et al., *Consistency Trajectory Models*, ICLR 2024
- Geng et al., *Mean Flows for One-step Generative Modeling*, 2025
- Prasad et al., *Consistency Policy: Accelerated Visuomotor Policies via Consistency Distillation*, RSS 2024
- Kodaira et al., *StreamDiffusion: A Pipeline-level Solution for Real-time Interactive Generation*, 2023

---

> 下一讲（L14–L15）我们从图像扩展到**视频**——Sora 的内核。
