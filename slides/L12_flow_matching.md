# L12: Flow Matching（W11）

> **目标**：理解 SD 3、Flux、Pi-0 共享的"新范式"
> **前置**：L06 (Score SDE)，L11 (DiT)
> **核心问题**：能不能不学 score、不学 noise，**直接学一个向量场**？

---

## §1 课程定位

Flow Matching (FM) 是 2023 年开始爆火、2024 年成为主流的新范式。

**关键事实**：
- SD 3、Flux、Pi-0 (Physical Intelligence)、AuraFlow 都用 FM
- 数学上比 DDPM 简洁——**没有 SDE，只有 ODE**
- 工程上比 EDM 还容易实现

**核心问题**：为什么扩散模型需要"加噪 → 反向去噪"这么复杂的流程？

### 本讲关键推导一览

正文中用 📐 **D1**–**D5** 标出对应位置。完整证明见 `derivations/derive_07_flow_matching.md`。

| # | 推导 | 结论 | 讲义位置 | derive_07 | 课上处理 |
|---|------|------|----------|-----------|----------|
| D1 | 连续性方程 | 向量场 $`u_t`$ 生成 $`p_t`$ ⟺ $`\partial_t p_t + \nabla\cdot(p_t u_t) = 0`$；但 $`u_t`$ 无闭式 → FM loss 算不出 | §3.2–3.3 | §2–3 | 只陈述 |
| D2 | **边缘场 = 条件场的后验期望** | $`u_t(x) = \mathbb{E}[u_t(x \mid x_1) \mid x_t = x]`$ | §4.1 | §4.3 Lemma 1 | 讲直觉（配 §6.2 图） |
| D3 | **CFM 与 FM 梯度等价** | $`\nabla_\theta \mathcal{L}_{\text{CFM}} = \nabla_\theta \mathcal{L}_{\text{FM}}`$ | §4.2 | §6 | 讲结论 + 一句话证明 |
| D4 | **直线路径的条件速度** | $`x_t = (1-t)x_0 + t x_1 \Rightarrow u_t = x_1 - x_0`$ | §5.1 | §7.2–7.3 | **板书推导** |
| D5 | **速度 / 噪声 / score 互换** | $`v = \hat{x}_1 - \hat{\epsilon} = \frac{x_t + (1-t)\nabla\log p_t(x_t)}{t}`$ | §6.2，用于 §10.3 CFG | §7.5 | 讲结论 |

---

## §2 直觉：直接学一个"搬运"向量场

### 2.1 最简单的生成问题

我们有：
- 源分布 $`p_0`$（标准高斯，能采样）
- 目标分布 $`p_1`$（数据，能采样）

任务：学一个从 $`p_0`$ 到 $`p_1`$ 的映射。

---

### 2.2 用 ODE 表示

时间 $`t \in [0, 1]`$，定义路径 $`x_t`$ 满足 ODE：
```math
\frac{dx}{dt} = v_\theta(x, t)
```

初值 $`x_0 \sim p_0`$，目标 $`x_1 \sim p_1`$。

如果学到正确的**向量场** $`v(x, t)`$，从任意 $`x_0`$ 走 ODE 到 $`t=1`$ 就到目标分布。

**问题**：怎么定义"正确的"向量场？

---

### 2.3 与扩散的关系

回顾 probability flow ODE：
```math
\frac{dx}{dt} = f(x, t) - \frac{1}{2} g(t)^2 \nabla \log p_t(x)
```

这是一个**特殊的**向量场——为了匹配 VP-SDE 的边缘分布而精心设计。

Flow Matching 说：**为什么要绑定到 SDE？直接选一个简洁的向量场！**

---

## §3 概率路径与向量场

### 3.1 概率路径

定义一族**概率分布** $`p_t`$（$`t \in [0, 1]`$），其中 $`p_0`$ 是先验，$`p_1`$ 是数据。

**路径性质**：$`p_t`$ 随 $`t`$ 连续变化。

---

### 3.2 生成向量场

> 📐 **D1 连续性方程**（derive_07 §2–3）

给定路径 $`\{p_t\}`$，能"生成"它的 ODE 向量场是什么？

满足 **continuity equation**：
```math
\frac{\partial p_t}{\partial t} + \nabla \cdot (p_t \cdot v_t) = 0
```

如果 $`v_t`$ 满足这方程，ODE $`dx/dt = v_t(x)`$ 的解 $`x_t`$ 服从 $`p_t`$。

---

### 3.3 直接学 $`v`$？

最朴素的损失：
```math
\mathcal{L}_{\text{FM}} = \mathbb{E}_{t, x \sim p_t}\left[\|v_\theta(x, t) - v_t(x)\|^2\right]
```

**但**：$`v_t(x)`$ 我们不知道（continuity equation 给的是约束，不是闭合形式）。

---

## §4 Conditional Flow Matching（FM 的关键 trick）

### 4.1 条件化思想

定义**条件路径** $`p_t(x | x_1)`$：从一个具体的数据点 $`x_1`$ 出发的路径。

**Trick**：
- 条件路径的向量场 $`u_t(x | x_1)`$ 我们可以**显式定义**
- 边缘化：$`p_t(x) = \int p_t(x | x_1) p_{\text{data}}(x_1) dx_1`$
- 关键定理（Lipman et al. 2023）：**学习条件向量场等价于学习边缘向量场**

> 📐 **D2 边缘向量场 = 条件向量场的后验期望**（derive_07 §4.3 Lemma 1）

```math
u_t(x) = \int u_t(x \mid x_1)\, \frac{p_t(x \mid x_1)\, p_{\text{data}}(x_1)}{p_t(x)}\, dx_1 = \mathbb{E}_{x_1 \sim p(x_1 \mid x_t = x)}\big[u_t(x \mid x_1)\big]
```

证明一行：对 $`p_t(x) = \int p_t(x|x_1) p_{\text{data}}(x_1) dx_1`$ 关于 $`t`$ 求导，代入条件连续性方程，再与边缘连续性方程对比。

**直觉**：在点 $`x`$ 处，所有"可能经过这里"的条件直线各自有一个速度，边缘速度就是它们按后验加权的平均。这同时解释了两个现象：
- 直线交叉处速度被平均 → 整体轨迹弯曲（§6.2 的图）
- $`t=0`$ 时 $`x_t`$ 与 $`x_1`$ 独立 → $`u_0(x) = \mathbb{E}[x_1] - x`$ → **1 步 Euler 采样坍缩到数据均值**（nb09）

---

### 4.2 关键定理

> 📐 **D3 CFM 与 FM 梯度等价**（derive_07 §6）

```math
\mathcal{L}_{\text{CFM}} = \mathbb{E}_{t, x_1 \sim p_{\text{data}}, x \sim p_t(\cdot | x_1)} \left[\|v_\theta(x, t) - u_t(x | x_1)\|^2\right]
```

**梯度上等价于** $`\mathcal{L}_{\text{FM}}`$（关于 $`\theta`$）。

证明思路（Lipman 论文 §3.2）：
- 把两个平方展开：$`\|v_\theta\|^2`$ 项相同；$`\|u\|^2`$ 项与 $`\theta`$ 无关
- 只剩交叉项。由 D2，$`\mathbb{E}_{x_1, x_t}\langle v_\theta, u_t(x_t|x_1)\rangle = \mathbb{E}_{x_t}\langle v_\theta, u_t(x_t)\rangle`$
- 所以 $`\mathcal{L}_{\text{CFM}} - \mathcal{L}_{\text{FM}}`$ 是与 $`\theta`$ 无关的常数，梯度一致

**一句话版本**：MSE 回归的最优解是条件期望，而条件期望正是 D2 里的边缘场。

---

## §5 最简化：Linear Path（Rectified Flow / SD 3 用）

### 5.1 直线路径

> 📐 **D4 直线路径的条件速度**（derive_07 §7.2–7.3，课后任务 3）

定义条件路径为 $`x_0`$ 到 $`x_1`$ 的**直线**：
```math
x_t = (1-t) x_0 + t x_1, \quad x_0 \sim \mathcal{N}(0, I), \quad x_1 \sim p_{\text{data}}
```

**对应的条件向量场**：
```math
u_t(x_t | x_1) = \frac{d x_t}{dt} = x_1 - x_0
```

—— **就是简单的差向量**！

> ⚠️ **时间方向约定**：本讲沿用 Lipman et al. 的约定，$`t=0`$ 是噪声、$`t=1`$ 是数据。**SD 3 论文和 diffusers 用的是相反约定**：$`z_t = (1-t)\,x_{\text{data}} + t\,\epsilon`$，$`t=1`$ 是噪声，目标是 $`\epsilon - x_{\text{data}}`$，采样时 $`t`$ 从 1 走到 0。两者只差一个 $`t \to 1-t`$ 的换元和速度的符号，读源码时注意。

---

### 5.2 训练 Loss

```math
\mathcal{L}_{\text{Rect}} = \mathbb{E}_{t, x_0, x_1}\left[\|v_\theta(x_t, t) - (x_1 - x_0)\|^2\right]
```

**这就是 SD 3 用的训练目标**。

写成代码：
```python
def rectified_flow_loss(model, x_1, t):
    x_0 = torch.randn_like(x_1)
    x_t = (1 - t) * x_0 + t * x_1
    v_pred = model(x_t, t)
    target = x_1 - x_0
    return F.mse_loss(v_pred, target)
```

简洁到爆。**没有 schedule、没有 $`\bar\alpha_t`$、没有复杂参数化**。

---

### 5.3 推理（ODE 积分）

```python
def sample(model, n_steps=20):
    x = torch.randn(...)  # x_0
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t = i * dt
        v = model(x, t)
        x = x + v * dt  # Euler
    return x  # 这就是 x_1
```

时间从 0 到 1（**不是 T 到 0**），步长任意。

---

## §6 与扩散模型的关系

### 6.1 数学对比

| | DDPM | Flow Matching (Rectified) |
|---|------|----------------------------|
| 训练目标 | $`\lVert\epsilon - \epsilon_\theta\rVert^2`$ | $`\lVert v_\theta - (x_1-x_0)\rVert^2`$ |
| 时间 | T to 0 | 0 to 1 |
| Schedule | $`\beta_t`$ 复杂 | 无（线性路径） |
| 反向 | 加噪+去噪 SDE | 直接 ODE |

---

### 6.2 数学等价（重要）

DDPM 的 noise prediction 可以**重写成**一种 flow matching：noise prediction 和 velocity prediction 是同一物的不同参数化。

> 📐 **D5 速度 / 噪声 / 数据 / score 互换**（以直线路径为例；一般高斯路径及 DDPM 特例见 derive_07 §7.5）

记 $`\hat{x}_1 = \mathbb{E}[x_1 \mid x_t]`$，$`\hat{\epsilon} = \mathbb{E}[x_0 \mid x_t]`$（$`x_0`$ 即噪声 $`\epsilon`$）。由 D2，最优速度为
```math
v(x_t, t) = \hat{x}_1 - \hat{\epsilon}
```
又因 $`x_t = (1-t)\hat{\epsilon} + t\,\hat{x}_1`$（对 $`x_t`$ 取条件期望），联立解得：
```math
\hat{x}_1 = x_t + (1-t)\,v, \qquad \hat{\epsilon} = x_t - t\,v
```
再由 Tweedie 公式（$`p_t(x|x_1) = \mathcal{N}(t x_1, (1-t)^2 I)`$）：$`\nabla \log p_t(x_t) = -\hat{\epsilon}/(1-t)`$，代入得
```math
v(x_t, t) = \frac{x_t - \hat{\epsilon}}{t} = \frac{x_t + (1-t)\,\nabla \log p_t(x_t)}{t}
```

结论：知道 $`v`$、$`\hat\epsilon`$、$`\hat{x}_1`$、score 中任意一个，就能算出其余三个。**$`v`$ 是 score 的仿射函数**，系数只与 $`t`$ 有关，这也是 §10.3 中 CFG 可以直接作用在 $`v`$ 上的原因。

**关键差别在 schedule**：
- DDPM 用 $`\bar\alpha_t`$（凸函数）
- Rectified flow 用 $`t`$（线性）

**直觉**：每条**条件路径**都是直线、匀速，学到的整体 ODE 轨迹通常比 VP 路径弯曲更小，少步 Euler 积分误差更小。

⚠️ 但整体轨迹**不是**严格直线：不同 $`(x_0, x_1)`$ 配对的直线会在空间中交叉，网络在交叉点只能学到它们的平均方向，于是轨迹被"掰弯"。这正是 §7.2 和 Rectified Flow 的 reflow 要解决的问题。

![Flow Matching 条件路径 vs 学到的 ODE 轨迹](figures/L12_flow_matching_paths.png)

*2D moons 数据上的 Rectified Flow（与 nb09 同一设置）。(a) 训练时，每对 $`(x_0, x_1)`$ 之间是直线，目标速度恒为 $`x_1 - x_0`$，随机配对使直线大量交叉。(b) 采样时，学到的 ODE 轨迹互不交叉（ODE 解唯一），代价是整体弯曲，直线度（端点距离 / 路径长度）约 0.6。*

---

### 6.3 实证比较（SD 3 论文）

SD 3 论文（Esser et al. 2024）在同一 DiT 架构下系统比较了多种训练目标和 $`t`$ 采样分布（$`\epsilon`$-pred / v-pred / EDM / Rectified Flow 等，搭配 uniform、logit-normal、cosine 等采样），在 ImageNet 和 CC12M 上按 FID、CLIP score 等指标、不同采样步数做综合排名：

- **Rectified Flow + logit-normal $`t`$ 采样**整体排名第一
- 同样是 Rectified Flow，换不同的 $`t`$ 采样分布，排名差别很大——**$`t`$ 采样分布的选择很关键**（见 §8）

结论：Flow matching 不仅简洁，配合合适的 $`t`$ 采样，在大模型规模下也有竞争力甚至更好。

---

## §7 路径设计

Rectified flow 用直线，但 FM 框架允许**任意路径**。

### 7.1 设计 desideratum

好的路径满足：
1. **闭合**：$`p_t(x|x_1)`$ 解析可采样
2. **平滑**：$`u_t`$ 容易学
3. **直线性**：少步积分精确

---

### 7.2 OT 路径

最优传输路径：在 $`p_0`$ 和 $`p_1`$ 间走 Wasserstein-2 最短路径（McCann 位移插值）。

需要分清两层：
- **条件层面**：Lipman et al. 的 "OT 条件路径"是指：给定一个数据点 $`x_1`$，从高斯 $`\mathcal{N}(0, I)`$ 到 $`\mathcal{N}(x_1, \sigma_{\min}^2 I)`$ 的 OT 映射恰好是线性插值。这是选 linear 的理论动机。
- **整体层面**：训练时 $`x_0`$ 与 $`x_1`$ 是**独立随机配对**的，不是最优配对。由此得到的整体流**一般不是** $`p_0 \to p_1`$ 的 OT，轨迹也不是直线。

缩小这个差距的两条路：
1. **Reflow**（Liu et al. 2022）：用训好的模型生成 $`(x_0, x_1)`$ 配对，再训一次，轨迹逐步变直。
2. **Minibatch OT 配对**（Tong et al. 2023 / Pooladian et al. 2023）：在每个 batch 内先解 OT 再配对。

---

### 7.3 其他选择

| 路径 | 公式 | 用在 |
|------|------|------|
| Linear (Rectified) | $`x_t = (1-t)x_0 + t x_1`$ | SD 3, Pi-0 |
| VP-like | $`x_t = \alpha_t x_1 + \sigma_t \epsilon`$ | DDPM 等价 |
| 整体 OT（需最优配对） | 无闭式 | 计算昂贵，通常只做 minibatch 近似 |

实践中 linear 用得最多。

---

## §8 SD 3 用的 logit-normal $`t`$ 采样

注意这**不是** noise schedule（路径仍然是线性的），而是改变训练时**抽哪些 $`t`$**。SD 3 (Esser et al., 2024) 用 logit-normal 分布：先抽 $`u \sim \mathcal{N}(m, s^2)`$，再取 $`t = \text{sigmoid}(u)`$。论文中 $`m=0, s=1`$ 表现最好。

```python
def sd3_t_sampler(batch_size, m=0.0, s=1.0):
    # logit-normal sampling
    u = torch.randn(batch_size) * s + m
    t = torch.sigmoid(u)  # in (0, 1)
    return t
```

**动机**：FM 的中等 $`t`$（$`t \approx 0.5`$）训练最有挑战，logit-normal 给中间 $`t`$ 更高采样权重。

类比 DDPM Importance Sampling，但在 FM 框架里实现更简单。

---

## §9 与 VLA / Embodied 的连接（Pi-0 关键）

### 9.1 Pi-0 的 action diffusion

Pi-0 (Physical Intelligence, 2024) 用 Flow Matching **生成 robot actions**：

```
Vision-Language Model (PaliGemma) → backbone features
                ↓
Action Flow Matching Head → trajectory of robot actions
```

为什么 FM 适合机器人？
1. **少步采样**：Pi-0 推理只积分 10 步，一次生成整段 action chunk；配合 chunk 执行可支持最高约 50Hz 的控制频率。DDPM 动辄 50-100 步则太慢
2. **简洁实现**：直接 MSE，不需要复杂 schedule
3. **连续动作空间天然适配**：action 不像图像有 discretization 问题

---

### 9.2 Action chunking

Pi-0 把"未来 $`H = 50`$ 步 action"作为一个 trajectory $`\mathbf{a}_{1:50} \in \mathbb{R}^{50 \times d}`$，用 FM 一次性生成。$`d`$ 是动作维度：不同机器人维度不同，统一补零到训练数据中最大的维度。

```python
loss = F.mse_loss(v_pred, action_chunk - noise)
```

另外，Pi-0 训练时的 $`t`$ 也不是均匀采样，而是用偏向噪声端的 Beta 分布（与 §8 的思路相同：把训练算力放在更难的 $`t`$ 上）。

**关键创新**：action 不是单帧预测，而是一段轨迹的"图像"——FM 像生图一样生 trajectory。

---

## §10 工程实战

### 10.1 训练代码（最简）

```python
def train_step(model, x_1, optimizer):
    """x_1 是真实数据（image latent / action chunk / ...）"""
    t = torch.rand(x_1.shape[0], device=x_1.device)
    x_0 = torch.randn_like(x_1)
    x_t = (1 - t.view(-1, 1, 1, 1)) * x_0 + t.view(-1, 1, 1, 1) * x_1
    v_pred = model(x_t, t)
    loss = F.mse_loss(v_pred, x_1 - x_0)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss
```

---

### 10.2 推理代码

```python
@torch.no_grad()
def sample(model, n_steps=10):
    x = torch.randn(...)
    timesteps = torch.linspace(0, 1, n_steps + 1)
    for i in range(n_steps):
        t = timesteps[i]
        dt = timesteps[i+1] - t
        v = model(x, t.expand(x.shape[0]))
        x = x + v * dt
    return x
```

可以加 Heun 二阶：
```python
v1 = model(x, t)
v2 = model(x + v1 * dt, t + dt)
x = x + (v1 + v2) / 2 * dt  # 2nd order
```

---

### 10.3 CFG with FM

CFG 在 FM 下：
```python
v_uncond = model(x, t, null_cond)
v_cond = model(x, t, cond)
v = v_uncond + s * (v_cond - v_uncond)
```

—— 完全相同形式。由 📐 **D5**，$`v = \big(x_t + (1-t)\nabla\log p_t\big)/t`$ 是 score 的仿射函数，且系数与条件无关，所以
```math
v_{\text{cond}} - v_{\text{uncond}} = \frac{1-t}{t}\big(\nabla\log p_t(x|c) - \nabla\log p_t(x)\big)
```
在 $`v`$ 空间做 CFG 等价于在 score 空间做 CFG（L08）。

---

## §11 课后任务

### 必做
1. 跑通 nb09（2D Flow Matching 玩具实验）
2. 用同一数据集训 DDPM 和 Rectified Flow，比较 NFE-FID Pareto
3. 推导 Linear path 的 $`u_t`$ = $`x_1 - x_0`$（不要看讲义）

### 进阶
4. 实现 Heun's method for FM，与 Euler 比较
5. 读 Pi-0 论文，理解 action FM 的输入输出格式
6. 自己设计一个 "L 形路径"（先沿 x 走再沿 y 走），观察 ODE 积分质量

---

## §12 FAQ

**Q1：Flow Matching 比 DDPM 一定好吗？**

A：**不绝对**。
- SD 3 超过 SDXL，但它同时换了架构（MMDiT）、文本编码器、数据和规模，不能全部归功于 FM。SD 3 论文中在同架构下做的受控比较（§6.3）才是更干净的证据，而且结果依赖 $`t`$ 采样分布
- 本质上 FM（高斯先验 + 线性路径）与扩散模型只差参数化和 schedule，两者之间可以互相换算（§6.2）
- FM 在工程上的优势（简洁、少步采样）有时比纯 FID 数字更重要

---

**Q2：为什么不直接用 OT 路径而要 linear？**

A：整体 OT 需要知道 $`p_0`$ 与 $`p_1`$ 之间的最优配对，要在海量高维数据上解 Monge-Kantorovich 问题，计算昂贵。Linear 只是**条件路径**层面的 OT（见 §7.2）；配对仍是独立随机的，所以整体流不是 OT，但工程上"足够好"。

想更接近整体 OT：
- Rectified Flow 论文 (Liu 2022) 的 **reflow**：用训好的模型从噪声生成样本，得到确定性的 $`(x_0, x_1)`$ 配对，在这些配对上重新训练。每做一次，轨迹交叉减少、路径更直，少步采样更好
- **Minibatch OT**：在 batch 内解小规模 OT 来配对

---

**Q3：Flow Matching 能做 inversion（DDIM Inversion 类比）吗？**

A：可以。因为是 ODE，**完全可逆**：
```python
def invert(x_1, n_steps=10):
    x = x_1.clone()
    timesteps = torch.linspace(1, 0, n_steps + 1)  # 反向
    for i in range(n_steps):
        t = timesteps[i]
        dt = timesteps[i+1] - t  # 负的
        v = model(x, t.expand(x.shape[0]))
        x = x + v * dt
    return x  # 这是 x_0
```

注意：连续 ODE 是精确可逆的，但**离散化**后仍有误差。反演用的是 $`v(x_t, t)`$ 而不是 $`v(x_{t+\Delta t}, \cdot)`$，与 DDIM Inversion 有同类近似误差，步数越少误差越大。轨迹越直，这个误差越小，所以 rectified flow 在少步反演上通常表现不错，但并非"无误差"。

---

## §13 参考资源

- Lipman et al., *Flow Matching for Generative Modeling*, ICLR 2023（**FM 原论文**）
- Liu et al., *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*, ICLR 2023
- Albergo & Vanden-Eijnden, *Building Normalizing Flows with Stochastic Interpolants*, 2023
- Esser et al., *Scaling Rectified Flow Transformers* (SD 3), 2024
- Black et al., *Pi-0: A Vision-Language-Action Flow Model*, 2024

---

> 下一讲（L13）我们再压缩一次：把 ODE 采样压到**单步**——Consistency Models。
