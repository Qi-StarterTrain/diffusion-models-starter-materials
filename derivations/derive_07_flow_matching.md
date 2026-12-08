# Derivation 07: Flow Matching 与 Conditional FM 等价性

> 对应 L12 内容。本手稿严格证明：
> - Flow Matching loss 不可直接计算（要求未知的边缘 $`u_t`$）
> - Conditional Flow Matching loss **梯度等价**于 FM loss
> - 因此 CFM 可以训练（条件 $`u_t(x|x_1)`$ 解析可得）
> - 速度、噪声、数据、score 四种预测可以互相换算（§7.5）
>
> 与 L12 讲义中 📐 标记的对应关系：D1 → §2–3，D2 → §4.3 Lemma 1，D3 → §6，D4 → §7.2–7.3，D5 → §7.5

---

## §1 设置与记号

- $`t \in [0, 1]`$：时间
- $`p_0 = \mathcal{N}(0, I)`$：先验
- $`p_1 = p_{\text{data}}`$：目标
- $`\{p_t\}_{t \in [0,1]}`$：连接 $`p_0`$ 与 $`p_1`$ 的**概率路径**
- $`v_\theta(x, t)`$：神经网络预测的向量场

我们希望训练 $`v_\theta`$ 使得 ODE $`dx/dt = v_\theta(x, t)`$ 沿路径 $`p_t`$ 传输。

---

## §2 Continuity Equation 与生成向量场〔L12 D1〕

### 2.1 定义

向量场 $`u_t(x)`$ 称为**生成 $`p_t`$**，如果它满足 continuity equation：
```math
\frac{\partial p_t}{\partial t} + \nabla \cdot (p_t u_t) = 0
```

直觉：$`u_t`$ 描述每个点的"流速"，使得密度按 $`p_t`$ 演化。

---

### 2.2 唯一性？

**不**。给定 $`p_t`$，可能有多个 $`u_t`$ 满足 continuity equation（差一个"divergence-free"分量）。

但训练我们只需**一个**合理的 $`u_t`$。

---

## §3 FM Loss（不可直接计算）

### 3.1 朴素 loss

```math
\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t \sim U[0,1], x \sim p_t}\left[\|v_\theta(x, t) - u_t(x)\|^2\right]
```

### 3.2 为什么不可行

我们**不知道** $`u_t(x)`$ 的解析形式！

- $`p_t`$ 是边缘分布，含数据分布信息
- $`u_t`$ 是从 $`p_t`$ 推出的（满足 continuity equation）
- 没有 closed form

---

## §4 引入条件路径

### 4.1 关键概念

引入条件随机变量 $`x_1 \sim p_{\text{data}}`$。定义**条件概率路径** $`p_t(x | x_1)`$：
- $`t=0`$：某固定分布（如 $`\mathcal{N}(0, I)`$）
- $`t=1`$：在 $`x_1`$ 附近的点状分布

显然：
```math
p_t(x) = \int p_t(x|x_1) p_{\text{data}}(x_1) \, dx_1
```

### 4.2 条件向量场

类似定义条件向量场 $`u_t(x | x_1)`$，满足条件 continuity equation：
```math
\frac{\partial p_t(x|x_1)}{\partial t} + \nabla_x \cdot \bigl(p_t(x|x_1) u_t(x|x_1)\bigr) = 0
```

---

### 4.3 关键性质：边际化

**Lemma 1**〔L12 D2〕：边缘向量场可以表达为：
```math
u_t(x) = \int u_t(x|x_1) \cdot \frac{p_t(x|x_1) p_{\text{data}}(x_1)}{p_t(x)} \, dx_1
```

或者用条件期望写：
```math
u_t(x) = \mathbb{E}_{x_1 \sim p(x_1|x_t=x)}[u_t(x|x_1)]
```

—— 边缘向量场是条件向量场的（数据后验下的）期望。

**证明**：对 $`p_t(x) = \int p_t(x|x_1) p_{\text{data}}(x_1) dx_1`$ 两边对 $`t`$ 求导：
```math
\frac{\partial p_t}{\partial t} = \int \frac{\partial p_t(x|x_1)}{\partial t} p_{\text{data}}(x_1) dx_1
```

代入条件 continuity equation：
```math
= -\int \nabla_x \cdot (p_t(x|x_1) u_t(x|x_1)) p_{\text{data}}(x_1) dx_1
```

```math
= -\nabla_x \cdot \int p_t(x|x_1) u_t(x|x_1) p_{\text{data}}(x_1) dx_1
```

把这与边缘 continuity equation 比较：
```math
\frac{\partial p_t}{\partial t} = -\nabla \cdot (p_t u_t)
```

得：
```math
p_t(x) u_t(x) = \int p_t(x|x_1) u_t(x|x_1) p_{\text{data}}(x_1) dx_1
```

除以 $`p_t(x)`$：
```math
u_t(x) = \int u_t(x|x_1) \cdot \frac{p_t(x|x_1) p_{\text{data}}(x_1)}{p_t(x)} dx_1
```

注意 $`\frac{p_t(x|x_1) p_{\text{data}}(x_1)}{p_t(x)} = p(x_1 | x_t = x)`$（Bayes），所以：
```math
u_t(x) = \mathbb{E}_{x_1 \sim p(x_1|x)}[u_t(x|x_1)] \quad \square
```

---

## §5 CFM Loss

### 5.1 定义

```math
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t, x_1, x_t \sim p_t(\cdot|x_1)}\left[\|v_\theta(x_t, t) - u_t(x_t | x_1)\|^2\right]
```

**注意**：$`x_1 \sim p_{\text{data}}`$，然后 $`x_t \sim p_t(\cdot | x_1)`$。

### 5.2 可计算性

- $`u_t(x | x_1)`$：我们**设计** $`p_t(x|x_1)`$ 时让它解析（见 §6）
- $`x_t \sim p_t(\cdot|x_1)`$：从条件路径采样

所以 $`\mathcal{L}_{\text{CFM}}`$ 完全可计算。

---

## §6 等价性主定理

### 6.1 Theorem (Lipman et al. 2023)〔L12 D3〕

对所有 $`\theta`$：
```math
\nabla_\theta \mathcal{L}_{\text{FM}}(\theta) = \nabla_\theta \mathcal{L}_{\text{CFM}}(\theta)
```

即：训练 CFM 等价于训练 FM（关于参数的梯度相同）。

---

### 6.2 证明

展开 CFM 平方项：
```math
\mathcal{L}_{\text{CFM}} = \mathbb{E}\left[\|v_\theta\|^2 - 2 \langle v_\theta, u_t(x|x_1)\rangle + \|u_t(x|x_1)\|^2\right]
```

第一项 $`\|v_\theta\|^2`$ 不依赖 $`x_1`$（在 $`\theta`$ 与 $`x_t`$ 给定时），所以：
```math
\mathbb{E}_{x_1, x_t}[\|v_\theta(x_t, t)\|^2] = \mathbb{E}_{x_t}[\|v_\theta(x_t, t)\|^2]
```

第三项 $`\|u_t(x|x_1)\|^2`$ 与 $`\theta`$ 无关，求梯度为 0。

第二项是关键：
```math
\mathbb{E}_{x_1, x_t}[\langle v_\theta(x_t, t), u_t(x_t | x_1)\rangle]
```

把 $`x_1`$ 的期望"换"到内部：
```math
= \mathbb{E}_{x_t}\left[\langle v_\theta(x_t, t), \mathbb{E}_{x_1|x_t}[u_t(x_t|x_1)]\rangle\right]
```
```math
= \mathbb{E}_{x_t}\left[\langle v_\theta(x_t, t), u_t(x_t)\rangle\right] \quad \text{(用 Lemma 1)}
```

类似展开 FM loss：
```math
\mathcal{L}_{\text{FM}} = \mathbb{E}_{x_t}[\|v_\theta\|^2 - 2\langle v_\theta, u_t(x_t)\rangle + \|u_t\|^2]
```

两个 loss 的差异：
```math
\mathcal{L}_{\text{CFM}} - \mathcal{L}_{\text{FM}} = \mathbb{E}[\|u_t(x|x_1)\|^2 - \|u_t(x)\|^2]
```

—— 这个差是**与 $`\theta`$ 无关的常数**（关于训练）。

所以梯度相同：
```math
\nabla_\theta \mathcal{L}_{\text{CFM}} = \nabla_\theta \mathcal{L}_{\text{FM}} \quad \square
```

---

### 6.3 启示

虽然 $`\mathcal{L}_{\text{CFM}}`$ 和 $`\mathcal{L}_{\text{FM}}`$ 数值上**不同**，但它们对 $`\theta`$ 的偏导**完全相同**。

所以：**用 CFM 训练，等于（梯度意义上）训练 FM**。

---

## §7 设计条件路径与向量场

### 7.1 通用形式

设条件路径形如：
```math
p_t(x|x_1) = \mathcal{N}(\mu_t(x_1), \sigma_t^2 I)
```

其中 $`\mu_t(x_1), \sigma_t`$ 是设计的函数：
- $`t=0`$：$`\mu_0 = 0, \sigma_0 = 1`$（标准高斯）
- $`t=1`$：$`\mu_1 = x_1, \sigma_1 \approx 0`$（点状）

### 7.2 推导条件向量场〔L12 D4〕

设 $`x_t = \mu_t(x_1) + \sigma_t \epsilon`$（重参数化，$`\epsilon \sim \mathcal{N}(0, I)`$）。

那么：
```math
\frac{dx_t}{dt} = \dot\mu_t(x_1) + \dot\sigma_t \epsilon
```

由 $`\epsilon = (x_t - \mu_t)/\sigma_t`$：
```math
\dot x_t = \dot\mu_t + \dot\sigma_t \cdot \frac{x_t - \mu_t}{\sigma_t}
```

这就是 $`u_t(x_t | x_1)`$。

---

### 7.3 Linear Path（Rectified Flow）〔L12 D4〕

取 $`\mu_t = t \cdot x_1, \sigma_t = 1 - t`$：
- $`t=0`$：$`\mu=0, \sigma=1`$ ✓
- $`t=1`$：$`\mu=x_1, \sigma=0`$ ✓

即 $`x_t = t \cdot x_1 + (1-t) \cdot \epsilon`$（$`\epsilon`$ 就是 L12 中的 $`x_0`$）。

代入 §7.2，$`\dot\mu_t = x_1, \dot\sigma_t = -1`$：
```math
u_t(x \mid x_1) = x_1 - \frac{x - t x_1}{1-t} = \frac{x_1 - x}{1-t}
```

作为 $`x`$ 的函数，条件速度场指向 $`x_1`$，大小随 $`t \to 1`$ 增大。在训练样本点 $`x = x_t = t x_1 + (1-t)\epsilon`$ 处取值：
```math
u_t(x_t \mid x_1) = \frac{x_1 - t x_1 - (1-t)\epsilon}{1-t} = x_1 - \epsilon
```

也可以直接对 $`x_t = t x_1 + (1-t)\epsilon`$ 关于 $`t`$ 求导（固定 $`x_1, \epsilon`$）得到同一结果。

**简洁极了**——训练目标就是数据与噪声之差，与 $`t`$ 无关。

**关于 $`t = 1`$ 的奇异性**：$`\sigma_1 = 0`$ 时 $`u_t(x|x_1)`$ 的表达式在 $`t=1`$ 处分母为 0。Lipman et al. 为此取 $`\sigma_t = 1 - (1 - \sigma_{\min})t`$，$`\sigma_{\min}`$ 很小（如 $`10^{-4}`$），使 $`p_1(x|x_1) = \mathcal{N}(x_1, \sigma_{\min}^2 I)`$。实践中训练目标 $`x_1 - \epsilon`$ 本身没有奇异性，Rectified Flow 直接取 $`\sigma_{\min} = 0`$。

---

### 7.4 训练 loss（具体）

```math
\mathcal{L}_{\text{Rect}} = \mathbb{E}_{t, x_1, \epsilon}\left[\|v_\theta(x_t, t) - (x_1 - \epsilon)\|^2\right]
```

其中 $`x_t = t x_1 + (1-t) \epsilon`$。

—— 这就是 SD 3 / Pi-0 用的 loss（SD 3 / diffusers 的时间方向与此相反：$`t=1`$ 是噪声，目标为 $`\epsilon - x_1`$）。

---

### 7.5 速度 / 噪声 / 数据 / score 的互换〔L12 D5〕

**问题**：DDPM 训练 $`\epsilon`$-prediction，FM 训练 $`v`$-prediction，二者是什么关系？

考虑一般的高斯条件路径（§7.1 中 $`\mu_t = \alpha_t x_1`$）：
```math
x_t = \alpha_t x_1 + \sigma_t \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)
```

记后验均值 $`\hat{x}_1(x) = \mathbb{E}[x_1 \mid x_t = x]`$，$`\hat{\epsilon}(x) = \mathbb{E}[\epsilon \mid x_t = x]`$。

**Step 1：速度用 $`\hat x_1, \hat\epsilon`$ 表示。** 训练样本处的条件速度为 $`u_t = \dot\alpha_t x_1 + \dot\sigma_t \epsilon`$。由 Lemma 1（§4.3），边缘速度是它的后验期望：
```math
v(x, t) = \dot\alpha_t\, \hat{x}_1 + \dot\sigma_t\, \hat{\epsilon}
```

**Step 2：$`\hat x_1`$ 与 $`\hat\epsilon`$ 的约束。** 对 $`x_t = \alpha_t x_1 + \sigma_t \epsilon`$ 两边取条件期望 $`\mathbb{E}[\cdot \mid x_t = x]`$：
```math
x = \alpha_t \hat{x}_1 + \sigma_t \hat{\epsilon}
```

**Step 3：score 与 $`\hat\epsilon`$（Tweedie）。** 由于 $`p_t(x \mid x_1) = \mathcal{N}(\alpha_t x_1, \sigma_t^2 I)`$，
```math
\nabla_x \log p_t(x) = \mathbb{E}_{x_1 \mid x}\big[\nabla_x \log p_t(x \mid x_1)\big] = \mathbb{E}\Big[-\frac{x - \alpha_t x_1}{\sigma_t^2} \,\Big|\, x\Big] = -\frac{\hat{\epsilon}}{\sigma_t}
```
（第一个等号与 Lemma 1 的证明同理：$`\nabla p_t = \int \nabla p_t(x|x_1) p_{\text{data}}(x_1) dx_1`$，再除以 $`p_t`$。）

**Step 4：联立。** 由 Step 2 得 $`\hat{x}_1 = (x - \sigma_t \hat\epsilon)/\alpha_t`$，代入 Step 1：
```math
v(x, t) = \frac{\dot\alpha_t}{\alpha_t}\, x + \Big(\dot\sigma_t - \frac{\dot\alpha_t}{\alpha_t}\sigma_t\Big)\hat{\epsilon}
```
再用 Step 3 的 $`\hat\epsilon = -\sigma_t \nabla \log p_t`$：
```math
\boxed{\, v(x, t) = \frac{\dot\alpha_t}{\alpha_t}\, x + \sigma_t\Big(\frac{\dot\alpha_t}{\alpha_t}\sigma_t - \dot\sigma_t\Big) \nabla_x \log p_t(x) \,}
```

**特例：直线路径**（$`\alpha_t = t, \sigma_t = 1-t`$）：
```math
v = \hat{x}_1 - \hat{\epsilon}, \qquad \hat{x}_1 = x + (1-t)v, \qquad \hat{\epsilon} = x - t v, \qquad v = \frac{x + (1-t)\nabla \log p_t(x)}{t}
```

**特例：DDPM / VP 路径**（$`\alpha_t = \sqrt{\bar\alpha}`$，$`\sigma_t = \sqrt{1-\bar\alpha}`$，按 $`t`$ 重新参数化）：$`\epsilon`$-prediction 网络 $`\epsilon_\theta \approx \hat\epsilon`$ 直接代入 Step 4 的第一个式子就得到速度场，即 probability flow ODE（L06）。所以 **$`\epsilon`$-prediction 与 $`v`$-prediction 只是同一个后验量的不同参数化**，区别在于路径 $`(\alpha_t, \sigma_t)`$ 和 loss 在各 $`t`$ 上的加权。

**推论（CFG）**：$`v`$ 是 score 的仿射函数，且两个系数只与 $`t`$ 有关、与条件 $`c`$ 无关，所以
```math
v_{\text{uncond}} + s\,(v_{\text{cond}} - v_{\text{uncond}}) \;\Longleftrightarrow\; \nabla\log p_t(x) + s\,\big(\nabla\log p_t(x|c) - \nabla\log p_t(x)\big)
```
在 $`v`$ 空间做 CFG 与在 score 空间做 CFG（L08）完全等价。

---

## §8 OT 视角

### 8.1 Optimal Transport：条件层面 vs 整体层面

OT 给出从 $`p_0`$ 到 $`p_1`$ 的**最优**传输（Wasserstein-2 距离最小），其插值路径是 McCann 位移插值：每个粒子沿**直线**从 $`x_0`$ 走到 $`T(x_0)`$，$`T`$ 为最优传输映射。

要区分两层：

- **条件层面（成立）**：给定 $`x_1`$，从 $`\mathcal{N}(0, I)`$ 到 $`\mathcal{N}(x_1, \sigma_{\min}^2 I)`$ 的 OT 映射是 $`x \mapsto \sigma_{\min} x + x_1`$，其位移插值正是 §7.3 的直线路径（取 $`\sigma_{\min} \to 0`$）。这就是 Lipman et al. 称之为 "OT 条件路径" 的原因。
- **整体层面（一般不成立）**：训练时 $`x_0 = \epsilon`$ 与 $`x_1`$ **独立**配对，而不是按最优映射 $`T`$ 配对。由 Lemma 1，边缘速度是交叉直线速度的后验平均，所以学到的整体流**一般不是** $`p_0 \to p_1`$ 的 OT，ODE 轨迹也**不是直线**。

---

### 8.2 为什么 linear 仍然好

- **几何**：条件路径是直线、匀速，没有 VP 路径那种由 schedule 带来的额外弯曲，学到的整体轨迹通常更直，少步 ODE 积分误差更小（但并非零，见 §9）
- **实践**：Liu et al. (2022) 显示 Rectified Flow 在少步采样下优于同设置的 VP 扩散；SD 3 (Esser et al. 2024) 在大规模受控比较中，Rectified Flow 配合 logit-normal $`t`$ 采样综合排名第一
- **反例提醒**：在 2D moons 上（L12 §6.2 的图、nb09），1 步 Euler 采样会坍缩到数据均值，说明整体轨迹确实是弯的

---

## §9 Reflow（拉直 trick）

### 9.1 动机

条件路径是直线，但**学到的** $`v_\theta`$ 产生的 ODE 轨迹**不是直线**：不同 $`(x_0, x_1)`$ 配对的直线在空间中交叉，在交叉点 $`x`$ 处，Lemma 1 让网络学到的是这些直线方向的后验平均，于是轨迹被"掰弯"。

另一方面，ODE 轨迹互不交叉（解唯一）。这启发我们：**如果用 ODE 自己的端点来配对**，配对之间就不会交叉，直线也就能被精确学到。

### 9.2 Reflow 算法

1. 用第一阶段训好的 $`v_\theta^{(1)}`$，从 $`x_0 \sim \mathcal{N}(0, I)`$ 解 ODE 得到 $`x_1^{\text{pred}}`$，收集大量 $`(x_0, x_1^{\text{pred}})`$ 配对
2. 在这些**确定性配对**上（而非独立随机配对）用同样的直线 CFM loss 重新训练 $`v_\theta^{(2)}`$
3. 新配对来自互不交叉的 ODE 轨迹，交叉大幅减少，学到的轨迹更直

Liu et al. 证明 reflow 不增加传输代价（对任意凸代价），并且边缘分布保持不变。实证：1–2 次 reflow 后，1-step 采样质量显著改善（再配合蒸馏效果更好）。

---

## §10 Generalized FM（拓展）

### 10.1 Stochastic Interpolants (Albergo 2023)

更一般的形式：
```math
x_t = \alpha_t \cdot x_1 + \sigma_t \cdot \epsilon + \beta_t \cdot \xi
```

加入 $`\xi`$ 是另一个随机源。可以 unify DDPM 和 FM。

### 10.2 Schrodinger Bridge

OT 加上"路径熵"约束。给出概率最大的 stochastic path（不是 deterministic）。

详见 De Bortoli 2021。

---

## §11 自查题

1. 复述 CFM 与 FM 等价性证明（不看讲义）
2. 推导 linear path 的 $`u_t(x|x_1)`$
3. 解释为什么 reflow 能改善 1-step quality
4. 写出 OT 路径与 linear path 的关系：哪一层是 OT，哪一层不是？
5. 对直线路径，由 $`v`$ 写出 $`\hat{x}_1`$、$`\hat{\epsilon}`$ 和 score；再对 VP 路径写出 $`\epsilon_\theta \to v`$ 的换算式
6. 用 Lemma 1 解释：为什么 1 步 Euler 采样会坍缩到数据均值？

---

## §12 参考

- Lipman et al., *Flow Matching for Generative Modeling*, ICLR 2023
- Liu et al., *Rectified Flow*, ICLR 2023
- Albergo & Vanden-Eijnden, *Stochastic Interpolants*, 2023
- Esser et al., *SD 3*, 2024
