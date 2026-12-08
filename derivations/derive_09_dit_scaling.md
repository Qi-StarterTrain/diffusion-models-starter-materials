# Derivation 09: DiT 的设计选择与 Scaling 分析

> 对应 L11 内容。本手稿分析：
> - AdaLN-Zero 为什么初始是恒等映射、为什么好训（vs 其他条件注入方式）
> - DiT 的计算量从哪来，为什么 patch size 影响质量
> - DiT 的 scaling 规律（Gflops vs FID）及与 LLM 的对比
> - MMDiT 的联合注意力与 cross-attention 的关系
>
> 与 L11 讲义中 📐 标记的对应关系：D1 → §6–7，D2 → §2，D3 → §4，D4 → §8

---

## §1 LayerNorm 与 AdaLN

### 1.1 标准 LayerNorm

```math
\text{LN}(x) = \gamma \odot \frac{x - \mu}{\sigma} + \beta
```

其中 $`\gamma, \beta \in \mathbb{R}^D`$ 是可学参数。

### 1.2 AdaLN（Adaptive LayerNorm）

让 $`\gamma, \beta`$ 依赖于 condition $`c`$：
```math
\gamma(c) = W_\gamma c + b_\gamma
```
```math
\beta(c) = W_\beta c + b_\beta
```

这一思路来自 StyleGAN 的 AdaIN 和 FiLM。DiT 中 LN 本身不带可学的 $`\gamma, \beta`$（`elementwise_affine=False`），全部由条件回归得到。

---

## §2 AdaLN-Zero 设计〔L11 D2〕

### 2.1 增强版 AdaLN

每个 DiT block 内有 attn 与 mlp 两段。条件 $`c`$（timestep embedding + class embedding）经一个线性层回归出 6 组 $`D`$ 维向量 $`\gamma_i, \beta_i, \alpha_i`$：

```
# Attention 分支
h = (1 + γ_1) ⊙ LN(x) + β_1   # AdaLN before attn
x = x + α_1 ⊙ Attn(h)          # gated residual

# MLP 分支
h = (1 + γ_2) ⊙ LN(x) + β_2   # AdaLN before mlp
x = x + α_2 ⊙ MLP(h)          # gated residual
```

$`\alpha`$ 是**逐通道的残差门控**（gate）。写成 $`1 + \gamma`$ 是为了让 $`\gamma = 0`$ 对应"不缩放"。

### 2.2 Zero init

```python
self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim)
nn.init.zeros_(self.adaLN_modulation.weight)
nn.init.zeros_(self.adaLN_modulation.bias)
```

所有 $`\gamma, \beta, \alpha`$ 初始为 0。DiT 还把**最后的输出线性层**也初始化为 0。

---

### 2.3 前向：初始等价 identity

代入 $`\gamma = 0, \beta = 0, \alpha = 0`$：
- $`h = (1+0) \cdot \text{LN}(x) + 0 = \text{LN}(x)`$
- $`x' = x + 0 \cdot \text{Attn}(h) = x`$

每个 block 都是恒等映射，N 个 block 的堆叠也是恒等映射。再加上输出层为 0，**初始网络的输出恒为 0**（即 $`\epsilon`$ 预测为 0、$`\Sigma`$ 分支为 0）。

---

### 2.4 反向：谁先被训练

记 $`(\gamma_1, \beta_1, \alpha_1) = Wc + b`$，$`A = \text{Attn}(h)`$。由链式法则：

- 注意力参数 $`\theta_{\text{attn}}`$：$`\frac{\partial \mathcal{L}}{\partial \theta_{\text{attn}}} = \Big(\frac{\partial \mathcal{L}}{\partial x'} \odot \alpha_1\Big) \frac{\partial A}{\partial \theta_{\text{attn}}}`$，含因子 $`\alpha_1 = 0`$，**初始为 0**
- $`\gamma_1, \beta_1`$：同样经过 $`\alpha_1`$，**初始为 0**
- 门控 $`\alpha_1`$：$`\frac{\partial \mathcal{L}}{\partial \alpha_1} = \frac{\partial \mathcal{L}}{\partial x'} \odot A`$，$`A = \text{Attn}(\text{LN}(x)) \ne 0`$，**非零**

所以只要输出层开始传回梯度（它自己的梯度从第一步起就非零），**门控 $`\alpha`$ 最先被学**，随后注意力/MLP 参数和 $`\gamma, \beta`$ 才开始更新。各 block 是从恒等映射出发、由数据决定"打开多少"。

---

### 2.5 为什么 identity 有利

类比 ResNet 的 identity skip 和 Fixup / ReZero 等零初始化残差：
- 深层网络如果每层都从 identity 起步，初始的前向信号和反向梯度都不会随深度放大或衰减
- 训练开始时网络等价于很浅的网络，逐层"激活"
- 对比 AdaLN（无 Zero）：没有门控，相当于 $`\alpha \equiv 1`$，初始时每个 block 都向残差流加入随机的注意力/MLP 输出，深层堆叠后初始函数远离恒等

---

## §3 与其他条件注入方式对比

DiT 论文在 DiT-XL/2 上比较了 4 种条件注入（训练 400K 步，FID 曲线见论文 Fig. 5）：

| 方式 | 做法 | 额外计算 | 结果排名 |
|------|------|----------|----------|
| In-context | $`t, y`$ 作为 2 个额外 token 拼进序列 | 可忽略 | 4（最差） |
| Cross-attn | 每个 block 加一层 cross-attn 看 $`t, y`$ | 约 +15% Gflops | 3 |
| AdaLN | $`t + y`$ 回归 LN 的 $`\gamma, \beta`$ | 最少 | 2 |
| **AdaLN-Zero** | AdaLN + 门控 $`\alpha`$ + 零初始化 | 最少 | **1** |

为什么 AdaLN-Zero 最好？
- 零初始化让训练从恒等映射出发（§2），收敛更快
- 类别标签和时间步信息量很小，用"全局调制"注入足够，不需要 cross-attn 的逐 token 寻址
- 计算最省，同样的预算可以给更深更宽的网络

注意：结论针对 class-conditional。文本条件信息量大，SD 3 改用联合注意力（§8）。

---

## §4 DiT Scaling〔L11 D3〕

### 4.1 实验设置

DiT 论文训练了 4 种尺寸 × 3 种 patch size（8/4/2）= 12 个模型：

| 尺寸 | 层数 | 宽度 $`d`$ | Heads | Params | Gflops（$`p=2`$） | Gflops（$`p=4`$） |
|------|------|-----------|-------|--------|-------------------|-------------------|
| S | 12 | 384 | 6 | 33M | 6.06 | 1.41 |
| B | 12 | 768 | 12 | 130M | 23.01 | 5.56 |
| L | 24 | 1024 | 16 | 458M | 80.71 | 19.70 |
| XL | 28 | 1152 | 16 | 675M | 118.64 | 29.05 |

统一设置：ImageNet 256、batch 256、AdamW 恒定 lr $`10^{-4}`$，scaling 比较统一训练 400K 步。

### 4.2 Scaling 结果

400K 步、不加 CFG 的 FID-50K（$`p = 2`$）：

| Model | FID |
|-------|-----|
| DiT-S/2 | 68.4 |
| DiT-B/2 | 43.5 |
| DiT-L/2 | 23.3 |
| DiT-XL/2 | 19.5 |

最终 DiT-XL/2 训练 7M 步、加 CFG（scale 1.5）后 FID = **2.27**。这与上表不是同一设置，不能并列比较。

**关键观察**：
1. 加深加宽、减小 patch 都让 FID 下降，在训练全过程中都成立
2. **Gflops 比参数量更能预测 FID**：12 个模型的 Gflops 与 FID 强相关；同一尺寸减小 patch，参数几乎不变、Gflops 约 ×4，FID 明显下降
3. 在测试范围内没有看到平台期

### 4.3 训练计算

训练总计算 ≈ 3 × 前向 Gflops × batch × steps（反向传播约为前向的 2 倍）。

DiT-XL/2 最终模型：
```math
3 \times 118.64 \times 10^9 \times 256 \times 7 \times 10^6 \approx 6.4 \times 10^{20}
```

论文把 FID 画成训练总计算的函数，发现：**达到同样的 FID，大模型需要的训练计算更少**——小模型即使训练更久，也追不上用同样计算训练的大模型。

---

## §5 与 LLM Scaling 对比

### 5.1 LLM (Chinchilla, Hoffmann 2022)

在固定计算预算下，参数量和训练 token 数应同比例增长，经验上：
```math
\text{data tokens} \approx 20 \times \text{params}
```

例：7B 模型应训约 140B tokens。

### 5.2 DiT

DiT 的实验**没有**系统改变数据量：所有模型都在同一个 ImageNet（1.3M 张）上训练多个 epoch。所以：
- 它能说明"计算越多越好""大模型用计算更高效"
- 它**不能**回答 Chinchilla 式的"参数与数据怎么配比"问题，也谈不上与 Chinchilla 相反

### 5.3 SD 3 的 scaling 实验

Esser et al. 2024 (SD 3) 把 MMDiT 的深度从 15 扩到 38（最大约 8B 参数），在大规模图文数据上训练：
- 验证 loss 随模型规模和训练步数平滑下降，没有饱和
- 验证 loss 与 GenEval、人类偏好等评测高度相关

→ **在数据充足的文生图任务上，DiT 类模型同样表现出与 LLM 类似的平滑 scaling**。

---

## §6 计算量分析〔L11 D1〕

### 6.1 一个 block 的乘加次数

设 $`N`$ 个 token、宽度 $`d`$、MLP 扩张 4 倍：

| 部分 | 乘加次数 |
|------|----------|
| Q、K、V 投影 | $`3Nd^2`$ |
| $`QK^\top`$ | $`N^2 d`$ |
| 注意力加权 $`AV`$ | $`N^2 d`$ |
| 输出投影 | $`Nd^2`$ |
| MLP（$`d \to 4d \to d`$） | $`8Nd^2`$ |
| adaLN 调制层（每样本一次） | $`6d^2`$（与 $`N`$ 无关，可忽略） |
| **合计** | $`\approx 12Nd^2 + 2N^2 d`$ |

乘以层数即得一次前向的计算量（DiT 论文的 "Gflops" 按一次乘加计 1）。

**验证**：DiT-XL/2，$`d = 1152`$，28 层，$`N = 256`$：
```math
28 \times (12 \cdot 256 \cdot 1152^2 + 2 \cdot 256^2 \cdot 1152) = 28 \times (4.08 + 0.15) \times 10^9 \approx 118.4\text{ G}
```
与论文 118.64 Gflops 吻合；S/2、B/2、L/2 分别算得 6.04、22.95、80.53，也都吻合。

### 6.2 谁是大头

注意力项占比 $`\frac{2N^2 d}{12Nd^2 + 2N^2 d} = \frac{N}{6d + N}`$：
- DiT-XL/2：$`256 / (6 \cdot 1152 + 256) \approx 3.6\%`$
- 只有当 $`N`$ 与 $`6d`$ 同量级（几千个 token）时，注意力才开始主导

所以在 DiT 的规模下，**FFN 和线性投影是大头**，总计算基本 $`\propto N`$。

### 6.3 参数量

每个 block 的参数：注意力 $`4d^2`$ + MLP $`8d^2`$ + adaLN 调制 $`6d^2`$ = $`18d^2`$。

DiT-XL/2：$`18 \times 1152^2 \times 28 \approx 669\text{M}`$，加上嵌入层和输出层 ≈ 675M。

注意参数量与 $`N`$ 无关，而计算量 $`\propto N`$。这解释了 §4 的观察：**同样的参数，更多 token = 更多计算 = 更好的 FID**。

### 6.4 与 UNet 的对比

卷积层的计算 $`\propto N \cdot k^2 c^2`$，随分辨率**线性**增长；Transformer 的注意力项 $`\propto N^2`$，随分辨率**平方**增长。

- 中低分辨率（$`N`$ 在几百到一两千）：Transformer 的注意力占比小，计算与卷积同为 $`\propto N`$
- 高分辨率或视频（$`N`$ 达数万以上）：注意力项开始主导，需要更大的 patch、更强压缩的 VAE、窗口/分解注意力等手段

---

## §7 Patch size 选择

### 7.1 Trade-off

- 更小的 patch → 更多 token → 更精细、计算更多
- DiT 在 32×32 latent 上用 $`p=2`$ → 16×16 = 256 tokens

### 7.2 数学

设 latent 为 $`L \times L`$，patch size $`p`$：
- token 数 $`N = (L/p)^2`$
- 线性/FFN 部分 $`\propto N \propto 1/p^2`$
- 注意力部分 $`\propto N^2 \propto 1/p^4`$

$`p`$ 减半：线性部分 ×4、注意力部分 ×16。由于 §6.2 中线性部分占绝大多数，**总计算约 ×4**（XL/4 → XL/2：29.05 → 118.64，×4.08）。

$`p`$ 从 2 变 1：$`N = 1024`$，注意力占比升至约 13%，总计算约 ×4.5。DiT 论文没有测试 $`p = 1`$。

### 7.3 SD 3 的选择

SD 3 的 VAE 下采样 8 倍、16 通道，patch size 2：
- 1024×1024 图像 → latent 128×128 → $`N = 64 \times 64 = 4096`$ tokens
- 再加上约 154 个文本 token

此时 $`N`$ 已与 $`6d`$ 同量级，注意力不再可以忽略。

---

## §8 MMDiT：联合注意力的分解〔L11 D4〕

### 8.1 设置

SD 3 的 MMDiT 有两路 token：图像 $`x`$（$`N`$ 个）和文本 $`c`$（$`M`$ 个）。两路各用自己的 QKV、MLP 和 adaLN 权重，但在注意力这一步**拼接成一个序列**做 self-attention。

### 8.2 图像 token 的输出

对一个图像 query $`q`$，记
```math
Z_x = \sum_{j=1}^{N} e^{q^\top k_{x,j}/\sqrt{d}}, \qquad Z_c = \sum_{j=1}^{M} e^{q^\top k_{c,j}/\sqrt{d}}
```

拼接序列上的 softmax 权重为 $`e^{s_j} / (Z_x + Z_c)`$。把求和按来源拆成两部分：
```math
\text{Attn}(q, [K_x; K_c], [V_x; V_c])
= \frac{\sum_j e^{s_{x,j}} v_{x,j} + \sum_j e^{s_{c,j}} v_{c,j}}{Z_x + Z_c}
= \lambda\, \underbrace{\frac{\sum_j e^{s_{x,j}} v_{x,j}}{Z_x}}_{\text{self-attn}} + (1 - \lambda)\, \underbrace{\frac{\sum_j e^{s_{c,j}} v_{c,j}}{Z_c}}_{\text{cross-attn}}
```
其中 $`\lambda = Z_x / (Z_x + Z_c)`$。

**结论**：对图像 token，联合注意力**恰好**是 self-attn 与 cross-attn 的凸组合，混合比例由每个 token、每个 head 根据内容自己决定。

### 8.3 文本 token 的输出

同理，文本 query 的输出是"看文本"与"看图像"的凸组合。也就是说，**文本表示会随图像内容逐层更新**。

在 cross-attn 架构（SD 1.x/2.x、CrossDiT）中，文本只提供 K、V，自身表示在整个去噪网络里不变。

### 8.4 代价

- 注意力项：$`(N + M)^2`$ vs. self-attn + cross-attn 的 $`N^2 + NM`$，多出 $`NM + M^2`$
- 文本流有自己的一套 QKV 和 MLP 权重，参数量增加
- 当 $`N \gg M`$（如 4096 vs 154）时，额外的注意力计算占比很小

---

## §9 与 UNet 的混合架构

### 9.1 U-ViT (Bao et al. 2022/2023)

全部用 Transformer block，但保留 UNet 式的**长跳连**（浅层与深层 token 相加/拼接），条件 $`t, y`$ 作为 token 输入。与 DiT 大约同期，属于另一条设计路线。

### 9.2 Hunyuan-DiT (Tencent 2024)

基于 DiT，加入 U-ViT 式长跳连，用 cross-attn 注入文本（双语 CLIP + T5）。

### 9.3 趋势

主流大模型（SD 3、Flux、Sora 类视频模型）基本都转向纯 Transformer 主干，差异集中在条件注入方式（AdaLN / cross-attn / 联合注意力）和注意力的分解方式上。

---

## §10 实验性自查

### 10.1 Identity init 验证

**block 级**：随机输入，经过一个刚初始化的 DiT block，输出应与输入完全相同。

```python
block = DiTBlock(dim=384, num_heads=6)  # adaLN 层零初始化
x = torch.randn(2, 256, 384)
c = torch.randn(2, 384)
print((block(x, c) - x).abs().max())  # 应为 0
```

**模型级**：因为输出层也是零初始化，刚初始化的完整 DiT 输出应**恒为 0**（不是"等于输入"）。

```python
out = model(x_noisy, t, y)
print(out.abs().max())  # 应为 0
```

nb08 §3 给出 block 级验证。

---

### 10.2 AdaLN-Zero gradient 检查

按 §2.4，第一次反向传播时：
- 输出层的梯度非零
- 若输出层也是零初始化，则所有 block 内的梯度在第一步都为 0（梯度要经过为 0 的输出层权重）
- 第一步更新后，输出层不再为 0，门控 $`\alpha`$ 的梯度随之变为非零，然后才轮到注意力/MLP 参数

可以打印前几步各组参数的 grad norm 来观察这个"逐级解锁"的顺序。

---

## §11 自查题

1. 推导 AdaLN-Zero 在初始化时让 block 退化为恒等映射，并说明第一步哪些参数梯度为 0
2. 用 §6.1 的公式计算 DiT-L/2 和 DiT-XL/4 的前向 Gflops，与论文对比
3. DiT-XL/2 推到 512×512（latent 64×64，$`p = 2`$）时，注意力占比是多少？总计算是 256×256 的几倍？
4. 推导 MMDiT 中图像 token 的联合注意力 = self-attn 与 cross-attn 的凸组合
5. 为什么 DiT 的实验不能说明它与 Chinchilla scaling law 相同或相反？

---

## §12 参考

- Peebles & Xie, *Scalable Diffusion Models with Transformers*, ICCV 2023
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla), 2022
- Esser et al., *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis* (SD 3), 2024
- Bao et al., *All are Worth Words: A ViT Backbone for Diffusion Models* (U-ViT), CVPR 2023
- Li et al., *Hunyuan-DiT*, 2024
