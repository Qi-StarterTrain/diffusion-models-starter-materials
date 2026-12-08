# L11: Diffusion Transformer (DiT)（W10）

> **目标**：理解为什么 Transformer 成为新一代扩散模型的主干（SD 3, Sora, Flux）
> **前置**：Vision Transformer, L09 (LDM)
> **核心问题**：UNet 是扩散模型的"宿命"吗？

---

## §1 课程定位

L05-L09：所有扩散模型 = UNet + 加噪 + 去噪。
本讲：颠覆这个等式。

**DiT (Peebles & Xie, ICCV 2023)** 证明：把 UNet 全换成 Transformer，扩散模型在 class-conditional ImageNet 上 SOTA。

之后：
- **SD 3** 用 MMDiT（带 text 流的 DiT）
- **Sora** 用 DiT for video
- **Flux** 也用 MMDiT 变种

UNet 时代正在结束。

### 本讲关键推导一览

正文中用 📐 **D1**–**D4** 标出对应位置。完整推导见 `derivations/derive_09_dit_scaling.md`。

| # | 推导 | 结论 | 讲义位置 | derive_09 | 课上处理 |
|---|------|------|----------|-----------|----------|
| D1 | **Patchify 与计算量** | $`N = (L/p)^2`$；每 block 约 $`12Nd^2 + 2N^2d`$ 次乘加，可复现论文的 Gflops；DiT 规模下 FFN/投影占 95% 以上，所以 $`p`$ 减半时总计算量约 ×4（不是 ×16） | §3.2 | §6–7 | 讲结论，现场核对 XL/2 = 118.6 Gflops |
| D2 | **AdaLN-Zero 初始为恒等映射** | $`\alpha = \gamma = \beta = 0 \Rightarrow x' = x`$；初始时注意力/MLP 参数梯度为 0，门控 $`\alpha`$ 先学 | §3.5 | §2 | **板书推导** |
| D3 | **Scaling 看计算量** | FID 随 Gflops 单调下降；训练总计算 ≈ 3 × Gflops × batch × steps | §4 | §4 | 讲结论 |
| D4 | **MMDiT 联合注意力分解** | 图像 token 的联合注意力 = self-attn 与 cross-attn 的凸组合，权重由数据决定；文本 token 也被图像更新 | §5.2 | §8 | 讲结论 + 一行公式 |

---

## §2 为什么 UNet 走到尽头

### 2.1 UNet 的设计假设

UNet 适合扩散的核心理由：
1. **多尺度**：encoder-decoder 处理不同 frequency
2. **跳跃连接**：保留细节
3. **空间归纳偏置**：卷积参数效率高

### 2.2 这些假设在大模型时代变成枷锁

| 假设 | 问题 |
|------|------|
| 多尺度 | Transformer 通过 attention 自学多尺度 |
| 跳跃连接 | 信息在 attention 里全连接 |
| 空间归纳偏置 | 大数据下不需要 inductive bias |
| ResBlock 容量有限 | 难扩到 GPT-3 那种规模 |
| FFN 在 UNet 里很短 | 但 LLM 经验显示 FFN 越深越好 |

**关键洞察**：DiT 论文表明，扩散模型也有与 LLM 类似的 scaling 行为——**前向计算量（Gflops）越大，FID 越好**。要方便地加深、加宽、加 token，架构最好**同质化**（homogeneous），而不是 UNet 这种"先收缩再扩张"。

---

## §3 DiT 架构

### 3.1 整体流程

```
1. Patchify：z (B, 4, 32, 32) → tokens (B, 256, D)
2. Transformer blocks × N
3. Linear head: (B, 256, D) → (B, 256, 2 * 4 * p²)
4. Unpatchify: (B, 256, 2*4*p²) → (B, 8, 32, 32)   # 前 4 通道 = ε，后 4 通道 = Σ（见 §6.1）
```

完全 Transformer，没有卷积（VAE 编解码器除外，它在 DiT 之外）。

![DiT 架构图](figures/L11_dit_architecture.png)

*图源：Peebles & Xie, ICCV 2023, Figure 3。*

读图要点：
- **左**：整体流程。噪声 latent 经 Patchify 成 token，timestep $`t`$ 和 label $`y`$ 经 Embed 成条件向量，再过 N 个 DiT Block，最后用 Layer Norm + Linear 输出**两路结果**：Noise（$`\epsilon`$）和 $`\Sigma`$，各 32×32×4（见 §6.1）。
- **中**：adaLN-Zero block（§3.5）。条件经 MLP 回归出 6 组参数：$`\gamma_1, \beta_1`$ 和 $`\gamma_2, \beta_2`$ 做 LN 后的 Scale/Shift，$`\alpha_1, \alpha_2`$ 在残差相加前做 Scale（门控）。
- **右两个（灰色）**：被比较的另两种条件注入方式（§3.4）：Cross-Attention 多一层 cross-attn；In-Context 把条件当作额外 token 拼进序列。

---

### 3.2 Patchify

Latent $`z \in \mathbb{R}^{4 \times 32 \times 32}`$（SD VAE 输出），patch size $`p = 2`$：

```python
# z 是 (B, 4, 32, 32)
# 拆成 patches: (B, 16×16, 4×2×2) = (B, 256, 16)
patches = z.unfold(2, p, p).unfold(3, p, p).reshape(B, 4*p*p, -1).transpose(1, 2)
tokens = linear_proj(patches)  # (B, 256, D)
```

**$`p`$ 选 1 vs 2 vs 4**：
- $`p=1`$：32×32 = 1024 tokens（attention 计算量约为 $`p=2`$ 的 16 倍；论文未测试）
- $`p=2`$：16×16 = 256 tokens（DiT 最佳配置）
- $`p=4`$：8×8 = 64 tokens
- $`p=8`$：4×4 = 16 tokens

token 数 $`N = (32/p)^2`$。$`p`$ 几乎不改变参数量，但显著改变计算量，进而改变质量（见 §4）。

> 📐 **D1 Patchify 与计算量**（derive_09 §6–7）

宽度 $`d`$、$`N`$ 个 token 的一个 Transformer block（MLP 扩张 4 倍），乘加次数约为：
```math
\underbrace{4Nd^2}_{QKV + \text{输出投影}} + \underbrace{8Nd^2}_{\text{MLP}} + \underbrace{2N^2 d}_{QK^\top \text{ 与 } AV} = 12Nd^2 + 2N^2 d
```
乘以深度即得每次前向的计算量（DiT 论文的 "Gflops" 按一次乘加计 1）。代入 DiT-XL/2（$`d = 1152`$，28 层，$`N = 256`$）：
```math
28 \times (12 \cdot 256 \cdot 1152^2 + 2 \cdot 256^2 \cdot 1152) \approx 118.4\text{ G}
```
与论文的 118.64 Gflops 基本一致（S/B/L 同样吻合）。由此得到两个结论：
- 注意力项 $`2N^2d`$ 只占约 4%，**FFN 和投影才是大头**
- $`p`$ 减半 → $`N`$ ×4 → 总计算量约 ×4（XL/4 的 29.05 → XL/2 的 118.64），参数量几乎不变

---

### 3.3 Position Embedding

Sinusoidal 2D position embedding，加到 patch embedding：
```python
pos_emb = get_2d_sincos_pos_embed(D, grid_size=16)  # (256, D)
tokens = tokens + pos_emb
```

---

### 3.4 DiT Block

每个 block 含 self-attention + FFN（标准 transformer）+ **条件注入**。

DiT 论文比较 4 种条件注入方式（DiT-XL/2，训练 400K 步，FID 曲线见论文 Fig. 5）：

| 方式 | 描述 | 额外计算 | 结果排名 |
|------|------|----------|----------|
| In-context | 把 t, y 当 token 拼到 sequence 前 | 可忽略 | 4（最差） |
| Cross-attention | 像 SD：用条件做 cross-attn | 约 +15% Gflops | 3 |
| AdaLN | 用条件回归 LN 的 γ, β | 最少 | 2 |
| **AdaLN-Zero** | AdaLN + 回归残差门控 α，且调制层零初始化 | 最少 | **1（最好）** |

—— **AdaLN-Zero 胜出，且计算量最小**。注意：这里的条件只有 t 和 class label（信息量很小）。

---

### 3.5 AdaLN-Zero（必看）

```python
class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads):
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = MLP(dim)

        # 关键：6 个 scale + shift（attn 前 LN、attn 后 residual、mlp 前 LN、mlp 后 residual）
        self.adaLN = nn.Linear(cond_dim, 6 * dim)
        nn.init.zeros_(self.adaLN.weight)  # ← Zero init!
        nn.init.zeros_(self.adaLN.bias)

    def forward(self, x, c):
        # c 是条件 embedding (B, cond_dim)
        gamma1, beta1, alpha1, gamma2, beta2, alpha2 = self.adaLN(c).chunk(6, dim=-1)

        # Attn 分支
        h = modulate(self.norm1(x), gamma1, beta1)   # = (1+γ) * LN(x) + β
        x = x + alpha1.unsqueeze(1) * self.attn(h)   # alpha 控制残差强度

        # MLP 分支
        h = modulate(self.norm2(x), gamma2, beta2)
        x = x + alpha2.unsqueeze(1) * self.mlp(h)
        return x
```

**关键设计**：
- 6 个调制（gamma, beta, alpha for attn 与 mlp）
- adaLN 投影**初始化为 0** → 所有调制初始 0 → block 退化为 identity

**初始等价 identity** 让 DiT 像 ResNet 一样易训。

> 📐 **D2 AdaLN-Zero 初始为恒等映射**（derive_09 §2）

以 attention 分支为例（MLP 分支相同）：
```math
x' = x + \alpha_1 \odot \text{Attn}\big((1 + \gamma_1) \odot \text{LN}(x) + \beta_1\big), \qquad (\gamma_1, \beta_1, \alpha_1) = W c + b
```
- **前向**：$`W = 0, b = 0 \Rightarrow \alpha_1 = 0 \Rightarrow x' = x`$，整个 block 是恒等映射
- **反向**：注意力参数的梯度带一个因子 $`\alpha_1`$，初始为 0；而 $`\partial \mathcal{L} / \partial \alpha_1 = \frac{\partial \mathcal{L}}{\partial x'} \odot \text{Attn}(\text{LN}(x)) \ne 0`$。所以一旦输出层开始回传梯度（它本身也是零初始化，第一步后就不再为 0），**最先学的是门控 $`\alpha`$**，各 block 再逐步"打开"
- 对比 AdaLN（无 Zero）：$`\alpha \equiv 1`$，初始时每个 block 都向残差流加入随机的注意力输出，深层堆叠后初始函数远离恒等

DiT 还把最后的输出线性层也初始化为 0，所以**初始网络输出恒为 0**。nb08 §3 可以直接验证 block 的恒等性。

---

### 3.6 条件 c 的构造

$`c`$ 是 time + class embedding 之和：

```python
t_emb = timestep_embedding(t, D)  # sinusoidal
y_emb = label_embedding(y, D)      # learned
c = t_emb + y_emb                  # 简单相加
```

For text-conditional（SD 3）：**不用 cross-attn**。文本 token 序列与图像 token 拼接后做联合 self-attention（MMDiT，见 §5）；timestep embedding + pooled 文本向量（CLIP）→ AdaLN 调制。

---

## §4 Scaling Properties

DiT 论文训练了 4 种尺寸（S/B/L/XL）× 3 种 patch size（8/4/2）共 12 个模型，统一在 ImageNet 256 上训练 400K 步、**不加 CFG** 比较 FID-50K：

| Model | Params | Gflops | FID-50K（400K 步，无 CFG） |
|-------|--------|--------|----------------------------|
| DiT-S/2 | 33M | 6.06 | 68.4 |
| DiT-B/2 | 130M | 23.01 | 43.5 |
| DiT-L/2 | 458M | 80.71 | 23.3 |
| DiT-XL/2 | 675M | 118.64 | 19.5 |

最终的 **DiT-XL/2** 继续训练到 7M 步，加 CFG（scale = 1.5）后 FID = **2.27**，是当时 ImageNet 256 class-conditional 的 SOTA。注意 2.27 与上表**不是同一设置**，不能放在同一列比较。

**关键启示**：
1. **决定质量的是计算量，而不是参数量**。同一尺寸下把 patch 从 8 缩到 2，参数几乎不变，但 token 数 ×16、Gflops 大幅增加，FID 显著下降。论文画出 Gflops vs FID，12 个模型几乎落在一条线上。
2. 在所测范围内**没有看到平台期**。这是 SD 3 (8B) 和 Sora 继续往大做的经验依据。

> 📐 **D3 Scaling 看计算量**（derive_09 §4）

- **参数与计算的关系**：每个 block 的参数约 $`12d^2`$（注意力 + MLP）加 $`6d^2`$（adaLN 调制层），XL/2 为 $`18 \times 1152^2 \times 28 \approx 669\text{M}`$，与 675M 吻合。前向计算中只有 $`12d^2`$ 那部分要乘以 token 数 $`N`$（调制层每个样本只算一次）。所以**同样参数、更多 token = 更多计算**，这就是 patch size 影响质量的原因
- **训练总计算** ≈ 3 × 前向 Gflops × batch × steps（反向约为前向的 2 倍）。DiT-XL/2：$`3 \times 118.64\text{ G} \times 256 \times 7\text{M} \approx 6.4 \times 10^{20}`$
- 论文还发现：在相同训练总计算下，**大模型比小模型效率更高**（达到同样 FID 所需的训练计算更少）

---

## §5 MMDiT（SD 3 用）

SD 3 (Esser et al., 2024) 把 DiT 扩展为 **Multi-Modal DiT**。

### 5.1 核心差异

DiT：条件（t、class）只进 AdaLN（影响 LN 的 γ, β 和门控 α）
MMDiT：text 与 image 在**同一序列**做 self-attention（双流并行）

```
       Image tokens:   [img_1, img_2, ..., img_256]  (256 tokens)
       Text tokens:    [txt_1, txt_2, ..., txt_M]    (M tokens；SD 3 中 CLIP + T5 共 154 个)
       Joint sequence: concat → 256 + M tokens
       Attention: full self-attn between all 256 + M
```

但两个流**用不同的 weights**（image stream 的 W_q, W_k, W_v 与 text stream 不同）。

---

### 5.2 为什么这么设计

直觉：在 cross-attn 里 text 是"second-class citizen"（只作为 K, V，不作为 Q）。MMDiT 让 text 也能 query image。

实验：SD 3 论文在同等规模下比较了 DiT（拼接）、CrossDiT（cross-attn）、UViT 和 MMDiT，MMDiT 在验证 loss、CLIP score 和 FID 上都最好。

> 📐 **D4 MMDiT 联合注意力分解**（derive_09 §8）

设图像 token 的 query 为 $`q`$，图像 keys/values 为 $`K_x, V_x`$，文本 keys/values 为 $`K_c, V_c`$。对拼接序列做 softmax：
```math
\text{Attn}(q, [K_x; K_c], [V_x; V_c]) = \lambda \cdot \underbrace{\text{Attn}(q, K_x, V_x)}_{\text{self-attn}} + (1 - \lambda) \cdot \underbrace{\text{Attn}(q, K_c, V_c)}_{\text{cross-attn}}, \qquad \lambda = \frac{Z_x}{Z_x + Z_c}
```
其中 $`Z_x = \sum_j e^{q^\top k_{x,j}/\sqrt{d}}`$，$`Z_c`$ 同理。

- 对图像 token：联合注意力**恰好**是 self-attn 和 cross-attn 的凸组合，混合比例 $`\lambda`$ 由每个 token、每个 head 自己决定，不需要单独的 cross-attn 层
- 对文本 token：它们也作为 query 去看图像，表示随图像更新。这是 cross-attn 做不到的
- 代价：注意力项从 $`N^2 + NM`$ 变为 $`(N + M)^2`$，文本流还要有自己的一套 QKV 和 MLP 权重

---

## §6 DiT 训练细节

### 6.1 训练目标

DiT **没有改训练目标**，完全沿用 ADM（Dhariwal & Nichol 2021，即 Improved DDPM 那套设置）：
- 线性 $`\beta`$ schedule，$`T = 1000`$（从 $`10^{-4}`$ 到 $`2 \times 10^{-2}`$）
- 网络同时输出 **$`\epsilon`$ 预测**和**对角协方差 $`\Sigma`$**（输出通道数 = 2 × latent 通道）
- $`\epsilon`$ 用 $`L_{\text{simple}}`$ 训练，$`\Sigma`$ 用完整 $`L_{\text{vlb}}`$ 训练

这正是 L05 讲过的 learned variance。论文的意图很明确：**只换架构，其他不动**，这样性能提升才能归因到 Transformer。

（反过来，SD 3 才同时换了架构和训练目标：MMDiT + Rectified Flow，见 L12。）

---

### 6.2 类别 dropout

DiT 用 class-conditional CFG，所以训练时 **10% 类别替换为 NULL**（与 CFG 一致）。

---

### 6.3 数据流水线

ImageNet 256 训练：
- 数据：1.3M images
- Patch size 2，所以每图 256 tokens
- Batch size：所有模型统一 256
- 优化器：AdamW，恒定学习率 $`10^{-4}`$，无 weight decay、无 warmup；EMA decay 0.9999
- 训练步数：消融与 scaling 实验统一 400K 步；最终 DiT-XL/2 训练 7M 步

---

## §7 工程对比：UNet vs DiT

| 维度 | UNet (SD 1.5) | DiT |
|------|---------------|-----|
| 参数 | 860M | 33M-675M（更灵活） |
| Inductive bias | 强（卷积、多尺度） | 弱（attention）|
| 高分辨率 | encoder/decoder 设计依赖 | 直接加 token 数（不变架构） |
| 视频 | 难（时序依赖、多帧） | 简单（时间维度变成 token 维度） |
| 训练成本 | 标准 | 大 model 下 attention $`O(N^2)`$ 贵 |
| 推理 | 标准 | 同上 |
| LoRA 兼容 | 成熟 | 较新但可行 |
| 社区生态 | 海量 | 正在追赶（SD 3 后） |

---

## §8 DiT 的"显然"扩展

### 8.1 Video DiT（Sora 思路）

时间是另一个 token 维度：

```
Frames × H × W patches → (T * H * W / p²) tokens
3D attention: spatial + temporal
```

详见 L14, L15。

---

### 8.2 多模态 DiT（生图 + 生视频 + 生 3D）

把不同模态都 tokenize 成统一序列：
- 图像：spatial patches
- 视频：spatio-temporal patches
- 3D：voxel patches or NeRF features
- Action：trajectory tokens

DiT 框架原生支持——只需调整 patchify 与 unpatchify。

---

### 8.3 DiT for VLA / Embodied

未来方向：
- Vision (image tokens) + Language (text tokens) + Proprioception (state tokens) + Action (diffusion target tokens)
- 全部进 DiT，统一架构
- $`\pi_0`$（Physical Intelligence）部分采用此思路

详见 L17。

---

## §9 课后任务

### 必做
1. 跑通 nb08（DiT block 实现 + AdaLN-Zero 验证）
2. 比较 UNet 和 DiT 在同参数下的 FID（用预训练 model 测）
3. 读 DiT paper §3.2 + §5（最重要部分）

### 进阶
4. 实现 video DiT 雏形：2D patchify + 3D attention
5. 读 MMDiT 论文 §3，理解 dual stream attention 的设计

---

## §10 FAQ

**Q1：DiT 比 UNet 一定好吗？**

A：**不绝对**。
- 数据少时（10K- 量级）：UNet 因 inductive bias 更高效
- 数据多时（>10M）：DiT 因架构容量天花板高更优
- 工程上：UNet 生态成熟，DiT 是未来但 SD 1.5 仍有海量场景

---

**Q2：AdaLN 比 cross-attn 真的更好？**

A：**对 class-conditional 是的**，对 text-conditional **不一定**。
- DiT 用 class condition (1000 类) → 信息量小 → AdaLN 足够
- SD 用 text (77 tokens) → 信息量大 → 需要 cross-attn 才能精细控制
- MMDiT 是折中：用 self-attn 替代 cross-attn，每个 text token 都能"看" image

---

**Q3：DiT 的 patch size 越小越好吗？**

A：在论文测试的 8/4/2 范围内，patch 越小 FID 越好（因为 Gflops 越大）。但 $`p = 1`$ 让序列长度从 256 → 1024，attention $`O(N^2)`$ 变 16 倍，论文没有测试。计算量限制下 $`p = 2`$ 是常用选择。

---

## §11 参考资源

- Peebles & Xie, *Scalable Diffusion Models with Transformers*, ICCV 2023（**DiT 原论文**）
- Esser et al., *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*, 2024（SD 3 / MMDiT）
- OpenAI, *Video generation models as world simulators* (Sora technical report, 2024)
- HuggingFace `diffusers` 库的 `DiTPipeline` 与 `StableDiffusion3Pipeline`

---

> 下一讲（L12）我们将看到一个**更激进的颠覆**：抛弃 SDE，直接用 ODE 学一个"向量场"——Flow Matching。
