# Derivation 10: 视频扩散的 token 数、Attention 算力与 Noise Shift

> 对应 L14–L15。本手稿推导：
> - **D1** 视频 latent 的 token 数（§1）
> - **D2** 全 attention 与各种分解/稀疏 attention 的算力（§2–§6）
> - 视频 VAE 压缩对 token 数的影响（§7）
> - **D3** 为什么 token 越多噪声要越大：noise shift 公式（§8）
> - 长视频的自回归生成与 KV cache（§9）

---

## §1 设置〔L14 D1〕

原始视频 $`T \times H \times W \times 3`$，经 VAE 压缩率 $`(f_t, f_s, f_s)`$ 得到 latent $`T' \times H' \times W' \times C`$。因果 3D VAE 第一帧单独编码：

```math
T' = 1 + \frac{T-1}{f_t},\qquad H' = \frac{H}{f_s},\qquad W' = \frac{W}{f_s}
```

再按 $`(p_t, p_h, p_w)`$ 切 patch，每个 patch 线性投影成 $`d`$ 维 token：

```math
N = \frac{T'}{p_t}\cdot\frac{H'}{p_h}\cdot\frac{W'}{p_w}
```

**例**：81 帧 480×832，$`f_t=4, f_s=8`$，patch $`1\times2\times2`$ ⇒ $`T'=21, H'=60, W'=104`$，$`N = 21\cdot30\cdot52 = 32{,}760`$。

我们关心两件事：
1. 计算量：attention 的 $`O(N^2)`$ 项什么时候成为主项，怎么省
2. 表达能力：省了算力之后，还能不能建模长程时空依赖

---

## §2 全 attention 的算力〔L14 D2 上半〕

### 2.1 每个 block 的乘加数

沿用 derive_09 §6 的记号（乘加数 MACs，忽略 LayerNorm、softmax 等低阶项）：

| 部件 | MACs |
|------|------|
| QKV 投影 | $`3Nd^2`$ |
| $`QK^\top`$ | $`N^2 d`$ |
| $`\text{softmax}(\cdot)V`$ | $`N^2 d`$ |
| 输出投影 | $`Nd^2`$ |
| MLP（4 倍扩展） | $`8Nd^2`$ |
| **合计** | $`12Nd^2 + 2N^2 d`$ |

因此

```math
\frac{\text{attention}}{\text{linear}} = \frac{2N^2 d}{12 N d^2} = \frac{N}{6d}
```

### 2.2 数值

| 设置 | $`N`$ | $`d`$ | $`N/(6d)`$ |
|------|------|------|----|
| DiT-XL/2，256² 图像 | 256 | 1152 | 0.04 |
| Wan 14B，480p 81 帧 | 32,760 | 5120 | 1.07 |
| Wan 14B，720p 81 帧 | 75,600 | 5120 | 2.46 |
| HunyuanVideo，720p 129 帧 | 118,800 | 3072 | 6.45 |

- 图像 DiT：attention 可以忽略，算力几乎全在线性层（所以 L11 用 Gflops 衡量模型大小）
- 视频 DiT：attention 是**主项**，而且随时长、分辨率**平方增长**；时长翻倍，总算力接近翻四倍

### 2.3 "贵"不等于"不可行"

朴素实现要存 $`N\times N`$ 的 attention 矩阵：$`N = 75{,}600`$ 时每个 head 约 $`5.7\times10^9`$ 个数，确实存不下。但 FlashAttention 分块计算 softmax，**显存只随 $`N`$ 线性增长**，计算量不变。所以：

- 显存不是瓶颈，算力才是
- $`N \sim 10^5`$ 的全 3D attention 在今天的集群上可以训练，CogVideoX、HunyuanVideo、Movie Gen、Wan 都是全 attention
- "必须用稀疏/窗口 attention 才能训"的说法已经过时；稀疏化现在主要用于**推理加速**（§5）

---

## §3 分解 1：Spatial + Temporal〔L14 D2 下半〕

### 3.1 算法

```
z (T', H'W', d)
  ↓ spatial attention：每帧内部，T' 组，每组 H'W' 个 token
  ↓ temporal attention：每个空间位置，H'W' 组，每组 T' 个 token
```

### 3.2 复杂度

记 $`S = H'W'`$，$`N = T'S`$：

```math
\text{spatial: } T' \cdot 2S^2 d = \frac{2N^2 d}{T'},\qquad \text{temporal: } S \cdot 2T'^2 d = \frac{2N^2 d}{S}
```

总 attention 算力约为全 attention 的 $`\frac{1}{T'} + \frac{1}{S}`$。例：$`T'=21, S=3600`$ ⇒ 约 $`1/20`$。

### 3.3 表达能力损失

"第 5 帧位置 (3,7)"与"第 8 帧位置 (12,4)"不能在同一层直接交互，必须先空间、再时间两跳。交替多层后信息可以传遍，但：
- 大幅运动（同一物体在不同帧位置差很远）需要多跳才能对齐
- CogVideoX 的消融：同等算力下，全 3D attention 的生成质量和训练收敛都明显好于 2D+1D 分解

这也是 2024 年后主流从"分解"转向"全 attention"的原因。分解式仍常见于：给预训练图像模型插时间层（SVD），以及算力很紧的小模型。

---

## §4 分解 2：时空窗口

### 4.1 算法

把 token 划成时空窗口（如 $`4\times8\times8 = 256`$ 个 token），窗口内做全 attention；相邻层把窗口错开半个窗口（Swin 的 shifted window），让信息跨窗口流动。

### 4.2 复杂度

窗口大小 $`w`$，共 $`N/w`$ 个窗口：

```math
\frac{N}{w}\cdot 2w^2 d = 2Nwd \quad\Rightarrow\quad \frac{2Nwd}{2N^2d} = \frac{w}{N}
```

即相对全 attention 只剩 $`w/N`$。

### 4.3 代价

感受野每层只扩大一个窗口；要覆盖整段视频需要很多层。适合局部细节，不适合长程一致性。

---

## §5 稀疏 attention

### 5.1 通用思路（BigBird / Longformer）

每个 token 只 attend：局部窗口 + 少量全局 token + 少量随机 token。复杂度从 $`O(N^2)`$ 降到 $`O(N\sqrt N)`$ 或 $`O(N\log N)`$ 量级。

### 5.2 视频上的用法（2025 年的主流方向）

对训练好的全 attention 视频 DiT 做分析会发现：很多 head 的 attention 高度集中在**同一帧附近**（空间型 head）或**同一位置附近的帧**（时间型 head），并且随时空距离衰减。于是：
- **推理时**按 head 选择稀疏模式（只算局部块），在几乎不掉质量的情况下加速数倍
- 再配合少量微调，让模型适应稀疏模式

注意区分：这些方法是在"全 attention 训好的模型"上做加速，而不是"因为全 attention 不可行才用稀疏"。

### 5.3 设计空间小结（含推测）

| 方案 | attention 算力（相对全 attention） | 长程依赖 | 典型用途 |
|------|------------------|---------|---------|
| 全 3D | 1 | 直接 | 现代视频 DiT 的训练 |
| 空间 + 时间 | $`1/T' + 1/S`$ | 两跳 | 插时间层的 UNet |
| 窗口 | $`w/N`$ | 多跳 | 局部 refine |
| 稀疏（推理） | 视稀疏度而定 | 近似 | 推理加速 |

Sora 用了哪种 attention **没有公开**。早期"Sora 一定用了窗口/稀疏 attention"之类的说法都是推测。

---

## §6 线性 attention

### 6.1 思路

用核函数近似 softmax，利用结合律先算 $`\phi(K)^\top V`$：

```math
\text{softmax}(QK^\top)V \approx \phi(Q)\left(\phi(K)^\top V\right),\qquad O(N^2 d) \to O(N d^2)
```

### 6.2 在视频上

线性 attention 的注意力分布很"软"，难以做精确的位置匹配（例如"这个像素下一帧移到哪里"）。目前大规模视频模型很少采用；有一些高效模型把它与少量 softmax attention 层混合使用。

---

## §7 降低 $`N`$：视频 VAE 压缩

### 7.1 思路

不在 attention 上省，而是直接减少 token。$`N \propto \frac{1}{f_t f_s^2}`$，attention 算力 $`\propto N^2 \propto \frac{1}{f_t^2 f_s^4}`$。

| 压缩 $`(f_t, f_s, f_s)`$ | 通道 | 代表 | 相对逐帧 $`1\times8\times8`$ 的 $`N`$ |
|------|----|------|----|
| $`1\times8\times8`$ | 4 | SD VAE 逐帧（SVD） | 1 |
| $`4\times8\times8`$ | 16 | CogVideoX、HunyuanVideo、Wan | 1/4 |
| $`8\times8\times8`$ | 16 | Movie Gen | 1/8 |
| $`8\times32\times32`$ | 128 | LTX-Video（配合 patch 1） | 1/128（未计 patch） |

时间压缩 4 倍 ⇒ $`N`$ 变为 1/4，attention 算力变为 1/16。

### 7.2 因果卷积

时间方向只在过去一侧 padding，第一帧单独成为一个 latent 帧。好处：
- 单张图像 = 1 帧视频，图像和视频共享 latent 空间 → 可以直接联合训练
- 长视频可以分块编码/解码，只需缓存前一块末尾的特征

### 7.3 代价

- 压缩越狠，重建越难（快速运动、细纹理最先丢）
- 通道数要随压缩率增加，否则信息不够；但通道多了扩散模型更难学 —— 这是 VAE 设计的核心权衡
- LTX-Video 的做法：极高压缩 + 让 VAE 解码器自己负责最后一步去噪，补回细节

---

## §8 Noise shift〔L14 D3〕

### 8.1 现象

- SD3：分辨率从 256² 升到 1024²，必须把 $`t`$ 分布往高噪声移（shift = 3）
- SVD：高分辨率视频微调时"显著地把噪声分布往高噪声方向移，这对高分辨率微调至关重要"
- 开源视频模型推理时都有 `shift` 参数，且普遍大于图像模型

### 8.2 推导

**模型**：把"低频内容"抽象为一个常数 $`c`$，被复制到 $`n`$ 个 token 上（高度相关的相邻 token）。加噪：

```math
z_i = \alpha\, c + \sigma\, \epsilon_i,\qquad \epsilon_i \overset{iid}{\sim} \mathcal{N}(0,1),\quad i=1,\dots,n
```

**最优估计**：$`\hat c = \frac{1}{\alpha n}\sum_i z_i`$，误差标准差为

```math
\text{std}(\hat c - c) = \frac{\sigma}{\alpha\sqrt{n}}
```

即：同样的 $`(\alpha,\sigma)`$，token 越多，低频内容被"破坏"得越少。高分辨率/长视频在"中等噪声"下其实已经能看出全局构图，模型学不到如何从真正的混沌中定构图。

**匹配条件**：要让 $`m`$ 个 token 在 $`\sigma_m`$ 下与 $`n`$ 个 token 在 $`\sigma_n`$ 下"一样难"：

```math
\frac{\sigma_m}{\alpha_m\sqrt{m}} = \frac{\sigma_n}{\alpha_n\sqrt{n}} \quad\Longleftrightarrow\quad r_m = k\, r_n,\qquad r := \frac{\sigma}{\alpha},\quad k := \sqrt{m/n}
```

**线性路径**（Rectified Flow，$`\alpha = 1-\sigma`$；在 L12 的记号里 $`\sigma = 1-t`$）：$`r = \frac{\sigma}{1-\sigma}`$，于是

```math
\frac{\sigma_m}{1-\sigma_m} = k\,\frac{\sigma_n}{1-\sigma_n}
\quad\Longrightarrow\quad
\boxed{\ \sigma_m = \frac{k\,\sigma_n}{1+(k-1)\,\sigma_n}\ }
```

验证：$`\sigma_n = 0 \mapsto 0`$，$`\sigma_n = 1 \mapsto 1`$，端点不变；$`k\gt1`$ 时中间所有点都往 1 推。这就是 SD3 的 resolution-dependent shift，也是各视频模型推理时 `shift` 参数的含义（训练时对抽到的 $`t`$、推理时对时间网格做同样的变换）。

### 8.3 数值

$`n = 256`$（256² 图像），$`m = 32{,}760`$（480p 81 帧）⇒ $`k = \sqrt{128} \approx 11.3`$：

| $`\sigma_n`$ | 0.2 | 0.5 | 0.8 |
|---|---|---|---|
| $`\sigma_m`$ | 0.74 | 0.92 | 0.98 |

验证匹配条件：$`\frac{r_m}{\sqrt m}`$ 与 $`\frac{r_n}{\sqrt n}`$ 在三个点上分别都等于 0.0156、0.0625、0.25。

**注意**：这只是"所有 token 完全相关"的极端模型，给出的是 shift 的**上界量级**。真实 token 只是部分相关，所以实际使用的 shift 比 $`k`$ 小（SD3 在 $`k=4`$ 时用了 3），最终靠实验调。

---

## §9 长视频：自回归扩散与 KV cache

### 9.1 双向模型没有 KV cache

标准视频 DiT 是**双向** attention：每个去噪步里所有帧互相看，前面的帧的表示依赖后面的帧，而且每一步都要重算。所以"生成前 16 帧后缓存 KV，再生成后 16 帧"对双向模型**不成立**。

双向模型做长视频的朴素办法：以上一段的最后几帧为条件（类似 I2V）生成下一段。代价是每段都要重新编码条件帧，且段间容易跳变。

### 9.2 自回归视频扩散

把模型改成**帧间因果**（块因果 attention mask：每块只看过去的块），每一块内部仍用扩散去噪：
- **Diffusion Forcing**（2024）：训练时每帧独立采样噪声水平，模型学会"过去帧干净、当前帧带噪"等各种组合
- **CausVid**（2024）、**Self Forcing**（2025）：把双向教师蒸馏成因果、少步的学生；Self Forcing 训练时就用模型自己生成的历史（而不是真实历史）做条件，缓解训练-推理不一致

这时过去帧已经"定稿"，它们的 K、V 可以缓存，新块只算自己的 query。

### 9.3 KV cache 显存

每层要存 K 和 V 两份：

```math
\text{Mem} = 2 \times N_{\text{cache}} \times d \times L \times \text{bytes}
```

例：16 个 latent 帧 × 32×32 token，$`d = 1152`$，$`L = 28`$，fp16：

```math
2 \times 16384 \times 1152 \times 28 \times 2 \approx 2.1\ \text{GB}
```

100 个 latent 帧约 13 GB。所以实际做法是**滑动窗口**只缓存最近若干帧，外加少量"锚点"帧保持长期一致。

### 9.4 漂移（drift）

自回归生成的根本问题：训练时条件是真实历史，推理时条件是**模型自己生成的、带误差的**历史，误差逐段累积，画面越来越糊或越来越偏。常见对策：
- 给条件帧**加噪声增强**（GameNGen、Diffusion Forcing），让模型不过度相信历史
- 训练时用自己生成的历史（Self Forcing）

这正是 L16 世界模型的核心技术问题。

---

## §10 位置编码

### 10.1 加法式 3D sinusoidal

```math
\text{PE}(t, h, w) = \text{concat}\left[\text{PE}_t(t),\ \text{PE}_h(h),\ \text{PE}_w(w)\right]
```

把 $`d`$ 维分成三段分别编码，加到 token 上。缺点：训练时没见过的长度/分辨率外推差。

### 10.2 3D RoPE

把每个 head 的维度分成三组，分别按 $`t, h, w`$ 旋转 Q、K。attention 分数只依赖**相对**位移 $`(\Delta t, \Delta h, \Delta w)`$，对变长、变分辨率更友好。现代视频 DiT（CogVideoX、HunyuanVideo、Wan）都用 3D RoPE。

---

## §11 自查题

1. 用 §2.1 的表，推导 attention 与线性层算力之比 $`N/(6d)`$；在什么 $`N`$ 时两者相等？
2. 计算 HunyuanVideo 720p 129 帧的 $`N`$（VAE $`4\times8\times8`$，patch $`1\times2\times2`$），并说明时长翻倍时总算力大约变成几倍
3. 推导空间+时间分解的 attention 算力，并解释为什么它对"大幅运动"不友好
4. 从"$`n`$ 个相关 token 平均"出发，推导 noise shift 公式 $`\sigma_m = \frac{k\sigma_n}{1+(k-1)\sigma_n}`$；为什么实际 shift 比 $`k`$ 小？
5. 为什么双向视频 DiT 不能直接用 KV cache？自回归视频扩散怎么解决？
6. 计算 KV cache 显存时，为什么有一个因子 2？

---

## §12 参考

- Ho et al., *Video Diffusion Models*, 2022
- Bertasius et al., *TimeSformer*, ICML 2021（分解式时空 attention）
- Liu et al., *Swin Transformer*, ICCV 2021
- Dao et al., *FlashAttention*, NeurIPS 2022
- Yang et al., *CogVideoX*, 2024（3D 因果 VAE，全 3D attention 的消融）
- Esser et al., *Scaling Rectified Flow Transformers (SD3)*, ICML 2024（resolution-dependent shift）
- Blattmann et al., *Stable Video Diffusion*, 2023
- Chen et al., *Diffusion Forcing*, NeurIPS 2024
- Huang et al., *Self Forcing*, 2025
