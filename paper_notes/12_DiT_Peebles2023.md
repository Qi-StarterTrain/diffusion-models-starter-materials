# 论文导读 12: DiT (Peebles & Xie, ICCV 2023)

**标题**：Scalable Diffusion Models with Transformers
**作者**：William Peebles, Saining Xie (NYU / Berkeley)
**核心地位**：⭐⭐⭐⭐⭐ Sora / SD 3 / Flux 的架构原型

---

## 一、为什么必读

- 颠覆 UNet 在扩散模型中的统治地位
- 给出清晰的 scaling 规律：**前向计算量（Gflops）↑ → FID ↓**，比参数量更能预测质量
- 直接影响 Sora、SD 3 等下一代模型设计
- ImageNet 256 SOTA：FID 2.27

---

## 二、阅读路线图

| 章节 | 优先级 |
|------|--------|
| §1 Intro | ✅ |
| §3.1 Preliminaries（沿用 ADM 的扩散设置） | ✅ |
| §3.2 DiT Design Space（patchify、block 设计、模型尺寸） | 🔴 核心 |
| §4 Experimental Setup（训练超参） | ✅ |
| §5 Experiments（scaling、Gflops vs FID、SOTA 对比） | 🔴 核心 |

---

## 三、核心架构

**Patchify** → **N × DiT blocks** → **Linear + Unpatchify**

![DiT 架构图](../slides/figures/L11_dit_architecture.png)

*论文 Figure 3：左为整体架构，中为 adaLN-Zero block，右为对比的 Cross-Attention 与 In-Context 两种条件注入方式。*

1. Latent $`z \in \mathbb{R}^{4 \times 32 \times 32}`$ patchify 成 256 tokens
2. 加 2D sinusoidal positional embedding
3. 通过 N 层 Transformer blocks（每层用 AdaLN-Zero）
4. Linear projection 输出**噪声预测 $`\epsilon`$** 和**对角协方差 $`\Sigma`$**（输出通道数 = 2 × 4）
5. Unpatchify 回 latent space

**训练目标没有改**：完全沿用 ADM（Dhariwal & Nichol 2021）——线性 $`\beta`$ schedule、$`T=1000`$、$`\epsilon`$ 用 $`L_{\text{simple}}`$、$`\Sigma`$ 用 $`L_{\text{vlb}}`$。**不是** EDM。论文刻意只换架构，这样性能提升才能归因到 Transformer。

训练超参：所有模型 batch 256、AdamW、恒定 lr $`10^{-4}`$、无 weight decay、EMA 0.9999。

---

## 四、AdaLN-Zero（论文最重要的贡献）

```python
gamma1, beta1, alpha1, gamma2, beta2, alpha2 = adaLN(c).chunk(6, dim=-1)
x = x + alpha1 * Attn(modulate(LN(x), gamma1, beta1))
x = x + alpha2 * MLP(modulate(LN(x), gamma2, beta2))
```

- 6 个调制函数（each layer）
- adaLN 权重 zero-initialized → init 时 block 是 identity

---

## 五、条件注入 4 种方式 ablation

设置：DiT-XL/2，400K 步，不加 CFG（论文 Fig. 5 给出 FID 随训练步数的曲线）。

| 方式 | 额外计算 | 排名 |
|------|----------|------|
| In-context | 可忽略 | 4（最差） |
| Cross-attention | 约 +15% Gflops | 3 |
| AdaLN | 最少 | 2 |
| **AdaLN-Zero** | 最少 | **1（最好）** |

AdaLN-Zero 比 AdaLN 好，说明**零初始化（block 初始为恒等映射）本身就带来明显收益**。注意这里的条件只有 t + class，信息量很小。

---

## 六、Scaling Law

4 种尺寸 × 3 种 patch size = 12 个模型，统一 400K 步、**不加 CFG**。patch size = 2 的一组：

| 名字 | Params | Gflops | FID-50K（400K 步，无 CFG） |
|------|--------|--------|----------------------------|
| DiT-S/2 | 33M | 6.06 | 68.4 |
| DiT-B/2 | 130M | 23.01 | 43.5 |
| DiT-L/2 | 458M | 80.71 | 23.3 |
| DiT-XL/2 | 675M | 118.64 | 19.5 |

最终 **DiT-XL/2 训练 7M 步 + CFG（scale 1.5）→ FID 2.27**（当时 ImageNet 256 SOTA）。这个数字与上表不是同一设置。

**核心结论**：
- **Gflops 比参数量更能预测 FID**：12 个模型的 Gflops 与 FID 强相关
- 在测试范围内**没有看到饱和**——这是 SD 3 (8B)、Sora 继续往大做的经验依据

---

## 七、Patch Size Trade-off

latent 为 32×32 时，token 数 $`N = (32/p)^2`$：

| Patch | Tokens | 参数量 | Gflops |
|-------|--------|--------|--------|
| 8 | 16 | 几乎不变 | 最少 |
| 4 | 64 | 几乎不变 | ≈ 4× |
| **2** | **256** | 几乎不变 | ≈ 16× |
| 1 | 1024 | — | 论文未测试 |

结论：**同一模型尺寸下，patch 越小 FID 越好**（因为 Gflops 增加），而参数量几乎不变。论文只测了 8/4/2；$`p=1`$ 时序列长 4 倍、attention 计算约 16 倍，代价过高。

---

## 八、常被误读

### 1. "DiT 取代了 SD？"
**还没完全**。SD 1.5/SDXL 仍是 UNet；**SD 3** 是 SD 系列中第一个基于 DiT（MMDiT）的版本。更早的 PixArt-α（2023）已经把 DiT 用于文生图。DiT 的胜利是渐进的。

### 2. "DiT 必须用 AdaLN-Zero？"
**不必须**，但实证最好。SD 3 用 MMDiT（dual-stream self-attn）取代纯 AdaLN-Zero。

### 3. "DiT 比 UNet 一定快？"
**否**。同等 FID 下，DiT 在大模型规模占优；UNet 在小模型规模仍可比。计算上 attention $`O(N^2)`$ 在长序列贵。

---

## 九、与 ViT 的差别

DiT 不是简单照搬 ViT：
- ViT：分类，没有条件注入
- DiT：扩散，需要 t + class 条件
- DiT 的 AdaLN-Zero 是关键创新（ViT 没有）

---

## 十、思考题

1. 为什么 patch size = 2，不是 1？计算量与质量权衡
2. AdaLN-Zero 的 6 个调制函数缺一个会怎样？做 ablation
3. 把 DiT 扩展到 video：patchify 改 3D，attention 该用 spatial+temporal factorized 还是 full？
4. 估算 DiT-XL/2 训练 7M 步（batch 256）的总训练 FLOPs（提示：一次训练迭代 ≈ 3 × 前向 Gflops）

---

## 十一、引用

```
@inproceedings{peebles2023scalable,
  title={Scalable Diffusion Models with Transformers},
  author={Peebles, William and Xie, Saining},
  booktitle={ICCV},
  year={2023}
}
```
