# 论文导读 16: Stable Video Diffusion (Blattmann et al., 2023)

**标题**：Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets
**作者**：Andreas Blattmann et al. (Stability AI)
**核心地位**：⭐⭐⭐⭐ 最重要的开源 video diffusion 模型

---

## 一、为什么必读

- 2023–2024 年最有影响力的开源 video diffusion 模型（之后被 CogVideoX、HunyuanVideo、Wan 等 DiT 模型超越）
- 详细公开了**视频数据筛选 pipeline** 与**三阶段训练**的系统消融——这是它至今仍值得读的原因
- 14 帧（SVD）/ 25 帧（SVD-XT）两个 image-to-video checkpoint，基于 SD 2.1

---

## 二、阅读路线图

| 章节 | 优先级 |
|------|--------|
| §1 Intro | ✅ |
| §2 Background | 跳过 |
| **§3 Method** | 🔴 核心 |
| **§3 Curating data** | 🔴 核心（筛选流水线 + 各阶段消融，独特贡献） |
| **§4 Training video models at scale** | 🔴 核心（三阶段训练、高分辨率微调、I2V/多视角应用） |
| Appendix（架构与超参） | ✅ |

---

## 三、架构

基于 SD 2.1 UNet，沿用 Video LDM 的做法加入时间维：
- 每个空间 ResBlock 后插入 **temporal ResBlock**（时间方向 3D 卷积）
- 每个空间 attention block 后插入 **temporal attention**
- 与 Video LDM 不同，SVD **训练全部参数**（不冻结空间层）
- VAE 编码器仍是 SD 的逐帧 2D VAE（不是 3D VAE）；解码器加了时间层，减少帧间闪烁
- 训练框架：EDM（σ 参数化、preconditioning，见 paper note 09）

参数量：视频 UNet 约 1.5B（SD 2.1 UNet 约 0.87B，多出来的主要是时间层）。

---

## 四、训练 Curriculum（独特）

**Stage I: Image pretrain**
- 直接用 SD 2.1 作为图像模型（不重新训练）
- 消融：从图像预训练权重出发的视频模型，质量和 prompt 对齐都明显好于从零训

**Stage II: Video pretrain（低分辨率）**
- 数据：LVD-F，约 1.52 亿个筛选后的 clip
- 低分辨率（256×384）、14 帧
- 消融：在相同数据量下，筛选过的数据训出的模型更好

**Stage III: High-quality finetune（高分辨率）**
- 小规模、高画质的数据（论文中给出约 25 万个 clip 和约 100 万样本两种说法，以原文对应章节为准）
- 576×1024，14 / 25 帧
- **噪声分布显著往高噪声方向移**：论文认为这对高分辨率微调至关重要（原理见 derive_10 §8）
- 消融：Stage II 用筛选数据带来的优势，在 Stage III 之后仍然保留

→ 三阶段的逻辑是"先学会画单帧 → 再在大量低分辨率视频上学运动 → 最后在少量精选数据上提画质"，而不是为了省显存。

---

## 五、数据筛选 Pipeline（论文最有价值的部分）

§3 详述：原始 LVD 约 5.8 亿个 clip，筛到约 1.52 亿个（LVD-F）。

筛选流程：
1. **Cut detection**：删掉 scene change（不能跨多个 scene 的 video）
2. **Optical flow filtering**：删掉过静态或过抖动的
3. **Text presence detection**：删掉有大量文字 overlay 的
4. **CLIP similarity to caption**：删掉文本不匹配的
5. **Aesthetics score**：删掉低美学的
6. **合成 caption**：关键帧图像 caption（CoCa）+ 视频 caption（V-BLIP）+ LLM 汇总

每个过滤器的阈值都是先在小规模上训模型、用人评比较选出来的——这种"用训练结果反推数据筛选"的方法论比具体阈值更值得学。

---

## 六、推理时长 & I2V 模式

SVD 默认是 **image-to-video** (I2V)：
- 输入：1 张 image；输出：14 帧（XT：25 帧）
- 条件图的 **CLIP image embedding** 代替文本，走 cross-attention
- 条件图的 **VAE latent（加噪声增强）** 复制到每一帧，与带噪 latent 按通道拼接
- CFG scale 随帧号线性增大（第一帧小、最后一帧大）

可控参数：
- `motion_bucket_id` (0-255): 控制运动强度
- `fps`: 帧率条件（与 `motion_bucket_id` 一样作为 micro-conditioning 加到时间 embedding）
- `noise_aug_strength`（`cond_aug`）: 给条件图 latent 加的噪声强度，越大越偏离输入图、运动越大

---

## 七、实验

零样本 text-to-video，UCF-101 FVD（越低越好；这一行用的是 SVD 的**文本到视频 base 模型**，不是 SVD-XT）：

| Model | FVD |
|-------|-----|
| Video LDM | 550.6 |
| Make-A-Video | 367.2 |
| PYOCO | 355.2 |
| **SVD (T2V base)** | **242.0** |

论文的主要结论来自**人评**：I2V 上 SVD 被评为优于当时的闭源产品 GEN-2 和 PikaLabs。Sora 没有公布任何 FVD。

注意：FVD 偏重单帧内容、对时序不敏感，论文之间的数值也常因评测设置不同而不可比（见 L14 §7）。

---

## 八、常被误读

### 1. "SVD = SD with time?"
**部分是**。SVD 在 SD 2.1 UNet 上加了 temporal layers 并全参数训练，编码器复用 SD 的 VAE。真正的贡献在数据和训练阶段，而不是架构。

### 2. "SVD 支持 text-to-video?"
**官方主推 I2V**。Text 可以隐式通过 CLIP image embedding 实现，但效果不如直接的 T2V model。

### 3. "SVD 14 帧 = 1 秒视频？"
**取决于 fps_id**。14 帧 @ 24 fps ≈ 0.6 秒；14 帧 @ 7 fps ≈ 2 秒。

---

## 九、与其他 video model 对比

| Model | 开源 | 骨架 | VAE 压缩 | 默认输出 |
|-------|-----|------|---------|--------|
| **SVD / SVD-XT** (2023) | ✓ | UNet + 时间层 | $`1\times8\times8`$（逐帧） | 14 / 25 帧，576×1024 |
| CogVideoX (2024) | ✓ | DiT，全 3D attention | $`4\times8\times8`$ | 49 帧，720×480 |
| HunyuanVideo (2024) | ✓ | DiT（双流→单流） | $`4\times8\times8`$ | 129 帧，720p |
| Wan 2.1 (2025) | ✓ | DiT + cross-attn | $`4\times8\times8`$ | 81 帧，480p / 720p |
| Sora (2024) | ✗ | DiT（官方仅说明这一点） | 未公开 | 最长约 1 分钟 |

---

## 十、思考题

1. SVD 用逐帧 2D VAE + temporal layers，后来的模型都换成了因果 3D VAE。两种方案的 trade-off？（提示：token 数、图像-视频联合训练、运动细节）
2. SVD 数据筛选 pipeline 中，哪一步收益最大？设计实验验证
3. 把 SVD 的 temporal attention 改成 RoPE 3D，可能的改进？
4. 实现"SVD + ControlNet"：用 depth video 控制生成

---

## 十一、引用

```
@article{blattmann2023stable,
  title={Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets},
  author={Blattmann, Andreas and Dockhorn, Tim and Kulal, Sumith and Mendelevitch, Daniel and Kilian, Maciej and Lorenz, Dominik and Levi, Yam and English, Zion and Voleti, Vikram and Letts, Adam and others},
  year={2023}
}
```
