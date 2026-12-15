# L14: Video Diffusion 基础（W13）

> **目标**：从图像扩展到视频，理解时序建模的核心挑战与现代视频扩散模型的标准配方
> **前置**：L09 (LDM)，L11 (DiT)，L12 (Flow Matching)
> **核心问题**：视频是"很多帧的图像"还是"另一种数据模态"？

---

## §1 课程定位

P0–P1：图像扩散基础。本讲：增加**时间维度**。

视频生成的代表作（按"骨架"演进排列）：

| 阶段 | 代表 | 骨架 | 压缩 |
|------|------|------|------|
| 像素空间 3D UNet | **Video Diffusion Models** (Ho et al., 2022)、Imagen Video (2022) | 分解式时空 UNet | 无（像素 + 级联超分） |
| 给图像 LDM 插时间层 | Video LDM (2023)、**Stable Video Diffusion** (2023) | 预训练图像 UNet + temporal layers | 逐帧 2D VAE |
| 视频 DiT + 3D VAE | Sora (2024)、CogVideoX、HunyuanVideo、Movie Gen、Wan (2024–2025) | 全 3D attention 的 DiT / MMDiT | 因果 3D VAE |

> 本讲讲**基础架构与训练配方**，L15 专门讲 Sora 和大模型的工程取舍。

### 本讲关键推导一览

正文中用 📐 **D1**–**D3** 标出对应位置。完整推导见 `derivations/derive_10_video_factorization.md`。

| # | 推导 | 结论 | 讲义位置 | derive_10 | 课上处理 |
|---|------|------|----------|-----------|----------|
| D1 | **token 数** | $`N = \frac{T'}{p_t}\cdot\frac{H'}{p_h}\cdot\frac{W'}{p_w}`$，其中 $`(T',H',W')`$ 是 VAE 压缩后的 latent 尺寸 | §3.3 | §1 | 现场算一个例子 |
| D2 | **全注意力 vs 分解注意力的算力** | 每个 block：线性层 $`12Nd^2`$，全注意力 $`2N^2d`$，比值 $`N/(6d)`$；分解后空间注意力降为 $`1/T`$ | §4.4 | §2–3 | **板书** |
| D3 | **token 越多，噪声要越大**（noise shift） | 噪声信号比 $`r=\sigma/\alpha`$ 需放大 $`\sqrt{m/n}`$ 倍：$`\sigma_m = \frac{k\sigma_n}{1+(k-1)\sigma_n},\ k=\sqrt{m/n}`$ | §5.3 | §8 | 讲直觉 + 公式 |

---

## §2 朴素方法与一致性问题

最简单做法：用 SD 对每帧独立生成。例：prompt "a cat running"
- 朴素：8 帧各自生成不同的猫，颜色、姿态都不同 → 闪烁、跳变
- 期望：8 帧呈现同一只猫在跑动

视频生成必须同时满足：

| 一致性维度 | 含义 | 例子 |
|----------|------|------|
| **Identity** | 主体跨帧一致 | 猫的颜色、纹理 |
| **Motion** | 运动平滑 | 不能瞬移 |
| **Lighting** | 光照一致 | 不能突然变天 |
| **Scene** | 场景延续 | 同一房间，不能切场 |
| **Physics / Causality** | 物理与因果合理 | 杯子掉下来应该碎 |

前四项靠"帧间信息交换"（temporal layers / 3D attention）基本能解决；最后一项靠规模也只能部分解决（§9）。

---

## §3 第一步：压缩 —— 视频 VAE

### 3.1 为什么压缩是第一位的

视频像素量巨大：5 秒 720p 24fps 视频 ≈ $`120 \times 720 \times 1280 \times 3 \approx 3.3\times 10^8`$ 个数。直接在像素上做 attention 完全不现实。L09 的思路（先压缩、再在 latent 上扩散）在视频上更重要。

### 3.2 2D VAE vs 因果 3D VAE

| 方案 | 做法 | 压缩率 $`(t, h, w)`$ | 代表 |
|------|------|--------------------|------|
| 逐帧 2D VAE | 直接复用 SD 的图像 VAE，每帧独立编码 | $`1\times 8\times 8`$ | Video LDM、SVD |
| 因果 3D VAE | 3D 卷积，时间方向因果填充；**第一帧单独编码**，之后每 4 帧压成 1 个 latent 帧 | $`4\times 8\times 8`$（16 通道） | CogVideoX、HunyuanVideo、Wan |
| 更激进压缩 | 时间 8 倍或空间 32 倍，换更多通道 | Movie Gen $`8\times8\times8`$；LTX-Video $`8\times32\times32`$（128 通道） | Movie Gen、LTX-Video |

**"因果"的两个好处**：
1. 帧数为 $`1 + 4k`$ 的视频编码成 $`1 + k`$ 个 latent 帧，**单张图像 = 1 帧视频**，图像和视频共用一个 latent 空间 → 天然支持图像-视频联合训练（§5.4）
2. 编码第 $`t`$ 帧不看未来帧，可以分块编码长视频

**代价**：逐帧 2D VAE 的 latent 在时间上没有压缩，相邻 latent 帧高度冗余；3D VAE 训练更难，时间压缩太狠会丢失快速运动细节。

### 3.3 📐 D1：token 数

$`T`$ 帧、$`H\times W`$ 视频 → VAE 得到 $`(T', H', W')`$ → 按 $`(p_t, p_h, p_w)`$ 切 patch：

```math
N = \frac{T'}{p_t}\cdot\frac{H'}{p_h}\cdot\frac{W'}{p_w}
```

**例（Wan 2.1 的设置）**：81 帧 480×832，VAE $`4\times8\times8`$，patch $`1\times2\times2`$：

```math
T' = 1 + 80/4 = 21,\quad H'=60,\ W'=104 \quad\Rightarrow\quad N = 21 \times 30 \times 52 = 32{,}760
```

同样 81 帧换成 720×1280：$`N = 21\times45\times80 = 75{,}600`$。对比 DiT-XL/2 在 256×256 图像上只有 256 个 token —— **视频的 token 数高两到三个数量级**，这是视频 DiT 的算力瓶颈。

![视频 → 因果 3D VAE latent → token 序列](figures/L14_video_latent_tokens.png)

读图：左边 81 帧原始视频，第 1 帧（橙色）单独编码，之后每 4 帧压成 1 个 latent 帧，得到 21 个 latent 帧；每个 latent 帧再按 $`2\times2`$ 切 patch，变成 $`30\times52`$ 个 token。第一帧对应的 token 和一张图像的 token 完全同构，这就是"图像 = 1 帧视频"。

---

## §4 骨架的演进

### 4.1 VDM（Ho et al., 2022）：分解式 3D UNet

把 2D UNet 扩展到 $`(B, C, T, H, W)`$：
- 卷积：空间 $`3\times3`$ 卷积不变，加时间维（"space-only 3D conv"）
- attention：**空间 attention**（每帧内部）+ **时间 attention**（每个空间位置沿时间）交替
- 时间位置：相对位置编码

```python
# Pseudo：分解式时空 attention
x = x + spatial_attn(x)   # 形状 (B*T, H*W, C)：每帧内部 attend
x = x + temporal_attn(x)  # 形状 (B*H*W, T, C)：每个位置沿时间 attend
```

VDM 还提出了**图像-视频联合训练**：把图像当成"去掉时间 attention 的单帧视频"混在 batch 里训（§5.4）。

### 4.2 Imagen Video：级联

Imagen Video 在像素空间做，用 7 个子模型级联：1 个 base 视频模型 + 3 个时间超分 + 3 个空间超分，最终输出 128 帧 1280×768（24fps，约 5.3 秒）。
- 单个 stage 只做一件事，好训练
- 但串行推理慢、误差会逐级传递 —— latent 方法出现后级联基本被放弃

### 4.3 Video LDM / SVD：给图像模型"插时间层"

思路：**图像模型已经很会画单帧了，只需要教它"帧间怎么动"。**

- 取预训练的图像 LDM（SVD 用 SD 2.1）
- 在每个空间 ResBlock 后插 **temporal ResBlock**（时间方向 3D 卷积），每个空间 attention 后插 **temporal attention**
- Video LDM 冻结空间层只训时间层；SVD 则全部参数一起训
- VAE 仍是逐帧 2D VAE（解码器额外加了时间层以减少闪烁）

优点：直接继承图像模型的画质和 text/image 条件；缺点：空间和时间分开建模，大幅运动、长程依赖弱。

### 4.4 视频 DiT：全 3D attention

2024 年后的主流（CogVideoX、HunyuanVideo、Movie Gen、Wan）：
- 3D VAE latent → 3D patchify → 一串 token
- **所有时空 token 一起做 self-attention**（不再分解）
- 文本：cross-attention（Wan）或 MMDiT 式 joint attention（CogVideoX、HunyuanVideo，见 L11）
- 位置编码：**3D RoPE**（时间、高、宽三组频率），天然支持变长、变分辨率

**📐 D2：全 attention 到底贵多少？** 用 L11 D1 的记号，每个 transformer block 的乘加数：

```math
\underbrace{12Nd^2}_{\text{QKV, proj, MLP}} + \underbrace{2N^2d}_{QK^\top,\ AV},\qquad \frac{\text{attention}}{\text{linear}} = \frac{N}{6d}
```

| 设置 | $`N`$ | $`d`$ | attention / linear |
|------|------|------|----|
| DiT-XL/2，256² 图像 | 256 | 1152 | 0.04 |
| Wan 14B，480p 81 帧 | 32,760 | 5120 | 1.07 |
| Wan 14B，720p 81 帧 | 75,600 | 5120 | 2.46 |

结论：
- 在图像 DiT 里 attention 几乎可以忽略；在视频 DiT 里它是**最大的算力项**，并且随时长、分辨率**平方增长**
- 但它是"贵"而不是"不可行"：FlashAttention 让显存只随 $`N`$ 线性增长，$`N\sim 10^5`$ 的全 attention 在今天的集群上能训
- 分解成"空间 + 时间"后，空间部分是 $`2N^2d/T'`$、时间部分是 $`2N^2d/(H'W')`$，便宜一个数量级，但任意两个"不同帧、不同位置"的 token 不能在同一层直接交互。CogVideoX 的消融显示全 3D attention 在同等算力下明显更好，于是**训练时用全 attention、推理时再做稀疏化加速**成了 2025 年的常见做法

![D2 算力比与 D3 noise shift](figures/L14_attention_cost_noise_shift.png)

读图：
- **(a)** 纵轴是每个 block 里 attention 与线性层的乘加数之比 $`N/(6d)`$（双对数坐标，所以是直线）。图像 DiT 在左下角（0.04），视频模型都在虚线（两者相等）附近或上方；HunyuanVideo 720p 129 帧时 attention 已是线性层的 6 倍多
- **(b)** 是 §5.3 的 noise shift 映射。$`k=1`$ 是对角线（不变）；token 数从 256 增加到 32,760 时 $`k\approx11.3`$，参考设置下 $`\sigma_n=0.2`$ 的"轻度加噪"要对应到 $`\sigma_m\approx0.74`$ 才算一样难

---

## §5 训练配方：以 SVD 为主线

SVD 论文的核心贡献不是架构，而是**系统研究了"数据和训练阶段怎么安排"**。

### 5.1 三个训练阶段

| 阶段 | 数据 | 分辨率 / 帧数 | 作用 |
|------|------|--------------|------|
| I. 图像预训练 | 图像数据（直接用 SD 2.1） | — | 空间先验：会画单帧 |
| II. 视频预训练 | LVD-F：约 1.5 亿 clip（筛选后） | 低分辨率（256×384），14 帧 | 学运动：大量、多样、低分辨率 |
| III. 高质量微调 | 小规模高画质 clip | 576×1024，14/25 帧 | 提画质：少量、精选、高分辨率 |

论文的消融结论：
- 有图像预训练的模型，视频阶段明显更好（阶段 I 不能省）
- 视频预训练阶段，**筛选过的数据**比同规模未筛选数据好；这个优势在阶段 III 微调后**仍然保留**
- 阶段 II "量大"、阶段 III "质高"：分开做比混在一起好

### 5.2 数据筛选（SVD §3 的重点）

原始 LVD：约 5.8 亿个 clip。筛选流水线：
1. **切镜检测**：把跨场景的视频切开，避免一个 clip 里突然换场
2. **光流打分**：去掉几乎静止（如幻灯片）或抖动剧烈的 clip
3. **OCR**：去掉大量文字叠加（字幕、片头）的 clip
4. **CLIP 打分**：美学分、文本-视频相似度
5. **合成 caption**：图像 captioner 描述关键帧 + 视频 captioner + LLM 汇总

保留约 1.52 亿（LVD-F）。**这套"大规模筛选 + 重新写 caption"是今天所有视频模型的标准流程。**

### 5.3 📐 D3：noise shift —— token 越多，噪声要越大

SVD 发现：高分辨率微调时必须**把噪声分布明显往高噪声方向移**，否则效果差。SD3 在高分辨率图像上、各家视频模型在推理时的 `shift` 参数都是同一件事。

**直觉**：相邻像素/token 高度相关。在同样的噪声水平下，token 越多，模型可以"把很多带噪 token 平均起来"去猜低频内容，于是低频结构几乎没被破坏，模型学不到如何从纯噪声里生成全局构图。

**推导**（SD3 的论证）：设一个常数信号 $`c`$ 被复制到 $`n`$ 个位置，$`z_i = \alpha c + \sigma \epsilon_i`$。用 $`n`$ 个观测估计 $`c`$，估计的标准差是 $`\frac{\sigma}{\alpha\sqrt{n}}`$。要让 $`m`$ 个 token 的"有效噪声"与 $`n`$ 个 token 一样：

```math
\frac{\sigma_m}{\alpha_m \sqrt{m}} = \frac{\sigma_n}{\alpha_n \sqrt{n}} \quad\Longrightarrow\quad r_m = k\, r_n,\qquad r = \frac{\sigma}{\alpha},\ k=\sqrt{m/n}
```

在线性路径 $`\alpha = 1-\sigma`$（$`\sigma`$ = 噪声比例，即 L12 记号里的 $`1-t`$）下，$`r = \sigma/(1-\sigma)`$，解出：

```math
\sigma_m = \frac{k\,\sigma_n}{1 + (k-1)\,\sigma_n}
```

$`k\gt 1`$ 时这个映射把所有 $`\sigma\in(0,1)`$ 往 1 推：训练时多抽高噪声，推理时多花步数在高噪声段。视频的 token 数是图像的上百倍，所以视频模型的 shift 普遍比图像大。映射曲线见 §4.4 的图 (b)。

### 5.4 图像-视频联合训练

- 图像数据远多于视频、caption 质量更高、风格更多样
- VDM / Imagen Video：图像当单帧视频，关掉时间 attention 混入 batch
- 因果 3D VAE + 全 attention DiT：图像本来就是"1 个 latent 帧"的视频，直接混训（Wan、HunyuanVideo 都这么做）
- SVD 则是**分阶段**（先图像后视频），不是混合 batch

### 5.5 Caption

互联网视频的原始文本（标题、alt）很差。视频模型普遍用 VLM 重新写详细 caption（DALL·E 3 的 recaption 思路，L15 详述），推理时再用 LLM 把用户的短 prompt 扩写成训练时那种长 caption。

---

## §6 条件与可控

### 6.1 Image-to-Video（SVD 的默认模式）

SVD-img2vid 的条件注入方式：
1. **CLIP 图像 embedding** 代替文本 embedding，走 cross-attention（提供语义）
2. 条件图像的 **VAE latent（加少量噪声）复制到每一帧，与带噪 latent 按通道拼接**（提供像素级外观）
3. **micro-conditioning**：`fps`、`motion_bucket_id`（运动强度）、`noise_aug_strength`，像时间步一样加到 embedding 里

### 6.2 Text-to-Video

- 文本编码器：T5（CogVideoX、Wan）或多模态 LLM（HunyuanVideo）
- I2V 常见做法：把第一帧 latent 当作已知，其余帧生成（与 inpainting 同理），或像 SVD 一样按通道拼接

### 6.3 Classifier-free guidance

和图像一样（L08）。SVD 的一个小技巧：guidance scale **随帧号线性增大**（第一帧小、最后一帧大），因为越往后离条件图越远。

---

## §7 评估

### 7.1 FVD

Fréchet Video Distance：用 Kinetics-400 上预训练的 I3D 抽特征，算生成视频与真实视频特征分布的 Fréchet 距离（与 FID 同理）。

已知缺陷：I3D 特征**偏重单帧内容、对时序质量不敏感**（打乱帧序 FVD 变化不大），数值也受采样数、帧数影响大。论文之间的 FVD 往往不可直接比较。

### 7.2 自动化 benchmark

- **CLIP-SIM**：每帧与 prompt 的 CLIP 相似度取平均
- **帧间一致性**：相邻帧 CLIP / DINO 特征的余弦相似度
- **VBench**：把"视频质量"拆成 16 个维度（主体一致性、运动平滑度、动态程度、美学、物体类别、空间关系……），每个维度用一个专门的**自动**评估器，并验证了与人类偏好的一致性。它不是人评

### 7.3 人类评估

仍然是最终标准：成对比较（A/B）、Elo 排行榜（如 Video Arena）。Movie Gen、Wan 等技术报告都以人评为主要结论。

---

## §8 工程实战：用 SVD 推理

```python
import torch
from diffusers import StableVideoDiffusionPipeline
from diffusers.utils import load_image, export_to_video

pipe = StableVideoDiffusionPipeline.from_pretrained(
    "stabilityai/stable-video-diffusion-img2vid",   # 14 帧；-xt 版本 25 帧
    torch_dtype=torch.float16, variant="fp16",
)
pipe.enable_model_cpu_offload()          # 显存优化

image = load_image("input.jpg").resize((1024, 576))
frames = pipe(image, num_frames=14, num_inference_steps=25,
              motion_bucket_id=127, fps=7,
              decode_chunk_size=4).frames[0]   # VAE 分块解码，省显存
export_to_video(frames, "out.mp4", fps=7)
```

- 输出 14 帧（XT 版 25 帧），按 7fps 播放约 2 秒（XT 约 3.5 秒）
- 显存主要花在 VAE 解码上：`decode_chunk_size` 越小越省
- 试试调 `motion_bucket_id`（越大动作越大）和 `noise_aug_strength`（越大越偏离输入图）

---

## §9 视频生成的"硬"挑战

### 9.1 时间长度

- SVD：2–4 秒；当前开源 DiT（Wan、HunyuanVideo）：一次生成约 5 秒
- 难在哪：token 数 $`\propto`$ 时长，全 attention 算力 $`\propto`$ 时长²（D2）；高质量长视频数据也少
- 出路：**自回归分段生成**——每段以前一段结尾为条件继续生成。但会累积误差（漂移），这正是世界模型要解决的问题，见 L16 §6

### 9.2 物理一致性

扩散模型没有显式物理：水流方向、重力、碰撞、物体数量经常出错。Sora 技术报告自己承认玻璃破碎等基本交互建模不准（L15）。规模能改善常见现象，但对罕见的复杂交互仍不可靠。

### 9.3 复杂动作

- 简单：相机平移、人走路
- 中等：手部动作、抓取
- 困难：体操、多人交互、快速运动（还受 VAE 时间压缩的限制）

---

## §10 与 VLA / Embodied 的连接

### 10.1 世界模型的雏形

视频生成模型 = **没有动作接口的**隐式世界模型。具身研究关心的是：给定 action $`a_t`$，预测 next observation $`o_{t+1}`$ —— 这正是 action-conditioned video generation。代表工作：GAIA-1/2（自动驾驶）、Genie 系列、GameNGen、Cosmos。详见 L16。

### 10.2 训练数据的 action label

普通视频没有 action label，具身研究需要：
- 第一人称视频（Ego4D）：有手部、物体交互，但没有机器人动作
- 仿真：动作无限但有 domain gap
- 机器人示教数据：精确但少（L17）
- 从视频里**反推** latent action（Genie 的思路，L16）

---

## §11 课后任务

### 必做
1. 跑 nb11（简化版 video 网络），对比"去掉 temporal attention"后的帧间一致性
2. 用 SVD 对 5 张不同输入图生成视频，固定种子扫 `motion_bucket_id`，观察运动幅度
3. 阅读 SVD 论文 §3（数据筛选）+ §4（三阶段训练）

### 进阶
4. 按 D1/D2 算一笔账：HunyuanVideo（720p，129 帧，VAE $`4\times8\times8`$，patch $`1\times2\times2`$，$`d=3072`$）的 token 数和 attention/linear 比值
5. 用 D3 的公式，假设 256² 图像的最优 shift 为 1，估算 480p 81 帧视频应取多大的 shift
6. 列出"视频长度从 5 秒到 1 分钟"的工程挑战清单（数据、算力、一致性、评估）

---

## §12 FAQ

**Q1：视频生成不就是"多个图像 + 时间注意力"吗？**

A：2023 年的 SVD 基本是这个思路。今天的主流已经变成：
- 3D VAE 先在时间上压缩
- 全 3D attention，不再区分空间/时间
- 大规模数据筛选 + recaption + 多阶段训练
- 与 token 数匹配的 noise shift

工程复杂度远高于"图像 + 时间维"。

---

**Q2：普通研究者怎么做 video？**

A：
- 从开源模型出发（Wan 1.3B、CogVideoX-2B、LTX-Video 等小模型单卡可推理），用 LoRA 微调
- 选小规模问题（短视频、低分辨率、单一领域）
- 关注**领域问题**（机器人、医学、驾驶）而不是追通用画质

---

**Q3：视频 vs 多视角图像（3D/4D）的区别？**

A：多视角图像也是"多个相关视图"，但：
- 视频帧之间是**时间**关系（有运动、有因果）
- 多视角之间是**几何**关系（同一时刻、不同相机）

数学上都可写成"共享 latent + view/time embedding"，很多多视角生成模型正是从视频模型微调来的。

---

## §13 参考资源

- Ho et al., *Video Diffusion Models*, 2022（**开山论文**）
- Ho et al., *Imagen Video*, 2022
- Blattmann et al., *Align your Latents (Video LDM)*, CVPR 2023
- Blattmann et al., *Stable Video Diffusion*, 2023（**必读**：数据筛选 + 三阶段训练）
- Yang et al., *CogVideoX*, 2024（3D 因果 VAE + 全 3D attention）
- Polyak et al., *Movie Gen*, 2024（最详细的大模型配方之一）
- Wan Team, *Wan: Open and Advanced Large-Scale Video Generative Models*, 2025
- Esser et al., *Scaling Rectified Flow Transformers (SD3)*, 2024（§5.3 的 noise shift 来源）
- Huang et al., *VBench*, CVPR 2024

---

> 下一讲（L15）我们拆解 Sora：OpenAI 公开了什么、没公开什么，以及开源模型怎么把缺的细节补上。
