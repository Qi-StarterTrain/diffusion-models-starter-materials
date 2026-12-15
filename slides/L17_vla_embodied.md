# L17: VLA 与具身智能 —— 课程终点（W16）

> **目标**：把整个课程串起来，应用到 Vision-Language-Action models
> **前置**：L08 (CFG / guidance)，L12 (Flow Matching)，L13 (Consistency)，L16 (World Models)
> **核心问题**：扩散模型如何赋能具身智能？

---

## §1 课程定位

这是整个 16 周课程的**收官讲**。本讲是**框架性**的——一节课讲不完 VLA，但要让你**知道地图**，并且看清扩散/流模型在其中的位置。

本讲的主线只有一个问题：**动作应该怎么表示、怎么生成？** 沿着这条线：

```
离散 token（RT-2、OpenVLA）
   → 压缩 token（FAST）
   → 连续生成模型（Diffusion Policy → Octo / RDT → π0 的 flow matching 动作专家）
   → 2025 前沿（π0.5、知识隔离、实时分块执行、双系统）
```

---

## §2 VLA 的核心定义

**VLA = Vision-Language-Action model**：

```
Input:  图像（一个或多个相机）+ 语言指令 +（通常还有）机器人本体状态
Output: 动作（通常是一段未来动作，action chunk）
```

动作的常见形式：
- **末端执行器**：位置/姿态的增量 + 夹爪开合（如 7 维）
- **关节空间**：每个关节的目标角度（双臂、灵巧手可达几十维）
- **更抽象**：导航路点、子任务（由下层控制器执行）

### 2.1 与传统 robotics 的区别

| 维度 | 传统 robotics | VLA |
|------|-------------|-----|
| 任务表达 | 手写 primitives、状态机 | 自然语言 |
| 感知 | 几何 SLAM、位姿估计 | 预训练 VLM 的视觉表征 |
| 行动 | 规划 + 控制理论 + IK | 神经网络直接输出动作 |
| 泛化 | 靠工程师覆盖情况 | 靠数据与预训练知识 |
| 数据 | 少量标定 | 互联网预训练 + 大量遥操作示教 |

VLA 试图把 LLM 那种**开放世界泛化**带进机器人。

### 2.2 代表工作

| Model | 时间 | 团队 | 动作表示 | 关键特点 |
|-------|------|------|---------|---------|
| **RT-1** | 2022 | Google | 离散 bin | 35M 参数，13 万条真机 episode |
| **RT-2** | 2023 | Google DeepMind | 离散 bin，复用文本 token | VLM（PaLI-X / PaLM-E）与机器人数据联合微调 |
| **Diffusion Policy** | 2023 | Columbia / TRI | DDPM 生成 action chunk | 扩散进入机器人的奠基工作 |
| **Octo** | 2024 | UC Berkeley 等 | 扩散动作头 | 开源通用策略，OXE 预训练 |
| **OpenVLA** | 2024 | Stanford / Berkeley 等 | 离散 bin | 7B，开源，超过 55B 的 RT-2-X |
| **RDT-1B** | 2024 | 清华 | 扩散（DiT） | 双臂，统一动作空间 |
| **GR-2** | 2024 | 字节跳动 | 视频生成预训练 + 动作 | 3800 万视频片段预训练 |
| **π0** | 2024 | Physical Intelligence | **Flow matching 动作专家** | 3.3B，50 步 chunk，最高 50Hz 控制 |
| **π0-FAST / π0.5** | 2025 | Physical Intelligence | FAST token / 混合 | 高效 token 化；开放世界泛化 |
| **GR00T N1** | 2025 | NVIDIA | Flow matching（DiT） | 人形机器人，双系统 |

---

## §3 主线：动作怎么表示

| 表示 | 做法 | 优点 | 缺点 | 代表 |
|------|------|------|------|------|
| 离散 bin | 每维均匀切 256 段，每段一个 token | 直接接 LLM 词表、复用语言训练 | 精度受限；高频/长 chunk 时 token 太多、自回归慢；相邻 token 高度相关，训练信号弱 | RT-1/2、OpenVLA |
| 压缩 token | DCT 变换 + 量化 + BPE（FAST） | token 少、训练快，仍是 LLM 接口 | 自回归解码仍慢 | π0-FAST |
| 连续回归 | MLP 直接回归（L1/L2） | 简单、快 | **多模态时回归到平均值**（绕障时"撞上去"） | OpenVLA-OFT |
| **连续生成** | 扩散 / flow matching 生成整段 chunk | 精确、平滑、能表示多模态 | 需要多步采样；训练比纯 token 复杂 | Diffusion Policy、Octo、RDT、π0、GR00T |

**为什么需要生成模型？** 同一个观测下往往有多种合理动作（从左边绕或从右边绕）。MSE 回归学到的是条件均值 $`\mathbb{E}[a \mid o]`$ —— 两个模式的平均可能正好撞在障碍物上。扩散/流模型学的是完整的 $`p(a \mid o)`$，每次采样落在某一个模式里。nb12 用一个 toy 例子演示了这一点。

![MSE 回归 vs Flow Matching 在多模态示教上的表现](figures/L17_multimodal_actions.png)

读图：示教数据中，从同一起点出发，一半从左绕过障碍、一半从右绕（灰色粗线）。两个模型都以起点为条件、一次输出 16 步的 action chunk：
- **(a)** MSE 回归输出两种示教的平均——一条直线，正好穿过障碍
- **(b)** Flow Matching（L12 的直线路径，10 步 Euler）采样 24 次，绝大多数样本落在左右两个模式之一；仍有个别样本落在两个模式之间，说明模型还不完美。左右比例不是 1:1 也是有限样本和训练误差的结果

---

## §4 RT-1 与 RT-2：开端

### 4.1 RT-1（Google, 2022）

第一个**大规模真机数据**上训练的 transformer 策略：
- 数据：13 台移动机械臂、历时 17 个月采集的约 13 万条 episode，覆盖 700 多条语言指令
- 模型：约 **35M** 参数（FiLM-EfficientNet + TokenLearner + Transformer），3Hz 运行
- 动作：11 维（臂、底盘、模式切换），每维离散成 256 个 bin

结果：训练指令成功率 97%，对新指令、干扰物、新背景的泛化明显好于基线。

### 4.2 RT-2（Google DeepMind, 2023）

把 web 规模的 VLM（PaLI-X 55B、PaLM-E 12B，另有 5B 的消融版本）与 RT-1 的机器人数据**联合微调**（co-fine-tune）：
- 动作的 256 个 bin 直接映射到 VLM 词表里的 token，动作就是"一串数字文本"
- 训练时混合 web 视觉-语言数据和机器人数据，防止 VLM 忘掉世界知识

效果：出现了"语义泛化"，例如"把东西拿给泰勒·斯威夫特"（指向照片）、"拿起可以当锤子用的东西"（拿石头）——这些概念来自 web 数据，不在机器人数据里。

**核心 insight**：把 action 当 language token，VLM 的语义知识就能迁移到控制上。代价：模型巨大、闭源、推理只有几 Hz。

---

## §5 OpenVLA：开源标杆

### 5.1 模型

- 视觉：**DINOv2 + SigLIP** 双编码器，特征按通道拼接（DINOv2 偏空间几何，SigLIP 偏语义）
- 语言骨架：**Llama 2 7B**（基于 Prismatic VLM）
- 动作：7 维（位移、旋转、夹爪），每维在训练数据 1%–99% 分位数之间均匀切 256 个 bin，**覆盖 Llama 词表里最少用的 256 个 token**
- 数据：从 Open X-Embodiment 中精选的约 97 万条轨迹
- 训练：64 张 A100 约 14 天；视觉编码器也一起微调（论文发现这对机器人任务很重要）

### 5.2 结果

- 在 WidowX（BridgeData V2）和 Google 机器人上的 29 个任务中，比 **55B 的 RT-2-X** 绝对成功率高 16.5%，参数量少 7 倍
- 微调到新机器人（Franka）时：在多指令、需要语言理解的任务上优于从零训练的 Diffusion Policy；在单一指令、高灵巧度任务上 Diffusion Policy 更好 —— **离散 token 的短板正是精细连续控制**

### 5.3 LoRA 与部署

- LoRA（rank 32，作用于所有线性层，约占 1.4% 参数）微调效果与全参数微调相当，单张 A100 可训
- 推理：RTX 4090 上 bf16 约 6Hz；4-bit 量化几乎不掉性能、显存减半，但**不提速**
- 后续 **OpenVLA-OFT**（2025）：改成并行解码 + action chunk + 连续动作回归，推理快几十倍，LIBERO 上平均成功率达到 97% 左右 —— 说明"离散 token 自回归"本身是瓶颈

---

## §6 Diffusion Policy：扩散进入机器人（基础工作）

**Diffusion Policy**（Chi et al., RSS 2023）

### 6.1 核心思想

把一段未来动作当作"图像"，用 DDPM 以观测为条件生成：

```
输入：最近 T_o 个观测（图像 + 本体状态），例如 T_o = 2
输出：未来 T_p 步动作 a_{t:t+T_p}，例如 T_p = 16
执行：只执行前 T_a 步（例如 8 步），然后重新观测、重新生成（receding horizon）
```

Loss 就是标准的 ε-prediction MSE（L04）。网络可以是带 FiLM 条件的 1D 时间卷积 UNet，也可以是 transformer。

### 6.2 为什么扩散适合动作

1. **多模态分布**（§3）：Push-T 任务里，同一状态下可以从左或从右推，扩散两种都会，回归/单高斯策略会犹豫或取平均
2. **高维输出**：一次生成整段 chunk（16 × 动作维度），时间上平滑、一致
3. **训练稳定**：不像能量模型（IBC）那样需要负样本，也不像 GAN 那样难训

### 6.3 实验

在 4 个基准、12 个任务（含 Push-T、Robomimic 的 Square/Transport/ToolHang 等）上，相对当时最好的方法平均成功率提升 46.9%。

**代价**：DDPM 需要几十到上百步去噪（训练用 100 步，推理常用 DDIM 10 步左右）。实时性问题由后来的 DDIM / Consistency Policy（L13 §11）/ flow matching 解决。

---

## §7 π0：Flow Matching 动作专家（精讲）

**π0**（Black et al., Physical Intelligence, 2024）。PI 是 2024 年成立的公司，核心成员来自 Google 机器人团队、Stanford、Berkeley。

### 7.1 架构

```
图像（最多 3 个相机）+ 语言指令 ──► PaliGemma 3B（VLM 骨架）  ┐
本体状态 q_t                    ──►                            ├─ 同一个 transformer，两套权重
带噪动作 chunk A^τ（50 × d）+ τ ──► 动作专家 ~300M              ┘
                                          │
                                          ▼
                                 速度场 v_θ(A^τ, o_t)  (50 × d)
```

- **两套权重、一个 transformer**：图像/文本 token 走 VLM 的权重，状态和动作 token 走一套更小的"动作专家"权重（类似只有两个专家、按 token 类型路由的 MoE），各层之间通过 attention 交互。总参数约 3.3B
- **块状因果 attention**：分三块 [图像+文本] → [状态] → [动作]。块内双向，后面的块能看前面，前面的块看不到后面。结果：图像+文本部分**不依赖带噪动作**，它的 KV 在 10 个积分步里**只算一次、反复复用**
- **action chunk**：$`H = 50`$ 步未来动作；不同机器人的动作维度不同，统一补零到最大维度

![π0 的架构与块状因果 attention mask](figures/L17_pi0_architecture_mask.png)

读图：
- **(a)** 所有 token 在同一个 transformer 里，但图像/语言 token 用 VLM 的权重，状态和动作 token 用动作专家的权重；每一层两边一起做 attention
- **(b)** 行是发起 attention 的 token，列是被看的 token（示意，token 数已缩小）。图像+语言是一块，内部双向；状态能看前缀和自己；动作能看所有 token。**右上角是空的**：前缀看不到带噪动作，所以前缀的 KV 与 $`\tau`$ 无关，10 个积分步里只算一次

### 7.2 训练目标（与 L12 一致）

用 L12 的时间约定（$`\tau = 0`$ 是噪声，$`\tau = 1`$ 是数据）：

```math
A^\tau = \tau A + (1-\tau)\epsilon,\qquad \mathcal{L} = \mathbb{E}_{\tau,\epsilon,(A,o)}\left[\Vert v_\theta(A^\tau, o) - (A - \epsilon)\Vert^2\right]
```

- $`\tau`$ 不是均匀采样，而是从偏向**噪声端**的 shifted Beta 分布采样（与 L12 §8 logit-normal、L14 D3 noise shift 的思路相同：把训练算力放在难的地方）
- 注：开源代码 openpi 用相反的时间约定（$`t = 1`$ 是噪声，目标是 $`\epsilon - A`$，推理从 1 积分到 0），两者等价

### 7.3 推理

```python
def pi0_policy(images, instruction, state, n_steps=10):
    kv = vlm_prefix(images, instruction)          # 图像+文本只算一次，缓存 KV
    A = torch.randn(50, action_dim)               # τ = 0：纯噪声
    dt = 1.0 / n_steps
    for i in range(n_steps):                      # 10 步 Euler 积分
        tau = i * dt
        v = action_expert(A, tau, state, kv)      # 只有动作专家部分重算
        A = A + dt * v
    return A                                      # τ = 1：50 步动作 chunk

while True:
    chunk = pi0_policy(cam(), "fold the shirt", robot.state())
    for a in chunk[:K]:                           # 执行前 K 步后重新规划
        robot.step(a)
```

**实时性怎么来的**：
- 10 步积分，但每步只重算 300M 的动作专家（VLM 前缀的 KV 复用）
- 论文报告在消费级 GPU（RTX 4090）上一次推理约 70 多毫秒
- 一次产出 50 步动作；在 50Hz 的机器人上一个 chunk 覆盖 1 秒，执行一部分后再推理下一次 → 实现**最高 50Hz** 的灵巧控制（叠衣服等）

### 7.4 训练配方：预训练 + 后训练

和 LLM 一样分两阶段：
1. **预训练**：PI 自有的 1 万多小时机器人数据（7 种机器人构型、68 个任务）+ Open X-Embodiment 等开源数据。目标是广泛的基础能力和"从错误中恢复"的行为
2. **后训练**：在少量高质量、针对具体复杂任务的数据上微调（叠衣服、收拾餐桌、组装纸箱），获得流畅、高效的执行

互联网的视觉-语言知识来自 **PaliGemma 的预训练**，π0 本身没有在 web 数据上继续训。

### 7.5 结果（定性）

- 开箱即用（只预训练、不微调）的任务上，明显优于 OpenVLA、Octo 等基线
- 微调后可以完成以前的 VLA 做不到的长时程、高灵巧度任务：从烘干机取衣服并叠好、收拾餐桌、组装纸箱
- 消融：从 VLM 初始化、使用 flow matching 动作专家（而非离散自回归），两者都有显著贡献

---

## §8 2025 前沿

### 8.1 π0-FAST：更好的动作 token

**FAST**（Frequency-space Action Sequence Tokenization）：
1. 对 chunk 内每个动作维度做**离散余弦变换（DCT）**——平滑轨迹的能量集中在少数低频系数
2. 量化系数，再用 **BPE** 压缩成少量 token

结果：自回归 VLA 也能处理高频、灵巧的任务；π0-FAST 性能接近扩散版 π0，**训练快约 5 倍**，但推理时自回归解码更慢。

### 8.2 π0.5（2025/4）：开放世界泛化

目标：在**从未见过的家庭**里完成长时程清洁任务（收拾厨房、卧室）。关键：
- 异构数据联合训练：多种机器人、web 数据、高层语义标注（"下一步应该做什么子任务"）
- 推理时先预测高层子任务（文本），再生成低层动作（flow matching）

### 8.3 Knowledge Insulation（2025/5）

问题：把随机初始化的动作专家接到 VLM 上一起训，动作专家的梯度会**破坏 VLM 的预训练知识**。
做法：VLM 骨架用 FAST 离散动作 token 训练（保持"语言模型式"的训练信号），动作专家**梯度不回传到 VLM**（stop-gradient）。结果：训练快、推理快、泛化更好。

### 8.4 实时分块执行（Real-Time Chunking, 2025/6）

问题：推理要几十到上百毫秒。同步执行会停顿；异步执行时新 chunk 和正在执行的旧 chunk 衔接处会跳变。
做法：把生成新 chunk 看作 **inpainting**——推理期间必然会执行掉的前几步"冻结"为旧 chunk 的动作，其余部分在 flow matching 采样时用 **guidance**（L08 的思路，类似 ΠGDM）与之平滑衔接。不需要重新训练。PI 报告推理延迟增加到 +200ms 时成功率仍基本不降。

### 8.5 从经验中学习：π*0.6 与 Recap（2025/11）

在 π0.6 基础上，用真实部署中的经验（自主尝试 + 人类纠正）做优势条件化的强化学习，让策略在做咖啡、叠衣服、组装纸箱等任务上更稳定、更快。

### 8.6 双系统架构

- **Helix**（Figure, 2025/2）：7B VLM（"系统 2"，约 7–9Hz）负责理解场景和语言，输出 latent 给 80M 的视觉运动策略（"系统 1"，200Hz）控制整个人形上半身
- **GR00T N1**（NVIDIA, 2025/3）：VLM（系统 2）+ 基于 DiT 的 flow matching 动作模块（系统 1），数据混合真机、人类视频和合成数据，开源权重

> 共同点：**慢而聪明的 VLM + 快而精确的生成式动作模块**。π0 的"VLM + 动作专家"是这个模式的一个紧耦合版本。

---

## §9 RDT-1B（清华，2024）

**Robotics Diffusion Transformer**：
- 1.2B 参数的 **DiT**，扩散生成动作 chunk；SigLIP 视觉编码 + T5-XXL 语言编码
- **统一动作空间**：设计一个 128 维的"物理可解释"动作空间，不同机器人的动作按物理含义填入对应槽位，从而能在 46 个数据集、100 万+条轨迹上预训练
- 再在自采的 6000+ 条**双臂**（ALOHA 类）数据上微调，擅长双臂协作

| | π0 | RDT-1B |
|---|------|--------|
| 参数 | 3.3B | 1.2B |
| 动作生成 | Flow matching | 扩散（DiT） |
| 骨架 | VLM（PaliGemma）+ 动作专家 | 冻结的视觉/语言编码器 + DiT |
| 预训练数据 | 1 万+ 小时自有 + 开源 | 开源数据集（46 个） |
| 开源 | 代码 + 权重（openpi） | 全部 |

---

## §10 关键设计选择

### 10.1 Action chunk 长度

- 太短：频繁重新规划，动作不连贯，难以表示"停顿后继续"等非马尔可夫行为
- 太长：对环境变化反应慢，开环执行时间长
- 常见取值：Diffusion Policy 预测 16 步执行 8 步；ACT 和 π0 用 50 步左右（对应 50Hz 下约 1 秒）。chunk 长度要按控制频率换算成**时间**来考虑

### 10.2 观测上下文

- 历史帧：Diffusion Policy 用 2 帧；很多 VLA 只用当前帧（加本体状态），历史太长反而容易学到虚假相关
- 多相机：第三人称 + 腕部相机是标配，腕部相机对精细操作很重要

### 10.3 采样步数与实时性

| 方法 | 每个 chunk 的去噪/积分步数 | 加速手段 |
|------|------------------------|---------|
| Diffusion Policy | 100（DDPM）/ 约 10（DDIM） | 换求解器 |
| Consistency Policy | 1–3 | 一致性蒸馏（L13） |
| π0 | 10 | FM 直线路径 + KV 复用 |
| 异步执行 | — | 实时分块执行（§8.4） |

---

## §11 数据问题（最重要）

VLA 的核心瓶颈是**数据**。

### 11.1 数据来源

| 来源 | 量级 | 优 | 劣 |
|------|------|----|----|
| 遥操作示教（ALOHA、VR 等） | 千–万小时 | 质量高、与部署一致 | 贵、慢 |
| 手持采集设备（如 UMI） | 便宜、可在野外采 | 无需机器人 | 与机器人有差异 |
| 仿真 | 无限 | 便宜、有精确标签 | sim-to-real gap |
| 开源汇总（OXE） | 100 万+ 条轨迹 | 多样 | 异构、质量参差 |
| 人类视频（Ego4D 等） | 数千小时 | 海量、真实 | 没有机器人动作 |
| 视频生成 / 世界模型合成 | 任意 | 可控、可造罕见场景 | 物理不一定对（L16） |

### 11.2 关键开源数据集

- **Open X-Embodiment**（Google DeepMind 牵头，2023）：21 家机构合作汇总，100 万+ 条真机轨迹，22 种机器人构型
- **DROID**（2024）：7.6 万条轨迹、约 350 小时，由 18 个实验室历时约 12 个月、在 564 个场景中用同一套 Franka 平台采集，场景多样性很高
- **AgiBot World**（智元，2024–2025）：百万级轨迹，大量双臂/人形数据
- **RH20T**（上海交大，2023）：多模态（力觉、音频等）接触丰富的操作数据；论文报告 11 万+ 序列（按相机视角计数）

### 11.3 数据飞轮

1. 采集 → 训练初始模型 → 部署
2. 部署中记录成功、失败和人类纠正 → 改进模型（π*0.6 的 Recap 就是一个例子）
3. 模型越好，能部署的场景越多，数据越多

---

## §12 课程的工具链组合

| 工具 | 在 VLA 中的角色 |
|------|---------------|
| DDPM（L04） | Diffusion Policy 的训练目标 |
| Score SDE / ODE（L06） | 理解采样、guidance、inpainting 的数学 |
| DDIM（L07） | Diffusion Policy 的加速采样 |
| CFG / guidance（L08） | 条件采样；实时分块执行里的 inpainting guidance |
| DiT（L11） | RDT、GR00T 的动作网络；AdaLN 注入时间步 |
| Flow Matching（L12） | π0、GR00T 的动作生成 |
| Consistency（L13） | Consistency Policy：1–3 步实时控制 |
| Video Diffusion（L14–15） | 视频生成预训练（GR-2）、用视频规划（UniPi） |
| World Models（L16） | 策略评估、规划（V-JEPA 2-AC）、合成数据 |

→ 你已经具备**读懂并复现 π0 这类模型的核心工具**。

---

## §13 研究方向建议

当前仍然开放、适合作为课题的方向：

1. **更快的动作生成**：如何在 1–2 步内保持 flow matching 动作的质量（一致性蒸馏、MeanFlow 类方法用于动作）
2. **少样本适配**：如何用尽量少的示教适配新机器人、新任务（LoRA、动作空间对齐）
3. **世界模型用于评估与训练**：用动作条件视频模型给策略打分，能否替代部分真机评测？
4. **VLM 知识的保持**：知识隔离之外，还有什么办法让动作训练不破坏语义知识？
5. **从部署经验中学习**：离线/在线 RL 与生成式策略的结合

选择方向时，先跑通一个 baseline，再从 ablation 中发现问题，往往就是一个可做的研究课题。

---

## §14 课后任务

### 必做
1. 跑通 nb12：比较 diffusion policy 与 MSE 回归在"双目标"数据上的差异，解释为什么回归会撞墙
2. 启动 Project 5（VLA action diffusion）
3. 精读 π0 论文 §3–§4，画出块状因果 attention 的 mask 矩阵

### 进阶
4. 在 nb12 里把 DDPM 换成 flow matching（L12 的直线路径），比较 10 步积分与 DDPM 的质量
5. 实现 FAST 的第一步：对 nb12 的轨迹做 DCT，看保留多少个低频系数就能重建到可接受误差
6. 读实时分块执行（RTC）论文，说明它与 L08 的 inpainting guidance 有什么关系

---

## §15 FAQ

**Q1：VLA 与 LLM 的关系？**

A：VLA 通常基于 VLM，VLM 基于 LLM：
- LLM：text
- VLM：text + image
- VLA：text + image + action

但"动作"不只是多一种 token：它是连续的、高频的、需要精确的，这正是生成模型（扩散 / flow matching）派上用场的地方。

---

**Q2：VLA 需要 PhD 才能做吗？**

A：**不**。但需要：
- 扎实的 ML 基础（这门课程帮你打实）
- 一张能微调的 GPU（LoRA 微调 7B 级模型需要 24GB 以上显存，小模型更少）
- 数据（OXE、DROID、LIBERO 仿真足够开始）
- 一台能做真机实验的机器人会大大加分，但仿真基准（LIBERO 等）也能做很多工作

---

**Q3：VLA 距离大规模实际应用还有多远？**

A：成熟度差别很大：
- 结构化场景的抓取放置：已经可以稳定工作
- 家庭服务（叠衣服、收拾房间）：演示已经很惊艳，但可靠性和成本离量产还有距离
- 通用人形机器人：更远

工业场景比家庭简单，因为环境结构化、任务固定。

---

**Q4：离散 token 和扩散/流动作头，哪个会赢？**

A：目前的趋势是**结合**：VLM 骨架用 token 化的动作（FAST）训练以保持语言模型式的学习信号，动作专家用 flow matching 输出精确的连续动作（知识隔离）。纯离散自回归在高频灵巧任务上吃亏，纯回归在多模态任务上吃亏。

---

## §16 给课程结束的话

恭喜你！

从 DDPM 到 π0，我们走完了 6 年的研究历程。你现在拥有：
1. 扎实的扩散数学基础（推导 ELBO、Score SDE、Flow Matching、Consistency）
2. 工程能力（造过 DDPM、跑过 SD、训过 LoRA、写过 action diffusion）
3. 论文阅读地图（20 篇左右的核心论文）
4. 研究 taste（知道哪些是 SOTA、哪些是炒作、怎么分辨"报告说的"和"实际做到的"）

**下一步**：
- 选一个具体方向（如 action FM、VLA 微调、world model）
- 写一个具体项目（GitHub repo）
- 投一篇会议（CoRL / RSS / NeurIPS workshop 起步）

---

## §17 参考资源

- Brohan et al., *RT-1: Robotics Transformer for Real-World Control at Scale*, 2022
- Brohan et al., *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control*, 2023
- Chi et al., *Diffusion Policy*, RSS 2023（**必读**）
- Octo Model Team, *Octo: An Open-Source Generalist Robot Policy*, 2024
- Kim et al., *OpenVLA*, 2024（**必读**）
- Black et al., *π0: A Vision-Language-Action Flow Model for General Robot Control*, 2024（**必读**）
- Liu et al., *RDT-1B*, 2024
- Pertsch et al., *FAST: Efficient Action Tokenization for Vision-Language-Action Models*, 2025
- Physical Intelligence, *π0.5*, 2025；*Knowledge Insulating VLA Models*, 2025；*Real-Time Execution of Action Chunking Flow Policies*, 2025
- NVIDIA, *GR00T N1*, 2025
- Open X-Embodiment Collaboration, *Open X-Embodiment*, 2023
- Khazatsky et al., *DROID*, 2024

---

> **课程完结。** 你不再是学生，开始当研究者。下一步：动手做。
