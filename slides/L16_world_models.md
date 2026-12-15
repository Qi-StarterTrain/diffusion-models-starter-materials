# L16: 世界模型（W15）

> **目标**：理解 world model 的定义、三条技术路线（尤其是扩散世界模型）与核心难题
> **前置**：L11 (DiT)，L13 (Consistency / 少步生成)，L14–L15 (Video Diffusion)
> **核心问题**：扩散视频生成 vs world model 的本质区别是什么？

---

## §1 课程定位

我们已经能用 Sora-like 模型生成漂亮视频。但视频生成 ≠ 世界模型。

**世界模型 (World Model)**：agent 内部对"**如果我这样做，世界会怎样变化**"的预测模型。它是 model-based RL、规划、以及具身智能里"在脑子里试一试"的基础。

本讲的路线图：

| 路线 | 预测什么 | 代表 | 与本课的关系 |
|------|---------|------|-------------|
| 潜变量状态空间模型 | 紧凑 latent state | World Models (2018)、Dreamer V1–V3 | 经典基线 |
| 离散 token + 自回归 | VQ token | GAIA-1、Genie | LLM 式做法 |
| **扩散世界模型** | 像素 / 视频 latent | DIAMOND、GameNGen、Genie 2/3、GAIA-2、Cosmos | **本课的主线** |
| 表征空间预测（对照） | 自监督特征 | V-JEPA 2 | 不生成像素的另一条路 |

### 本讲关键公式

| # | 内容 | 位置 |
|---|------|------|
| K1 | 世界模型的接口：$`p(o_{t+1} \mid o_{\le t}, a_{\le t})`$ | §2 |
| K2 | **rollout 误差累积**：$`e_H \le \varepsilon\,\frac{L^H - 1}{L - 1}`$ | §6.6 |
| K3 | **上下文噪声增强**：训练时给历史帧加噪，推理时历史帧带误差也不崩 | §6.6 |

---

## §2 World Model 的形式定义

### 2.1 数学接口

观测空间上的定义：

```math
W:\ (o_{\le t},\ a_{\le t}) \ \mapsto\ p(o_{t+1} \mid o_{\le t},\ a_{\le t})
```

给定历史观测 $`o`$ 和动作 $`a`$，预测下一个观测的**分布**（未来本质上不确定）。

潜状态上的定义（更紧凑）：

```math
s_t = \text{enc}(o_{\le t}),\qquad s_{t+1} \sim p(s_{t+1} \mid s_t, a_t),\qquad \hat o_{t+1} = \text{dec}(s_{t+1})
```

很多世界模型还同时预测奖励 $`r_t`$ 和终止信号，以便在"想象"里做强化学习。

### 2.2 与视频扩散的区别

| 维度 | Video Diffusion | World Model |
|------|----------------|-------------|
| 条件 | 文本 / 首帧 | 历史观测 + **动作** |
| 输出 | 一整段视频 | 下一步（或下一段）观测 / 状态 |
| 生成方式 | 通常一次性、双向 | **自回归**、逐步与 agent 交互 |
| 用途 | 内容创作 | 规划、训练策略、评估策略、生成数据 |
| 训练数据 | (caption, video) | (observation, action, next observation) |
| 速度要求 | 可以慢 | 交互/控制时必须快 |

**两个关键差异：action 接口，和自回归 rollout**。前者决定它能不能回答"如果"，后者决定它能不能跑得久。

---

## §3 三条路线一览

```
观测 o_t ──► 编码 ──► 状态 / token / latent ──► 动态模型 (+ a_t) ──► 下一步 ──► 解码 ──► ô_{t+1}
                         │                         │
            RSSM：连续+离散 latent     RNN / transformer
            Token AR：VQ token          自回归 transformer（MaskGIT）
            Diffusion：视频 latent      扩散去噪（以历史 + 动作为条件）
            JEPA：自监督特征             预测器（不解码回像素）
```

---

## §4 路线一：潜变量状态空间模型

### 4.1 Ha & Schmidhuber, *World Models* (2018)

```
Vision (V)：     VAE，把画面编码成 z
Memory (M)：     MDN-RNN，(z_t, a_t, h_t) → p(z_{t+1})（混合高斯）
Controller (C)： 线性策略，(z_t, h_t) → a_t
```

训练分离：先训 V，再训 M，最后用进化策略（CMA-ES）训很小的 C。在 CarRacing 和 VizDoom 上，C 甚至可以**完全在 M 生成的"梦"里训练**再迁移回真实环境。

这个"先学世界模型，再在其中学策略"的范式至今有效。局限：VAE 有损、RNN 容量小、只在玩具环境上验证。

### 4.2 Dreamer 系列（Hafner et al., 2019–2025）

核心是 **RSSM**（Recurrent State-Space Model），状态分两部分：

```
确定性部分 h_t = GRU(h_{t-1}, z_{t-1}, a_{t-1})        —— 记忆
随机部分   z_t ~ q(z_t | h_t, o_t)    （后验，训练时用）
           z_t ~ p(z_t | h_t)          （先验，想象时用）
解码       (h_t, z_t) → ô_t, r̂_t, ĉ_t（观测、奖励、是否继续）
```

训练：重建观测 + 预测奖励 + 让先验接近后验（KL 项）。
使用：从真实状态出发，**只用先验**在 latent 里想象几十步，在想象轨迹上训练 actor-critic。

**DreamerV3**（2023，Nature 2025）：**一套固定超参数**在 150+ 个任务（Atari、DMC、Minecraft 等）上都能工作，并且第一次从零开始在 Minecraft 里挖到钻石。关键技巧：
- **symlog** 变换：预测 $`\text{sign}(x)\log(1+|x|)`$，应对不同任务奖励尺度相差几个数量级
- **KL balancing + free bits**：先验和后验以不同权重互相靠近，KL 小于阈值时不再惩罚
- **离散 latent**：32 个类别变量 × 每个 32 类，用 straight-through 梯度
- 回报按百分位归一化

### 4.3 旁注：一定要重建像素吗？

**MuZero**（DeepMind, 2020）学的模型只预测**奖励、价值和策略**，完全不重建画面，在其上做 MCTS，下围棋、国际象棋、Atari 都达到很高水平。它说明：**对规划有用的世界模型不必能"画"出世界**。这个思路在 §7 的 JEPA 里会再出现。

---

## §5 路线二：离散 token + 自回归

### 5.1 GAIA-1（Wayve, 2023）

自动驾驶世界模型，9B 参数，训练数据是 Wayve 2019–2023 年在伦敦采集的约 4,700 小时驾驶视频。

- **Tokenizer**：把每帧编码成离散 token
- **World model**：自回归 transformer，输入图像 token + 文本 token + 动作（速度、转向）token，预测下一个图像 token
- **解码器：视频扩散模型**，把预测的 token 渲染成高分辨率、时间平滑的视频

用途：反事实（"如果当时左转"）、长时间未来预测、生成罕见场景作为训练数据。

> 注意第三点：即使是"token 路线"，最后一步渲染也交给了扩散模型。**GAIA-2**（2025）则整体换成了 latent 扩散，支持多摄像头与更丰富的条件控制。

### 5.2 Genie（DeepMind, 2024）

*Generative Interactive Environments*：从**没有动作标签**的游戏视频里学出一个"可玩"的世界模型。11B 参数，训练数据是从互联网筛选的约 3 万小时 2D 平台游戏视频。

三个组件：
1. **Video tokenizer**（ST-transformer + VQ）：视频 → 离散 token
2. **Latent Action Model (LAM)**：看 $`o_t`$ 和 $`o_{t+1}`$，推断"中间发生了什么动作"，量化到一个**很小的离散码本**（只有个位数个动作）。码本小是关键：迫使 latent action 只编码"可控的变化"
3. **Dynamics model**：输入过去的 token 和 latent action，用 **MaskGIT**（并行地迭代填充被 mask 的 token）预测下一帧 token；时间上自回归

推理：用户每一步选一个 latent action（相当于按键），Genie 生成下一帧——**可以"玩"一个从一张图片生成的新世界**。论文还在机器人视频上训练了一个较小的版本，学到的 latent action 同样一致。

局限：画质和分辨率低、几秒后就会漂、帧率远低于实时。

---

## §6 路线三：扩散世界模型

### 6.1 为什么是扩散

- **未来是多模态的**：同一动作下可能有多种结果，扩散建模完整分布（L17 的 Diffusion Policy 用的是同一个论点）
- **细节重要**：离散 token 或小 latent 可能丢掉对决策关键的小细节（远处的敌人、交通灯颜色）
- **能复用视频预训练**：直接从视频扩散模型（甚至 SD）微调

### 6.2 DIAMOND（2024）

*Diffusion As a Model Of eNvironment Dreams*：在 Atari 上用扩散模型做世界模型，**agent 完全在扩散模型生成的"梦"里训练**。
- 以过去几帧和动作为条件，生成下一帧（EDM 框架，只需很少的去噪步）
- Atari 100k 基准上人类归一化分数均值 1.46，是当时"完全在世界模型里训练"的 agent 的最好成绩
- 论文的核心论点就在标题里：*Visual Details Matter*

### 6.3 GameNGen（Google, 2024）

*Diffusion Models Are Real-Time Game Engines*：用扩散模型**实时运行 DOOM**。
1. 先训练一个 RL agent 玩游戏，记录大量 (画面, 动作) 轨迹
2. 把 **SD 1.4** 改成以"过去若干帧 + 动作序列"为条件，预测下一帧
3. 推理时只用很少的去噪步，在单个 TPU 上约 20 FPS

最关键的技巧是**给上下文帧加噪声增强**（§6.6）：没有它，自回归 rollout 几秒就崩。下一帧预测的 PSNR 约 29.4（与有损 JPEG 相当）；人类评估者区分短片段的真假只比随机猜略好。

### 6.4 Genie 2 / Genie 3（DeepMind, 2024–2025）

- **Genie 2**（2024/12）：从一张图生成可交互的 3D 世界；自回归的 latent 扩散模型（帧间自回归，每帧扩散去噪）；可交互的时长在一分钟量级
- **Genie 3**（2025/8）：**实时**交互，720p、24 FPS，场景一致性保持几分钟；支持用文本在交互过程中触发事件（"下雨了"）。官方强调一致性是**涌现**的（没有显式 3D 表示），同时承认可交互时长、多 agent、真实地点还原等方面仍有局限

### 6.5 Cosmos（NVIDIA, 2025）

"世界基础模型"平台：同时提供扩散和自回归两类视频世界模型，在大规模筛选过的视频上预训练（数据处理流水线本身就是一大贡献），定位为**通用预训练底座**，再用少量机器人/驾驶数据做动作条件的后训练。

### 6.6 核心难题：自回归 rollout 会漂

**K2：误差为什么会累积？** 设真实动态 $`f`$、学到的模型 $`\hat f`$，单步误差 $`\Vert \hat f(s) - f(s)\Vert \le \varepsilon`$，$`\hat f`$ 的 Lipschitz 常数为 $`L`$。记第 $`h`$ 步的状态误差为 $`e_h`$：

```math
e_{h+1} = \Vert \hat f(\hat s_h) - f(s_h) \Vert \le \Vert \hat f(\hat s_h) - \hat f(s_h)\Vert + \Vert \hat f(s_h) - f(s_h)\Vert \le L\,e_h + \varepsilon
```

从 $`e_0 = 0`$ 递推：

```math
e_H \le \varepsilon\,(1 + L + \dots + L^{H-1}) = \varepsilon\,\frac{L^H - 1}{L - 1}
```

- $`L \lt 1`$（动态是收缩的）：误差有界，约 $`\varepsilon/(1-L)`$
- $`L \gt 1`$（动态会放大扰动）：误差**指数**增长

> 常见的说法"单步 99% 准确，100 步后 $`1-0.99^{100}=63\%`$ 误差"把两件事混在一起了：$`0.99^{100}\approx 0.37`$ 是"假设每步独立地以 1% 概率出错时，100 步全对的概率"，不是误差大小。真正的问题是上面的**放大效应**，以及下面的分布偏移。

**更根本的问题：分布偏移（exposure bias）**。训练时条件是真实历史 $`o_{\le t}`$，推理时条件是模型自己生成的 $`\hat o_{\le t}`$。生成的帧哪怕只是略模糊，也是训练时没见过的输入，模型的输出会更偏，再作为下一步的输入……

**K3：对策**

1. **上下文噪声增强**（GameNGen、DIAMOND 等）：训练时给历史帧加随机强度的高斯噪声，并把噪声强度作为条件输入；推理时给历史帧加少量噪声。模型学会"不要完全相信历史，用它的低频信息就好"

```python
# 训练：给上下文帧加噪声增强
sigma_ctx = torch.rand(B) * sigma_max                 # 每个样本随机强度
ctx_noisy = ctx_frames + sigma_ctx.view(B,1,1,1,1) * torch.randn_like(ctx_frames)
pred = model(noisy_target, t, context=ctx_noisy,
             ctx_noise_level=sigma_ctx, actions=actions)
```

2. **Diffusion Forcing**（2024）：训练时每一帧独立采样噪声水平，模型同时学会"干净历史 + 带噪当前""带噪历史 + 更噪当前"等各种组合；推理时可以灵活安排各帧的去噪进度
3. **Self Forcing**（2025）：训练时就用模型**自己生成的**历史作为条件，直接消除训练-推理不一致

![rollout 漂移与上下文噪声增强](figures/L16_rollout_drift.png)

读图：
- **(a)** K2 的误差上界：$`L`$ 略大于 1 时，100 步后误差就放大了两三个数量级
- **(b)(c)** 一个可以自己复现的 toy 实验（脚本 `slides/figures/src/make_l16.py`）：数据是嵌在 16 维空间里的单位圆上的匀速转动，学一个 MLP 做一步预测；rollout 时每步加 std 0.02 的噪声，模拟"生成的帧总有一点误差"。训练时**不加**噪声增强的模型（红）从没见过偏离流形的输入，误差一路累积，1000 步后平均偏离约 0.84；训练时给输入加 σ = 0.1 噪声增强的模型（蓝）学会了"把偏离的状态拉回流形"，误差稳定在噪声水平（约 0.08）。这正是 GameNGen 等给上下文帧加噪的原因
4. **实时性**：交互需要每帧几十毫秒，必须少步生成——一致性蒸馏、分布匹配蒸馏（L13）在这里是刚需。CausVid、Self Forcing 都是把双向多步教师蒸馏成因果、少步的学生

---

## §7 对照：JEPA —— 不生成像素的世界模型

LeCun 的立场（*A Path Towards Autonomous Machine Intelligence*, 2022）：生成每一个像素既浪费又困难（树叶怎么晃根本不可预测，也不重要）；世界模型应该在**抽象表征空间**里预测。

**JEPA**（Joint-Embedding Predictive Architecture）：
- 编码器把观测映射到表征 $`s = \text{enc}(o)`$
- 预测器在表征空间里预测：$`\hat s_{t+1} = \text{pred}(s_t, a_t)`$
- 损失在表征空间算，**不解码回像素**；用 EMA 目标编码器等手段防止表征塌缩

**V-JEPA 2**（Meta, 2025）：
1. 在超过 100 万小时的互联网视频上自监督预训练（不需要动作）
2. 再用**不到 62 小时**的机器人数据（DROID）训练动作条件预测器（V-JEPA 2-AC）
3. 在新实验室的机械臂上做零样本抓取放置：给一张目标图像，在表征空间里用 MPC 搜索动作序列，使预测的表征接近目标表征

| | 生成式（扩散）世界模型 | JEPA |
|---|---|---|
| 预测对象 | 像素 / 视频 latent | 自监督表征 |
| 能否"看"到想象的未来 | 能（可直接给人看、做数据） | 不能直接看 |
| 计算 | 贵（生成每个细节） | 便宜 |
| 擅长 | 仿真、数据生成、交互内容 | 规划、控制 |

这是一个**开放的争论**，两条路线都在快速进展。

---

## §8 世界模型的用途

1. **在想象中学策略**：Dreamer、DIAMOND —— 大幅提高样本效率（真实交互很少）
2. **规划**：MuZero（树搜索）、V-JEPA 2-AC（MPC）—— 在模型里试多个动作序列，选最好的执行
3. **评估策略**：机器人真机评测又慢又贵。用动作条件的世界模型给策略"打分"，筛掉明显差的版本再上真机（1X 的世界模型公开目标之一就是这个）
4. **合成数据与罕见场景**：GAIA、Cosmos —— 生成事故、极端天气等真实数据里很少的情况
5. **交互式内容**：Genie 3、GameNGen —— 可玩的生成世界

注意：**用世界模型替代仿真器去训练真机策略**（"在世界模型里训练，再部署到真机"）在复杂操作任务上仍是研究问题：模型"看起来对"不等于物理上对，策略会去利用模型的漏洞（model exploitation）。

---

## §9 一个思考框架：世界模型能回答什么问题

（这是讲者为了组织讨论用的框架，**不是业界标准分级**。）

| 层次 | 能回答的问题 | 例子 |
|------|------------|------|
| 预测 | "接下来大概会发生什么？" | 无动作的视频生成（Sora） |
| 动作条件 rollout | "如果我按这个动作序列做，会怎样？" | GAIA、Genie、GameNGen、Dreamer |
| 反事实比较 | "做 A 和做 B，哪个结果更好？" | 规划、策略评估 |
| 干预与因果 | "改变某个物理量（质量、摩擦）会怎样？" | 需要显式因果结构，目前很弱 |

当前最好的系统在第二、三层，并且只在训练分布附近可靠。

---

## §10 扩散做世界模型：优势与难点

### 10.1 优势

1. **多模态未来**：给出分布而不是均值，不会把"左转或右转"平均成"直行"
2. **视觉细节**：保留对决策重要的小细节
3. **复用视频预训练**：从视频扩散模型出发，只需少量动作数据后训练
4. **连续动作容易接入**：动作像时间步一样作为条件注入（AdaLN、cross-attention）

### 10.2 难点

1. **慢**：多步去噪 vs 实时交互 → 少步蒸馏（L13）
2. **漂移**：自回归 rollout 的分布偏移 → 噪声增强、Diffusion Forcing、Self Forcing（§6.6）
3. **长期记忆**：上下文长度有限，走出视野再回来，场景可能变了 → 更长上下文、KV cache、显式记忆，仍是开放问题
4. **动作可控性**：强大的视觉先验可能"无视"动作（无论按什么键画面都差不多）→ 需要动作多样的数据，以及专门的可控性评测（不能只看 FVD/PSNR）
5. **难以反向传播**：Dreamer 可以直接把梯度穿过 RSSM 来训练策略；对多步扩散的 rollout 求梯度很贵，所以 DIAMOND 等在想象轨迹上用的是标准 RL 算法，而不是穿过模型反传

---

## §11 课后任务

### 必做
1. 阅读 Ha & Schmidhuber 2018（交互式网页版很好读）
2. 把 nb11 的 toy 视频模型改成**动作条件**的：把每帧的旋转角度当作动作输入，训练后用不同的动作序列 rollout，观察模型是否听动作
3. 写一段对比：Genie（MaskGIT token）与 GameNGen（扩散）在"如何预测下一帧"上的差异

### 进阶
4. 在第 2 题的模型上做实验：训练时有/无上下文噪声增强，比较 rollout 50 步后的画面质量
5. 读 DreamerV3，解释 symlog 和 free bits 分别解决什么问题
6. 读 V-JEPA 2，写一页"生成式 vs JEPA 世界模型"的立场陈述

---

## §12 FAQ

**Q1：Sora 算 world model 吗？**

A：**部分算**。它能预测"世界通常怎么变化"（§9 第一层），但没有动作接口，不能回答"如果我做 X"。OpenAI 的 "world simulator" 是方向性的表述，不是严格的技术定义。

---

**Q2：World model 必须用扩散吗？**

A：**不**。Dreamer 用 RSSM，GAIA-1 和 Genie 用离散 token 的自回归 transformer（Genie 的动态模型是 MaskGIT），MuZero 和 JEPA 甚至不生成像素。扩散的优势在视觉细节和多模态分布；目前高画质、可交互的系统（GameNGen、Genie 2/3、GAIA-2）多数是扩散或"帧间自回归 + 帧内扩散"的混合。

---

**Q3：World model 与 LLM 的关系？**

A：LLM 可以看作"文本世界"的模型：预测下一个 token，学到了大量关于世界的描述性知识，但缺少视觉、物理和动作接口。一个活跃的方向是把 VLM 的语义知识、视频模型的动态知识和机器人的动作数据合在一起（L17 的 VLA 是其中一种组合方式）。

---

## §13 参考资源

- Ha & Schmidhuber, *World Models*, NeurIPS 2018
- Hafner et al., *Mastering Diverse Domains through World Models (DreamerV3)*, 2023
- Schrittwieser et al., *MuZero*, Nature 2020
- Hu et al., *GAIA-1: A Generative World Model for Autonomous Driving* (Wayve), 2023
- Bruce et al., *Genie: Generative Interactive Environments* (DeepMind), ICML 2024
- Alonso et al., *Diffusion for World Modeling: Visual Details Matter in Atari (DIAMOND)*, NeurIPS 2024
- Valevski et al., *Diffusion Models Are Real-Time Game Engines (GameNGen)*, 2024
- Chen et al., *Diffusion Forcing*, NeurIPS 2024
- NVIDIA, *Cosmos World Foundation Model Platform for Physical AI*, 2025
- Assran et al., *V-JEPA 2*, 2025
- LeCun, *A Path Towards Autonomous Machine Intelligence*, 2022（**JEPA / 世界模型哲学**，必读）

---

> 下一讲（L17）—— **我们终于到达 VLA**。把所有前面学的东西汇总到机器人。
