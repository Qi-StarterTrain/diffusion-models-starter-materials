# 论文导读 17: Sora Technical Report (OpenAI, 2024)

**标题**：Video generation models as world simulators
**作者**：Tim Brooks, Bill Peebles, Connor Holmes, Will DePue, Yufei Guo, Li Jing, David Schnurr, Joe Taylor, Troy Luhman, Eric Luhman, Clarence Ng, Ricky Wang, Aditya Ramesh (OpenAI)
**发布**：2024 年 2 月（技术报告 / 博客形式）
**核心地位**：⭐⭐⭐⭐⭐ 把"3D 压缩 + DiT + 规模"路线推到聚光灯下的一篇报告

---

## 一、为什么必读

- 第一次展示了长达约 1 分钟、高清、连贯性很强的生成视频，改变了整个领域的预期
- 报告提出的路线（视频压缩网络 → 时空 latent patch → diffusion transformer → 规模）随后被几乎所有大模型采用
- 作者之一 Bill Peebles 是 DiT（paper note 12）的第一作者

**注意**：这是一篇**技术报告**（非论文），缺乏：
- 模型规模、架构细节
- 训练数据来源和规模
- 损失函数与采样细节
- 任何消融实验

→ 需要**批判性阅读**：区分"报告写了的""样片展示的"和"别人猜的"。课上 L15 用【报告】【开源】【推测】三种标记做这件事。

---

## 二、报告写了什么

| 小节 | 内容 |
|------|------|
| Turning visual data into patches | 视频压缩网络把视频压到时空 latent，再切成 spacetime patches 作为 token |
| Scaling transformers | Sora 是 diffusion transformer：输入带噪 patch 和条件，预测干净 patch；同一 prompt 下，训练算力 ×4、×32 时样片质量明显提升 |
| Variable durations, resolutions, aspect ratios | 在原生尺寸上训练；能生成横屏、竖屏；构图比正方形裁剪训练的模型好 |
| Language understanding | DALL·E 3 的 re-captioning；推理时用 GPT 把短 prompt 扩写成长描述 |
| Prompting with images and videos | 图生视频、向前/向后延长视频、SDEdit 视频编辑、两段视频之间的过渡 |
| Image generation | 单帧视频，最高 2048×2048 |
| Emerging simulation capabilities | 3D 一致性、长程连贯与物体恒存、与世界交互、模拟数字世界（Minecraft） |
| Discussion | 局限：物理交互不准等（见下） |

**没写的**：参数量、数据、VAE 压缩率、patch 大小、attention 设计、预测目标（ε / v / x）、采样步数、训练算力的绝对值。

---

## 三、Spacetime Latent Patches

把视频**先压缩成 latent**，再划分成 3D patch，flatten 成 token 序列：
- 不同时长、分辨率的视频 → 不同 token 数
- transformer 天然支持变长

**常见误读**：在原始像素上算 token 数（例如"1080p 视频用 4×32×32 的 patch 得到 91 万 token"）。报告明确说 patch 是切在压缩后的 latent 上的。

---

## 四、Emergent Capabilities（争议焦点）

报告的四个 claim，以及基于公开样片和后续使用的评价：

| Claim | 评价 |
|-------|------|
| 3D consistency | 简单相机运动下成立；复杂运动时几何会漂 |
| Long-range coherence & object permanence | 短时间、少物体成立；长时间、多物体经常失败 |
| Interacting with the world（笔触留在画布上、汉堡咬痕） | 有时对，有时错——与下面的"局限"直接矛盾 |
| Simulating digital worlds（Minecraft） | 画面像，但"游戏规则"不保证一致 |

→ 样片是精选的。要评价能力，需要系统地统计失败率。

---

## 五、官方承认的局限

报告 Discussion 一节：
1. 不能准确模拟很多基本交互的物理，例如**玻璃破碎**
2. 吃东西等交互**不一定产生正确的物体状态变化**
3. 长视频中的**不连贯**，以及物体**凭空出现**

发布页另外列出：复杂场景的物理、具体的因果（咬了饼干没有咬痕）、左右等空间细节、随时间展开的精确描述（如指定的相机轨迹）都可能出错。

→ 报告标题叫 "world simulators"，但报告自己的局限说明它**还不是**可靠的世界模拟器。

---

## 六、没有公开的数字

参数量、数据量、训练算力、训练成本**全部未公开**。网上流传的"3B–10B 参数""上千 PB 数据""1–2 万张 H100""5000 万–2 亿美元"都是推测，没有可靠来源，**不要引用**。

可以参考的公开数据点（来自其他模型）：
- Movie Gen：30B 视频模型，技术报告完整公开了配方
- Open-Sora 2.0：声称 11B 模型单次训练约 20 万美元（224 张 H200），不含数据与前期实验

---

## 七、为什么不开源 / 不发论文

可能的原因（推测）：
- 训练数据的版权与隐私风险
- 商业竞争（产品化为 ChatGPT 订阅和 Sora app）
- 安全考虑（深度伪造）

学术界因此只能通过**开源模型的技术报告**补全细节（CogVideoX、Movie Gen、HunyuanVideo、Wan、Open-Sora）。

---

## 八、之后的发展

| 模型 | 团队 | 时间 | 开源 | 备注 |
|------|-----|------|-----|------|
| Open-Sora 1.x | HPC-AI | 2024/3 起 | ✓ | 早期开源复现 |
| CogVideoX | 智谱 | 2024/8 | ✓ | 3D 因果 VAE + 全 3D attention |
| Movie Gen | Meta | 2024/10 | ✗（报告详细） | 30B，Flow Matching，含音频模型 |
| HunyuanVideo | 腾讯 | 2024/12 | ✓ | 13B |
| Veo 2 | Google | 2024/12 | ✗ | |
| Sora（上线） | OpenAI | 2024/12 | ✗ | 最长 20 秒、最高 1080p |
| Wan 2.1 / 2.2 | 阿里 | 2025/2、2025/7 | ✓ | 2.2 用高噪声/低噪声两个专家的 MoE |
| Open-Sora 2.0 | HPC-AI | 2025/3 | ✓ | 11B，约 20 万美元 |
| Veo 3 | Google | 2025/5 | ✗ | 同步生成音频 |
| Sora 2 | OpenAI | 2025/9 | ✗ | 同步生成音频，物理改进 |

—— Sora 很快不再是唯一的 SOTA，但它的路线成了标准。

---

## 九、与 World Model 的关系

OpenAI 用 "world simulators" 做标题，暗示具身意义。但 Sora **不是** world model：
- 无 action 输入
- 无显式 state 表示
- 长 horizon 不稳定
- 物理和因果不可靠

Sora 是视频生成 + **隐式**的世界统计知识，没有 agent 接口。加上 action 之后会怎样，见 L16（GAIA、Genie、GameNGen、Cosmos）。

---

## 十、常被误读

### 1. "Sora 的参数量是 X B"
**未公开**。任何具体数字都是猜测。

### 2. "Sora 训练用了 GPT-4？"
报告说推理时用 **GPT** 扩写 prompt；训练数据的 caption 来自一个专门训练的**高描述性 captioner**（DALL·E 3 的做法）。captioner 用的是什么模型没有说明。

### 3. "Sora 能做 robotics control？"
**不能直接做**。没有 action 接口。但"视频生成预训练 → 机器人策略"是一条真实的研究路线（UniPi、GR-2，见 L15 §9.3、L17）。

### 4. "Sora 一定用了窗口 / 稀疏 attention"
**未公开**。开源模型的经验是：全 3D attention 可以训练（FlashAttention），稀疏化主要用于推理加速（derive_10 §2.3、§5）。

---

## 十一、思考题

1. 如果你要复现 Sora，你最缺什么？（提示：不是算法）
2. 列出 Sora 在物理理解上的 3 个失败模式，并设计 prompt 定量测试
3. Sora + action 条件 = world model？需要哪些改动、什么数据？
4. 比较 Sora 技术报告与 Movie Gen 技术报告的信息量，列出 5 个后者有、前者没有的细节
5. 报告说"原生宽高比训练的构图更好"。为什么正方形裁剪会伤害构图？

---

## 十二、参考与延伸阅读

OpenAI 官方：
- *Video generation models as world simulators* (2024)
- *Sora 2 System Card* (2025)

开源对照（按推荐顺序）：
- Polyak et al., *Movie Gen* (Meta, 2024) —— 最详细的大模型配方
- Yang et al., *CogVideoX* (2024)
- Kong et al., *HunyuanVideo* (2024)
- Wan Team, *Wan* (2025)
- Peng et al., *Open-Sora 2.0* (2025)

---

> **特别建议**：读完这份报告，**立即对照 Movie Gen 或 CogVideoX 的技术报告**——它们把 Sora 没说的细节都写了。
