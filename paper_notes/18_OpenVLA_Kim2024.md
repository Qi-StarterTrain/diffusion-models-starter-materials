# 论文导读 18: OpenVLA (Kim et al., 2024)

**标题**：OpenVLA: An Open-Source Vision-Language-Action Model
**作者**：Moo Jin Kim et al. (Stanford, UC Berkeley, Google DeepMind)
**核心地位**：⭐⭐⭐⭐⭐ 开源 VLA 标杆，工业研究起点

---

## 一、为什么必读

- 2024 年最有影响力的开源 VLA，后续大量工作以它为基线
- 全开放：weights + code + 训练数据混合 + recipe
- 以 7B 击败 55B 的 RT-2-X（闭源）
- 把"离散动作 token + VLM"路线讲得最清楚的一篇；它暴露的短板（精细控制、推理速度）也正是 π0、OpenVLA-OFT 要解决的问题

---

## 二、阅读路线图

| 章节 | 优先级 |
|------|--------|
| §1 Intro | ✅ |
| §2 Related Work | 跳过 |
| **§3 The OpenVLA Model** | 🔴 核心（架构、动作 token 化、训练数据、关键设计决策） |
| **§4 Experiments** | 🔴 必看（直接评测、微调到新机器人） |
| §5 Parameter-efficient fine-tuning & quantization | 🔴 必看（LoRA、量化推理） |
| Appendix | ✅（数据混合比例、超参） |

---

## 三、模型架构

```
Image (单个第三人称相机，224×224)
   ↓ DINOv2 + SigLIP (双视觉 encoder，同一 patch 的特征按通道拼接)
   ↓ MLP projector
Visual tokens (256 个 patch)
   ↓
   ┌─ + Language tokens ─┐
   ↓                      ↓
Llama 2 7B (decoder only)
   ↓
Action tokens (7 dims × 256 bins = 7 tokens)
   ↓ De-tokenize
End-effector delta pose (xyz + rpy + gripper)
```

**关键设计**：
- **双视觉 encoder**（DINOv2 + SigLIP）：互补的视觉特征
- **Llama 2 7B 作为 backbone**：基于 Prismatic VLM，复用 LLM 和 VLM 预训练
- **Action 作为离散 token**：与 text 同等级处理

---

## 四、Action Tokenization

把 7 维 continuous action 离散化：
- 每维在训练数据的 1%–99% 分位数之间**均匀**切 256 个 bin（用分位数而不是 min/max，避免离群值把 bin 拉得太宽）
- 共 7 个 tokens 表示一个 action
- Llama 的 tokenizer 只预留了 100 个特殊 token，不够用，所以**覆盖词表里最少使用的 256 个 token**

**为什么离散**：让 action 直接进入 LLM 的 token vocabulary，无需 separate head，训练就是标准的 next-token 交叉熵。

—— 与 RT-2 同思路。

---

## 五、训练

### 5.1 数据

从 **Open X-Embodiment** 中精选的约 97 万条轨迹：
- 只保留有第三人称相机、单臂末端执行器控制的数据集
- 按数据集多样性、质量调整混合权重
- 统一成 7 维末端执行器动作

### 5.2 训练 recipe

- 64 张 A100，约 14 天
- 固定学习率 2e-5，训练 27 个 epoch（远多于 LLM/VLM 训练的典型 1–2 个 epoch，作者发现动作 token 准确率要训到 95% 以上效果才好）
- **视觉编码器也一起微调**：与 VLM 训练常见的"冻结视觉编码器"相反，作者发现这对机器人控制所需的细粒度空间信息很重要

---

## 六、性能（与 RT-2-X 比较）

**直接评测**（不微调）：在 WidowX（BridgeData V2）和 Google 机器人上的 29 个任务、多种泛化维度（视觉、运动、物理、语义）上，OpenVLA 比 55B 的 RT-2-X **绝对成功率高 16.5%**，参数量少 7 倍。RT-2-X 在语义泛化（需要 web 知识）上仍略有优势。

**微调到仿真基准 LIBERO**（每个 suite 用其示教数据微调；不是 zero-shot）：

| Model | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-Long |
|-------|----------------|---------------|-------------|-------------|
| Diffusion Policy（从零训） | 78.3 | **92.5** | 68.3 | 50.5 |
| Octo（微调） | 78.9 | 85.7 | **84.6** | 51.1 |
| **OpenVLA（微调）** | **84.7** | 88.4 | 79.2 | **53.7** |

→ 平均最好，但并非每个 suite 都赢。RT-2-X 是闭源的，没有在 LIBERO 上评测。

---

## 七、LoRA Fine-tune（§5 必看）

OpenVLA 的杀手锏：**用少量数据 + LoRA 适配新 robot**。

### 7.1 设置
- LoRA 作用于**所有线性层**
- Rank 32
- 可训练参数约 1.4%（约 1 亿，vs 7B base），单张 A100 可训

### 7.2 结果

- LoRA 与全参数微调成功率相当，算力和显存大幅降低
- 微调到新机器人（Franka，每个任务 10–150 条示教）：在**多指令、需要语言理解**的任务上，微调后的 OpenVLA 明显优于从零训练的 Diffusion Policy；在**单指令、高灵巧度**的任务上，Diffusion Policy 更好

→ **VLA 的实用化路径**：base VLA 一次训练，每 robot/task 用 LoRA 适配。

---

## 八、Inference 速度

OpenVLA 在 RTX 4090 上 bf16 约 6 Hz：
- 4-bit 量化：成功率基本不降、显存减半，但**不提速**（int8 反而更慢）
- 每个控制步要自回归生成 7 个 token，且一次只输出一步动作——远不够做 50Hz 级别的灵巧控制

→ 后续 **OpenVLA-OFT**（Kim et al., 2025）：并行解码 + action chunk + 连续动作（L1 回归），吞吐量提升几十倍，LIBERO 平均成功率约 97%。说明瓶颈在"逐 token 自回归"这种动作表示上，而不在 VLM 骨架。

---

## 九、常被误读

### 1. "OpenVLA 比 RT-2 强？"
**在论文的直接评测中是的**（对比 RT-2-X 55B）。RT-2 在需要 web 语义知识的任务上仍有优势；OpenVLA 的价值在于以小得多的规模、完全开源达到了这个水平。

### 2. "OpenVLA = LLM with action head?"
**不完全是**。它没有单独的 action head，动作就是 LLM 输出的普通 token：从 Prismatic VLM（Llama 2 + DINOv2/SigLIP）初始化，**所有参数（包括视觉编码器）一起微调**来预测动作 token。

### 3. "OpenVLA 能 zero-shot generalization 到任意 robot?"
**否**。Zero-shot 限于训练集见过的 embodiment / camera viewpoint。新 robot 还是要 LoRA fine-tune。

---

## 十、与 Pi-0 / RDT 对比

| | OpenVLA | π0 | RDT-1B |
|---|---------|------|--------|
| Params | 7B | 3.3B（3B VLM + 0.3B 动作专家） | 1.2B |
| Action 生成 | 离散 token（自回归） | Flow matching（50 步 chunk） | 扩散（DiT，chunk） |
| 骨架 | Llama 2 + DINOv2/SigLIP | PaliGemma | SigLIP + T5-XXL 编码器 + DiT |
| 开源 | 全部 | 代码 + 权重（openpi，2025/2） | 全部 |
| 控制频率 | 约 6 Hz（单步） | 最高 50 Hz（chunk） | chunk 执行 |
| 强项 | 语言理解、易于微调 | 灵巧、高频、长时程任务 | 双臂协作 |

---

## 十一、思考题

1. 为什么 OpenVLA 用 token-based action 而 Pi-0 用 FM？哪种更适合什么场景？
2. LoRA 在 VLA 上的 rank 选择是否与 LLM 不同？做实验
3. OpenVLA + LCM-LoRA 风格的 distillation 可行吗？设计方案
4. 思考：把 OpenVLA backbone 换成中文 VLM（如 Qwen-VL 系列），数据用 AgiBot World，能做出"中文 VLA"吗？需要改动动作 token 化的哪些部分？
5. 读 OpenVLA-OFT，列出它做的每一项改动分别解决了 OpenVLA 的哪个问题

---

## 十二、引用

```
@article{kim2024openvla,
  title={OpenVLA: An Open-Source Vision-Language-Action Model},
  author={Kim, Moo Jin and others},
  year={2024}
}
```

GitHub: https://github.com/openvla/openvla
