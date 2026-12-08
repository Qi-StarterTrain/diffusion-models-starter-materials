# 论文导读 15: Consistency Models (Song et al., ICML 2023) + LCM

**标题**：Consistency Models
**作者**：Yang Song, Prafulla Dhariwal, Mark Chen, Ilya Sutskever (OpenAI)
**核心地位**：⭐⭐⭐⭐⭐ 一步生成的里程碑，工业部署核心技术

---

## 一、为什么必读

- 把扩散从几十步压到 1–2 步，且训练仍是回归式的（无判别器）
- 提出"学 ODE 流映射"的思路，后续 iCT、LCM、sCM、CTM、MeanFlow 都沿着这条线
- 注意：SDXL Turbo、SD 3 Turbo **不是**基于 CM，它们用的是对抗蒸馏（ADD / LADD）

---

## 二、阅读路线图

| 章节 | 优先级 |
|------|--------|
| §1 Intro | ✅ |
| **§2 Consistency Models** | 🔴 核心 |
| §2.1 Definition | 🔴 核心 |
| §2.2 Parameterization | 🔴 核心 |
| §2.3 Sampling | 🔴 核心 |
| **§3 Training** | 🔴 核心 |
| §3.1 CD | 🔴 核心 |
| §3.2 CT | 🔴 核心 |
| §4 Experiments | ✅ |

---

## 三、核心公式

### Consistency Function
$`f: \mathbb{R}^d \times [\epsilon, T] \to \mathbb{R}^d`$，满足：
- **Self-consistency**：$`f(x_t, t) = f(x_{t'}, t')`$ 对同一 ODE 轨迹的点
- **Boundary**：$`f(x_\epsilon, \epsilon) = x_\epsilon`$

### EDM-style Preconditioning
```math
f_\theta(x, t) = c_{\text{skip}}(t) x + c_{\text{out}}(t) F_\theta(c_{\text{in}}(t) x, c_{\text{noise}}(t))
```
```math
c_{\text{skip}}(t) = \frac{\sigma_{\text{data}}^2}{(t - \epsilon)^2 + \sigma_{\text{data}}^2}, \qquad c_{\text{out}}(t) = \frac{\sigma_{\text{data}}(t - \epsilon)}{\sqrt{\sigma_{\text{data}}^2 + t^2}}
```

$`c_{\text{skip}}(\epsilon) = 1, c_{\text{out}}(\epsilon) = 0`$，所以 $`f_\theta(x, \epsilon) = x`$ 对任意 $`\theta`$ 成立。

### CD Loss
```math
\mathcal{L}_{\text{CD}} = \mathbb{E}_n\left[d(f_\theta(x_{t_{n+1}}, t_{n+1}), f_{\theta^-}(\hat x_{t_n}, t_n))\right]
```

其中 $`\hat x_{t_n}`$ 由 teacher 从 $`t_{n+1}`$ 沿 PF-ODE 走一步得到，$`\theta^-`$ 是目标网络（student 的 EMA，不回传梯度）。

**Thm 1**：CD loss 为 0 时，$`\sup \|f_\theta - f\| = O((\Delta t)^p)`$，$`p`$ 为 teacher 求解器阶数。推导见 derive_08 §4。

### CT Loss
```math
\mathcal{L}_{\text{CT}} = \mathbb{E}_n\left[d(f_\theta(x_0 + t_{n+1} \epsilon, t_{n+1}), f_{\theta^-}(x_0 + t_n \epsilon, t_n))\right]
```

没有 teacher，用同一 $`\epsilon`$ 加到不同噪声水平。这恰好等于"用单样本 score 估计 $`-(x_t - x_0)/t^2`$ 代替 teacher，走一步 Euler"（derive_08 §5）。

---

## 四、CD vs CT 等价性

**Thm 2**：若 teacher score 精确且用 Euler 步，则 $`\mathcal{L}_{\text{CD}}^N = \mathcal{L}_{\text{CT}}^N + o(\Delta t)`$。即 $`\Delta t \to 0`$ 时两个 loss 一致；有限 $`\Delta t`$ 下 CT 有偏且方差更大。

实践：
- 原版 CD 质量明显好于原版 CT
- CT 不需要 teacher，质量上限不受 teacher 限制；改进后（iCT）反超原版 CD
- 已有扩散底模时，蒸馏（CD 或对抗蒸馏）仍是工业上的常见选择

---

## 五、实验结果

FID（越低越好）：

| 方法 | CIFAR-10 1 步 | CIFAR-10 2 步 | ImageNet 64 1 步 | ImageNet 64 2 步 |
|------|------|------|------|------|
| CD（LPIPS） | 3.55 | 2.93 | 6.20 | 4.70 |
| CT | 8.70 | 5.83 | 13.0 | 11.1 |
| iCT（后续工作，见第七节） | 2.83 | 2.46 | 4.02 | 3.20 |

参照：EDM teacher 在 CIFAR-10 上用 35 NFE 约为 2。

- 原版 CT 明显差于 CD
- CD 1 步已接近多步扩散，2 步进一步改善

---

## 六、LCM (Luo et al., 2023)

**Latent Consistency Models**：CD 应用到 SD UNet（latent space）。

关键设计：
1. **Latent 空间**：在 SD 的 VAE latent 上做 CD
2. **Guided distillation**：teacher 的 ODE 步用带 CFG 的噪声预测 $`(1 + w)\epsilon(z, c) - w\epsilon(z, \varnothing)`$，$`w`$ 随机采样并作为 student 的条件输入。蒸馏后一次前向即包含 CFG 效果
3. **Skipping-step**：相邻点相差 $`k`$ 个时间步（默认 $`k = 20`$），teacher 用 DDIM 等求解器一次跨过，收敛快得多
4. 结果：1–4 步出图

原始 LCM 是全量微调。后续技术报告 **LCM-LoRA** 用 LoRA 做蒸馏：
- 可插到同一底模的各种微调模型上 → 4 步左右出图
- 可与风格 LoRA 线性组合
- 支持 SD 1.5、SDXL 等

---

## 七、改进版：Improved CT (Song 2024)

Song & Dhariwal, *Improved Techniques for Training Consistency Models*, ICLR 2024：
- **去掉目标网络的 EMA**：$`\theta^- = \text{stopgrad}(\theta)`$
- **Pseudo-Huber loss** 替代 LPIPS（LPIPS 会让 FID 评估偏乐观，且贵）
- **$`N`$ 的指数课程**：从 10 开始倍增，到 1280 封顶
- **Log-normal 噪声采样**，偏向中等噪声
- **权重** $`\lambda(t_n) = 1 / (t_{n+1} - t_n)`$

效果：不用 teacher 的 1 步 CT 达到 CIFAR-10 FID 2.83、ImageNet 64 FID 4.02，**反超原版 CD**。

---

## 八、常被误读

### 1. "CM 是 GAN？"
**不是**。CM 无 discriminator，loss 是 self-consistency。但训完模型**一步生成**这一点像 GAN。

### 2. "CM 一定要从 teacher 蒸馏？"
**否**。CT 不需要 teacher。原版 CT 质量较差，但 iCT 之后已反超原版 CD。

### 3. "CT 的两个点在同一条 ODE 轨迹上？"
**否**。$`x_0 + t_n\epsilon`$ 与 $`x_0 + t_{n+1}\epsilon`$ 不在同一条 PF-ODE 轨迹上。CT 成立是因为单样本 score 估计无偏，在 $`\Delta t \to 0`$ 时 loss 与 CD 一致（Thm 2）。

### 4. "SDXL Turbo / SD 3 Turbo 是 consistency model？"
**否**。它们用的是对抗蒸馏（ADD / LADD），有判别器。

### 5. "LCM-LoRA 是 LoRA？"
**是**——它就是以 LoRA 形式训练和保存的蒸馏结果，可以与风格 LoRA 组合使用。

---

## 九、思考题

1. 为什么原版 CT 的 1 步 FID（8.70）显著差于 CD（3.55）？从"单样本 score 估计"的偏差和方差两方面解释
2. LCM-LoRA 为什么能 plug-and-play 到任意 SD 1.5 fine-tune？
3. 实现 multi-step CM sampling，与 1-step 对比
4. 思考：CM 能用于 Flow Matching 模型吗？怎么改？

---

## 十、引用

```
@inproceedings{song2023consistency,
  title={Consistency Models},
  author={Song, Yang and Dhariwal, Prafulla and Chen, Mark and Sutskever, Ilya},
  booktitle={ICML},
  year={2023}
}
@inproceedings{song2024improved,
  title={Improved Techniques for Training Consistency Models},
  author={Song, Yang and Dhariwal, Prafulla},
  booktitle={ICLR},
  year={2024}
}
@article{luo2023latent,
  title={Latent Consistency Models},
  author={Luo, Simian and Tan, Yiqin and Huang, Longbo and Li, Jian and Zhao, Hang},
  year={2023}
}
```
