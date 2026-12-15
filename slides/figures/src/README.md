# 讲义配图的生成脚本

| 脚本 | 生成的图 | 用到的讲义 |
|------|---------|-----------|
| `make_l14.py` | `L14_video_latent_tokens.png`、`L14_attention_cost_noise_shift.png` | L14 §3.3、§4.4 |
| `make_l16.py` | `L16_rollout_drift.png`（含 toy 漂移实验，CPU 约 1 分钟） | L16 §6.6 |
| `make_l17.py` | `L17_multimodal_actions.png`（含回归 vs Flow Matching 的 toy 训练）、`L17_pi0_architecture_mask.png` | L17 §3、§7.1 |

依赖：`numpy`、`torch`、`matplotlib`，中文字体用文泉驿正黑（WenQuanYi Zen Hei），可在 `figstyle.py` 里换成本机已有的字体。

```bash
python slides/figures/src/make_l16.py
```

输出直接写到 `slides/figures/`。
