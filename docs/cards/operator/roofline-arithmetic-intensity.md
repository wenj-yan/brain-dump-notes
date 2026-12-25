---
title: Roofline 算术强度速判（示例）
date: 2026-12-25
tags: [Roofline, 性能分析]
---

算术强度（Arithmetic Intensity）衡量每搬运 1 Byte 显存数据能完成多少次浮点运算：

$$
I = \frac{\text{FLOPs}}{\text{Bytes}}
$$

- **拐点（Ridge Point）**：$I_{\text{ridge}} = \dfrac{\text{峰值算力}}{\text{峰值显存带宽}}$
- 当 $I < I_{\text{ridge}}$ 时为 **Memory-bound**，优先做算子融合（减少访存）与量化（压缩带宽）。
- 当 $I > I_{\text{ridge}}$ 时为 **Compute-bound**，优先提高 Tensor Core 利用率与分块 tiling 效率。
