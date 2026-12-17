---
title: 笔记目录
aside: false
editLink: false
lastUpdated: false
---

<script setup>
import { data } from './recent.data'
</script>

# 笔记目录

这里是我的学习笔记，按主题分类整理，持续更新中。

## 模型架构

- [Qwen4-35B-A3B 架构解析](/notes/model/qwen4)

## 算子设计

### CUDA

- [reduction 算子优化](/notes/operator/cuda/reduction)
- [softmax 算子优化](/notes/operator/cuda/softmax)

### CANN

- [Ascend C 编程范式与完整流程](/notes/operator/cann/AscendC)

## 量化

### 工具

- [AMCT 量化工具实践记录](/notes/quant/tools/amct)

## vllm-omni

### PR思路学习

- [MiniMax-H3 的 MXFP8 量化与 SwiGLU 融合优化——PR#7988](/notes/vllm-omni/PR思路学习/minimax-h3-mxfp8-pr-7988)

## verl-omni

### PR思路学习

- [如何为 verl-omni 增加 DGPO 算法](/notes/verl-omni/PR思路学习/verl-omni-dgpo-pr-733)

## paper read

## profiling

- [计算性能分析](/notes/profiling/compute-performance-analysis)

## 踩坑记录

### 量化

- [量化校准数据集怎么影响模型计算的](/notes/troubleshooting/quant/multimodal-quantization-calibration)

## 最近更新

<PostList :posts="data" compact />
