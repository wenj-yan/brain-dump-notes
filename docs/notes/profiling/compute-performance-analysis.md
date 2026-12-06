---
title: 计算性能分析
author: wenj-yan
---

# 计算性能分析

作者 wenj-yan

目前大模型发展这么迅速，写代码已不成问题。人的核心竞争力已经从代码能力逐渐转向benchmark的能力。

在计算场景下，快速的定位计算瓶颈进行优化目前越来越重要。

所以我想要梳理一下在计算场景下怎么样进行性能分析，也就是profing。

因为我对昇腾比较熟，所以例子都是以昇腾为例，CUDA场景也是对应的。

## **常用的 Profiling 工具有哪些？**

如果是大模型推理性能优化，可以按照分析粒度将工具分为五个层级。

| 分析层级         | 昇腾 NPU                | NVIDIA GPU       | 主要用途               |
| ---------------- | ----------------------- | ---------------- | ---------------------- |
| 端到端性能测试   | Benchmark、AISBench     | vLLM Benchmark   | 吞吐量、推理延迟       |
| 系统资源监控     | npu-smi、msMonitor      | nvidia-smi、DCGM | 显存、利用率、功耗     |
| 框架级分析       | Ascend PyTorch Profiler | PyTorch Profiler | 模型执行、CPU/NPU交互  |
| 系统及任务级分析 | msprof                  | Nsight Systems   | 时间线、算子调度、通信 |
| 单算子深度分析   | msprof op、msopprof     | Nsight Compute   | 流水线、访存、计算瓶颈 |

另外，昇腾还有几个辅助分析工具：

- **MindStudio Insight**：可视化性能数据，查看 Timeline。
- **msprof-analyze**：自动分析采集后的性能数据，辅助定位性能瓶颈。
- **mstx**：在代码中主动打点，标记特定执行阶段。
- **msServiceProfiler**：针对 MindIE 推理服务的关键流程进行性能分析。

## **正常的性能分析流程是什么？**

### **Step 1：端到端性能测试（建立 Baseline）**

此时不打开任何 Profiler。

如果是大语言模型，主要关注：

| 指标            | 含义                                 |
| --------------- | ------------------------------------ |
| E2E Latency     | 端到端推理延迟                       |
| Throughput      | 整体吞吐量                           |
| TTFT            | 首 Token 延迟                        |
| TPOT            | 首 Token 之后的平均每 Token 生成时间 |
| Prefill Latency | Prefill 阶段耗时                     |
| Decode Latency  | Decode 阶段耗时                      |
| Peak Memory     | 峰值显存占用                         |
| P50 / P95 / P99 | 延迟分位数                           |

测试时控制 Batch Size、输入长度、输出长度、并发数、量化精度等变量。

这一步是为了确定：**模型究竟哪里慢，优化目标是什么。**

### **Step 2：系统资源监控**

使用：

```
npu-smi info
```

或者持续观察：

```
watch -n 1 npu-smi info
```

初步判断瓶颈方向。

| 观察到的现象             | 可能存在的问题               |
| ------------------------ | ---------------------------- |
| NPU 利用率较低           | Host 调度瓶颈、算子启动开销  |
| NPU 利用率较高但吞吐量低 | 计算或访存瓶颈               |
| 显存占用过高             | 权重、KV Cache、中间张量占用 |
| 多卡利用率不均衡         | 负载不均、通信等待           |
| NPU 利用率周期性下降     | 同步、调度、数据传输         |

这些现象可以适当提供排查方向。

### **Step 3：框架级性能分析**

如果使用 PyTorch + torch_npu，我比较推荐先使用 **Ascend PyTorch Profiler**。

它可以帮助你观察：

- PyTorch API 和模型执行过程。
- CPU 与 NPU 的执行时间线。
- Host 下发算子的开销。
- NPU 是否存在大量空闲时间。
- 算子执行与同步行为。
- 不同模型模块的耗时（需要相应标记或配置）。

相比直接使用 msprof 包裹整个程序，它的一个重要优势是可以通过 `schedule` 精确控制采集哪些 Step。

### **Step 4：msprof 性能分析**

当已经确定某个阶段存在性能问题时，再使用 msprof 进一步分析。

重点关注以下输出文件（具体文件随版本和配置变化）：

| 文件                   | 主要用途                     |
| ---------------------- | ---------------------------- |
| `op_statistic_*.csv`   | 算子类型、调用次数、累计耗时 |
| `op_summary_*.csv`     | 算子执行及硬件指标明细       |
| `task_time_*.csv`      | 任务执行与调度时间           |
| `api_statistic_*.csv`  | API 调用次数和耗时           |
| `msprof_*.json`        | 可视化时间线                 |
| `communication_*.json` | 通信相关性能分析             |

我的建议是先看 `op_statistic`，找出累计耗时较高的算子，再看 Timeline 判断是否处于关键执行路径，最后通过 `op_summary` 进一步分析。

### **Step 5：单算子深度分析**

假设已经定位到 MatMul、Attention 或某个量化算子是性能瓶颈，就可以使用 `msprof op` 进行更加深入的分析。

主要关注：

- ArithmeticUtilization：计算单元利用率。
- PipeUtilization：流水线利用率。
- Memory：内存访问情况。
- MemoryUB：Unified Buffer 相关访存指标。
- L2Cache：缓存相关指标。
- ResourceConflictRatio：资源冲突情况。