---
title: 分块并行GDN算子的严格数学原理与TileLang 工程实现
author: wenj-yan
---

# 分块并行GDN算子的严格数学原理与TileLang 工程实现

这个算子是大模型线性注意力变体 **Gated DeltaNet（GDN）** 在 **Prefill（预填充）阶段** 的融合算子实现。为了详细解释这个算子，本文严格按照**从顶层数学原理 → 硬件架构与编程模型 → 并行切分策略 → 核内 5 阶段同步流水 → Python 宿主层工程封装**的顺序，逐层拆解。

## 一、算法原理

为什么需要“分块 + WY 变换”？

我看的很多资料把“分块并行”和“WY 变换”一句话带过，其实它的数学本质非常直观：**把原本必须一步步串行算的递推公式，通过解一个下三角线性方程组，打包成 8 个大矩阵乘法（GEMM）。**

### 1.1 GDN原本是怎么算的

在传统 Softmax Attention 中，每个新 Token 都要和历史所有 Token 的 K, V 做点积，KV Cache 随长度线性增长。

而在 **Gated DeltaNet（GDN）** 中，历史记忆被压缩进一个固定大小的二维矩阵 **状态 S<sub>t</sub> ∈ ℝ<sup>d<sub>k</sub> × d<sub>v</sub></sup>** 中。这个概念在我之前的笔记中也反复强调过了，可以把 S<sub>t</sub> 想象成一本“键值联想笔记本”：输入一个键 k，查表 k<sup>T</sup>S 就能读出对应的值 v。

每来一个新 Token t（带有 q<sub>t</sub>, k<sub>t</sub>, v<sub>t</sub>，衰减门控对数 g<sub>t</sub> ≤ 0，学习率/写入强度 β<sub>t</sub>），GDN 只做三步非常符合直觉的操作（这就是 **Delta Rule**）：

1. **遗忘（Decay）**：把旧笔记整体按比例 e<sup>g<sub>t</sub></sup> ∈ (0, 1] 变淡，得到 S<sub>decayed</sub> = e<sup>g<sub>t</sub></sup>S<sub>t−1</sub>。

2. **纠错写入（Delta Update）**：

   - 先拿当前的键 k<sub>t</sub> 去查一下旧笔记，看看笔记里现在存的值是什么：v̂<sub>t</sub><sup>T</sup> = k<sub>t</sub><sup>T</sup>S<sub>decayed</sub>。

   - 计算“真实值 v<sub>t</sub>”和“笔记旧值 v̂<sub>t</sub>”的**差值（Delta / 误差）**：v<sub>t</sub><sup>T</sup> − k<sub>t</sub><sup>T</sup>S<sub>decayed</sub>。

   - 按步长 β<sub>t</sub> 把这个差值写回笔记：

     S<sub>t</sub> = e<sup>g<sub>t</sub></sup>S<sub>t−1</sub> + β<sub>t</sub>k<sub>t</sub>(v<sub>t</sub><sup>T</sup> − k<sub>t</sub><sup>T</sup>(e<sup>g<sub>t</sub></sup>S<sub>t−1</sub>))

3. **查询输出（Query）**：用 q<sub>t</sub> 去查更新后的笔记，得到当前 Token 的输出：

   o<sub>t</sub><sup>T</sup> = q<sub>t</sub><sup>T</sup>S<sub>t</sub>

#### 串行递推伪代码

```python
# 输入: Q, K [T, H, Dk], V [T, H, Dv], g [T, H], beta [T, H], 初始状态 S [H, Dk, Dv]
for t in range(T):                                    # 必须严格按时间串行！
    S_decayed = exp(g[t]) * S                         # 1. 旧记忆衰减
    v_pred    = K[t]^T @ S_decayed                    # 2. 用当前 k 查旧记忆 (向量×矩阵)
    v_delta   = beta[t] * (V[t] - v_pred)             # 3. 计算纠错量 (Delta)
    S         = S_decayed + outer(K[t], v_delta)      # 4. 写回记忆 (向量外积)
    O[t]      = Q[t]^T @ S                            # 5. 查询输出
```

#### 为什么在 Prefill 阶段绝不能直接跑这段串行代码？

假设输入序列长度 T = 2048：

- **数据强依赖**：算 S<sub>t</sub> 必须等 S<sub>t−1</sub> 算完，2048 步只能排队执行，无法并行。
- **算力严重浪费**：每步都是“向量 × 矩阵”，搬运整个 S 矩阵的显存带宽开销极大，但计算量极小（Arithmetic Intensity 极低）。昇腾 NPU 上最猛的矩阵引擎 **Cube 核** 几乎完全闲置！

### 1.2 如何改写成矩阵乘法？

我们把长序列切成若干个长度为 C = 64 的块（Chunk）。**块与块之间**依然串行传递状态 S，但在**单个 Chunk（下标 0, 1, …, 63）内部**，我们把递推公式彻底展开！

#### 第一步：定义一个关键中间变量 v<sub>new, i</sub>

回顾上面的第 3 步和第 4 步，把每一步实际写入状态矩阵的“纠错向量”记作 v<sub>new, i</sub>：

v<sub>new, i</sub><sup>T</sup> ≜ β<sub>i</sub>(v<sub>i</sub><sup>T</sup> − k<sub>i</sub><sup>T</sup>(e<sup>g<sub>i</sub></sup>S<sub>i−1</sub>))

这样状态递推式就变得极其干净：

S<sub>i</sub> = e<sup>g<sub>i</sub></sup>S<sub>i−1</sub> + k<sub>i</sub>v<sub>new, i</sub><sup>T</sup>

#### 第二步：把 S<sub>i</sub> 一路展开到块入口状态 S<sub>prev</sub>

定义块内**前缀累积衰减和**：

G<sub>r</sub> = ∑<sub>s=0</sub><sup>r</sup> g<sub>s</sub>

那么从第 j 步衰减到第 i 步（i ≥ j）的累计衰减系数就是 e<sup>G<sub>i</sub> − G<sub>j</sub></sup>，从块入口 S<sub>prev</sub> 衰减到第 i 步的系数就是 e<sup>G<sub>i</sub></sup>。把 S<sub>i</sub> = e<sup>g<sub>i</sub></sup>S<sub>i−1</sub> + k<sub>i</sub>v<sub>new, i</sub><sup>T</sup> 不断往前展开，就能得到任意一步 i 的闭合公式：

S<sub>i</sub> = e<sup>G<sub>i</sub></sup>S<sub>prev</sub> + ∑<sub>j=0</sub><sup>i</sup> e<sup>G<sub>i</sub> − G<sub>j</sub></sup>k<sub>j</sub>v<sub>new, j</sub><sup>T</sup>

同理，刚衰减完、还没写入第 i 步时的状态 e<sup>g<sub>i</sub></sup>S<sub>i−1</sub> 就是（只需把求和上限改为 i−1）：

e<sup>g<sub>i</sub></sup>S<sub>i−1</sub> = e<sup>G<sub>i</sub></sup>S<sub>prev</sub> + ∑<sub>j=0</sub><sup>i−1</sup> e<sup>G<sub>i</sub> − G<sub>j</sub></sup>k<sub>j</sub>v<sub>new, j</sub><sup>T</sup>

#### 第三步：代入 v<sub>new, i</sub> 的定义，奇迹出现了！

把上面 e<sup>g<sub>i</sub></sup>S<sub>i−1</sub> 的展开式代回 v<sub>new, i</sub><sup>T</sup> = β<sub>i</sub>(v<sub>i</sub><sup>T</sup> − k<sub>i</sub><sup>T</sup>(e<sup>g<sub>i</sub></sup>S<sub>i−1</sub>)) 中：

v<sub>new, i</sub><sup>T</sup> = β<sub>i</sub>v<sub>i</sub><sup>T</sup> − β<sub>i</sub>e<sup>G<sub>i</sub></sup>k<sub>i</sub><sup>T</sup>S<sub>prev</sub> − ∑<sub>j=0</sub><sup>i−1</sup> L<sub>i,j</sub>v<sub>new, j</sub><sup>T</sup>

其中 L<sub>i,j</sub> = β<sub>i</sub>e<sup>G<sub>i</sub> − G<sub>j</sub></sup>(k<sub>i</sub><sup>T</sup>k<sub>j</sub>)。

把最右边的求和项**移到等号左边**：

v<sub>new, i</sub><sup>T</sup> + ∑<sub>j=0</sub><sup>i−1</sup> L<sub>i,j</sub>v<sub>new, j</sub><sup>T</sup> = β<sub>i</sub>v<sub>i</sub><sup>T</sup> − (β<sub>i</sub>e<sup>G<sub>i</sub></sup>k<sub>i</sub><sup>T</sup>)S<sub>prev</sub>

把 i = 0, 1, …, 63 全部堆叠成 64 行的矩阵形式！这就是大名鼎鼎的 **WY 变换 / 块内线性方程组**：

(I + L)V<sub>new</sub> = V<sub>scaled</sub> − K<sub>scaled</sub>S<sub>prev</sub>

其中 V<sub>scaled</sub> = βV，K<sub>scaled</sub> = βe<sup>G</sup>K，L ∈ ℝ<sup>64 × 64</sup> 是一个**严格下三角矩阵**（对角线和上三角全是 0）：

- 当 i &gt; j 时：L<sub>i,j</sub> = β<sub>i</sub>e<sup>G<sub>i</sub> − G<sub>j</sub></sup>(k<sub>i</sub><sup>T</sup>k<sub>j</sub>)
- 当 i ≤ j 时：L<sub>i,j</sub> = 0

#### 第四步：两边左乘 A<sub>inv</sub> = (I + L)<sup>−1</sup>，直接算出 V<sub>new</sub>

因为 I + L 是对角线全为 1 的单位下三角矩阵，它**必定可逆**！记 A<sub>inv</sub> = (I + L)<sup>−1</sup>，两边同时左乘 A<sub>inv</sub>：

V<sub>new</sub> = A<sub>inv</sub>V<sub>scaled</sub> − A<sub>inv</sub>K<sub>scaled</sub>S<sub>prev</sub> = U − WS<sub>prev</sub>

其中 U = A<sub>inv</sub>V<sub>scaled</sub>，W = A<sub>inv</sub>K<sub>scaled</sub>。

> 为什么拆成先算 U = A<sub>inv</sub>V<sub>scaled</sub> 和 W = A<sub>inv</sub>K<sub>scaled</sub>，再算 U − WS<sub>prev</sub>？
>
> 这正是 **WY 表示**（来源于 Householder 变换的紧凑表示）：W 和 U 的计算**完全不依赖历史状态 S<sub>prev</sub>**，只依赖当前块内部的 K, V, g, β！这样它们可以放进大块矩阵乘里一口气算完。

#### 第五步：拿到 V<sub>new</sub> 后，状态更新和输出也全是矩阵乘！

1. **块尾新状态 S<sub>next</sub>**（取前面闭合公式中 i = 63）：

   S<sub>next</sub> = e<sup>G<sub>63</sub></sup>S<sub>prev</sub> + ∑<sub>j=0</sub><sup>63</sup> K̃<sub>j</sub>v<sub>new, j</sub><sup>T</sup> = e<sup>G<sub>63</sub></sup>S<sub>prev</sub> + K̃<sup>T</sup>V<sub>new</sub>

   其中 K̃<sub>j</sub> = e<sup>G<sub>63</sub> − G<sub>j</sub></sup>k<sub>j</sub>。

2. **块内全部 64 个输出 O**（取 o<sub>i</sub><sup>T</sup> = q<sub>i</sub><sup>T</sup>S<sub>i</sub>）：

   o<sub>i</sub><sup>T</sup> = e<sup>G<sub>i</sub></sup>(q<sub>i</sub><sup>T</sup>S<sub>prev</sub>) + ∑<sub>j=0</sub><sup>i</sup> [A<sub>qk</sub>]<sub>i,j</sub>v<sub>new, j</sub><sup>T</sup>

   其中 [A<sub>qk</sub>]<sub>i,j</sub> = e<sup>G<sub>i</sub> − G<sub>j</sub></sup>(q<sub>i</sub><sup>T</sup>k<sub>j</sub>)。

   写成矩阵形式就是：

   O = e<sup>G</sup> ⊙ (QS<sub>prev</sub>) + A<sub>qk</sub>V<sub>new</sub>

   其中 A<sub>qk</sub> 是带因果下三角掩码（i ≥ j）和衰减权重的 QK<sup>T</sup>。

### 1.3 单 Chunk 完整数学计算依赖图

对照上面的公式，源码里一共执行了 **8 个矩阵乘法（GEMM）**

```mermaid
flowchart TD
    %% 输入节点
    Q["Q [64, Dk]"]
    K["K [64, Dk]"]
    V["V [64, Dv]"]
    GB["Decay g, Beta [64]"]
    Sprev["S_prev [Dk, Dv]"]

    %% 预处理
    GB --> G["累积和 G & exp(G)"]
    K --> Ksc["K_scaled = beta * exp(G) * K"]
    G --> Ksc
    V --> Vsc["V_scaled = beta * V"]
    GB --> Vsc

    %% GEMM 1
    K --> G1["GEMM 1: K @ K^T [64, 64]"]
    G1 --> Lmat["严格下三角掩码 + 衰减 -> L"]
    G --> Lmat
    Lmat --> Ainv["前向代换求逆 -> A_inv = (I+L)^-1"]

    %% GEMM 2 & 3
    Ainv --> G2["GEMM 2: W = A_inv @ K_scaled"]
    Ksc --> G2
    Ainv --> G3["GEMM 3: U = A_inv @ V_scaled"]
    Vsc --> G3

    %% GEMM 4, 5, 6
    G2 --> G4["GEMM 4: W @ S_prev"]
    Sprev --> G4
    Q --> G5["GEMM 5: Q @ S_prev"]
    Sprev --> G5
    Q --> G6["GEMM 6: Q @ K^T"]
    K --> G6

    %% V_new 与 A_qk 与 K_tilde
    G3 --> Vnew["V_new = U - W @ S_prev"]
    G4 --> Vnew
    G6 --> Aqk["下三角掩码 + 衰减 -> A_qk"]
    G --> Aqk
    K --> Ktilde["K_tilde = exp(G_63 - G) * K"]
    G --> Ktilde

    %% GEMM 7 & 8
    Ktilde --> G7["GEMM 7: dS = K_tilde^T @ V_new"]
    Vnew --> G7
    Aqk --> G8["GEMM 8: Intra = A_qk @ V_new"]
    Vnew --> G8

    %% 最终合并
    Sprev --> Snext["S_next = exp(G_63) * S_prev + dS"]
    G7 --> Snext
    G5 --> Out["Output = exp(G) * (Q @ S_prev) + Intra"]
    G8 --> Out
```

## 二、硬件设计与tilelang核心原语

看懂了数学，接下来必须理解**硬件**。写 GPU（CUDA/Triton）算子时，一个核心既能做矩阵乘也能做逐元素 `exp`；但**华为昇腾 NPU 是异构核分离架构（1C2V）**，这是理解这份 TileLang 代码一切“奇怪写法”的钥匙。

### 2.1 达芬奇 1C2V 架构与四级存储金字塔

在昇腾 910B 等芯片上，计算单元被拆分为两种性格迥异的专用核，通常以 **1 个 Cube 核配 2 个 Vector 核（简称 1C2V）** 绑定成一个逻辑计算块（对应 TileLang 的一个 `cid`）：

- **Cube 核（矩阵核，`T.Scope("C")`）**：

  - **特长**：只干一件事——超大吞吐量的矩阵乘法 `T.gemm_v0`。
  - **短板**：不会做 `exp`、加减乘除、条件判断（`if_then_else`）、规约求和。
  - **专属片上内存**：`L1`（放矩阵乘输入）和 `L0A / L0B / L0C`（矩阵乘计算与累加寄存器缓存）。

- **Vector 核（向量核，`T.Scope("V")`，编号 `vid = 0` 和 `vid = 1`）**：

  - **特长**：所有逐元素运算（`exp`、乘、减、掩码）、行规约（`reduce_sum`）、循环控制。
  - **短板**：做大矩阵乘极慢。
  - **专属片上内存**：`UB`（Unified Buffer，统一缓存）。

- **最关键的硬件限制**：

  > **Cube 核的 L1/L0C 与 Vector 核的 UB 在物理上是隔离的，不能直接互相拷贝！**
  >
  > 当 Cube 算完一个矩阵要交给 Vector，或者 Vector 算完中间结果要交给 Cube，双方**必须借道全局显存 GM（HBM，实际经常命中片上 L2 Cache）**，并配合硬件旗标（Cross Flag）发信号通知对方“我写完了，你可以读了”。

```mermaid
flowchart LR
    subgraph GM["全局显存 GM (HBM / L2 Cache)"]
        InOut["输入输出 Tensor<br/>Query / Key / Value / Decay / Beta / State / Output"]
        WS["跨核中转 Workspace<br/>Matrices[4] / TokenV[4] / TokenK[2] / StateWs[2]"]
    end

    subgraph CubeCore["Cube 核: T.Scope('C') (每 cid 有 1 个)"]
        L1["L1 Buffer<br/>q_l1, k_l1, a_l1, v_l1, state_l1"]
        L0["L0A / L0B -> Cube 矩阵引擎 -> L0C<br/>kk_l0, w_l0, out_l0, ds_l0"]
        L1 -->|"MTE1 搬运"| L0
    end

    subgraph VecGroup["2 个 Vector 核: T.Scope('V') (每 cid 有 vid=0, 1)"]
        V0["Vector 0 (vid=0)<br/>UB: 前 32 行 Token<br/>UB: state_ub 上半块<br/>UB: 独揽 64x64 矩阵求逆/掩码"]
        V1["Vector 1 (vid=1)<br/>UB: 后 32 行 Token<br/>UB: state_ub 下半块"]
    end

    %% 数据流向
    InOut -->|"MTE2 读入"| L1
    WS <-->|"MTE2读 / Fixpipe写"| L1
    L0 -->|"Fixpipe 写出 + set_cross_flag('FIX', id)"| WS

    InOut <-->|"MTE2读 / MTE3写"| V0
    InOut <-->|"MTE2读 / MTE3写"| V1
    WS <-->|"MTE2读 / MTE3写 + set_cross_flag('MTE3', id)"| V0
    WS <-->|"MTE2读 / MTE3写 + set_cross_flag('MTE3', id)"| V1
```

### 2.2 本算子用到的 TileLang 核心原语速查表

| **代码里的 TileLang 写法**                          | **底层含义**      | **解释**                                                     |
| --------------------------------------------------- | ----------------- | ------------------------------------------------------------ |
| `tokens = T.symbolic("tokens")`                     | 符号维度          | 告诉编译器 `tokens` 在运行时才确定，编译一次 `.so` 就能跑任意句子长度 |
| `with T.Kernel(blocks, is_npu=True) as (cid, vid):` | 启动昇腾核网格    | 申请 `blocks` 个 1C2V 计算组；`cid` 是组号（0 到 blocks-1），`vid` 是组内 Vector 核号（0 或 1） |
| `with T.Scope("C"):` / `with T.Scope("V"):`         | 异构核作用域      | 同一份代码里，“C” 块只编译给 Cube 核执行，“V” 块只编译给 Vector 核执行，两者**同时异步跑** |
| `T.alloc_L1 / alloc_L0C / alloc_ub`                 | 片上内存申请      | 在硬件 SRAM 上划出固定大小的临时数组（容量有限，必须精打细算） |
| `T.copy(src, dst)`                                  | 硬件 DMA 搬运     | 触发对应通道搬运数据（GM→L1 用 MTE2，L0C→GM 用 Fixpipe，UB→GM 用 MTE3） |
| `T.gemm_v0(A, B, C, ..., kL0Size=...)`              | Cube 矩阵乘       | 在 Cube 核上算 C = A × B；`init=True` 表示覆盖写入不累加旧值；`kL0Size` 控制 L0A/L0B 切块大小 |
| `for i, j in T.Parallel(M, N):`                     | 向量化并行循环    | 告诉编译器这个循环没有前后依赖，自动生成昇腾 Vector 向量指令整块并行算 |
| `for r in T.serial(N):`                             | 严格串行循环      | 有前后依赖（如累加前缀和、逐行求逆），必须按顺序一步步执行   |
| `T.set_cross_flag("FIX", 4)`                        | Cube 发同步信号   | Cube 通知 Vector：“我通过 Fixpipe 往 GM 写完数据了，4 号灯亮！” |
| `T.set_cross_flag("MTE3", 0)`                       | Vector 发同步信号 | Vector 通知 Cube：“我通过 MTE3 往 GM 写完数据了，0 号灯亮！” |
| `T.wait_cross_flag(id)`                             | 跨核阻塞等待      | 停下来等对方把对应的 `id` 号灯点亮，确保不会读到写了一半的脏数据 |

## 三、 并行切分（Tiling）与内存布局设计

理解一个高性能算子，最核心的是看清两件事：**任务怎么切给多核？以及数据怎么塞进有限的片上内存？**

### 3.1 任务切分：为什么只切 `head` 和 `v_dim`，不切 `tokens`？

看代码中 `T.Kernel` 的切分公式：

```python
block_v = 64 if v_dim % 64 == 0 else 32
value_blocks = v_dim // block_v
blocks = num_heads * value_blocks

# 在 Kernel 内部解码当前核负责的区域：
head     = cid // value_blocks           # 负责第几个注意力头
v_offset = (cid % value_blocks) * block_v # 负责 Value 维度的哪一段列 [v_offset : v_offset + block_v]
```

- **按 `num_heads` 切**：不同注意力头之间完全独立，天然并行。
- **按 `v_dim` 切成 `block_v`（64 或 32）**：
  - 观察 GDN 公式，状态矩阵 S ∈ ℝ<sup>d<sub>k</sub> × d<sub>v</sub></sup> 的每一列（对应 d<sub>v</sub> 的不同维度）在计算中彼此完全独立
  - 把 d<sub>v</sub> 切细后，一方面增加了总 `blocks` 数量以喂饱昇腾的多颗核心，另一方面把 `state_ub` 和 `out_l0` 的体积缩小，防止撑爆片上 SRAM。
- **为什么不切 `tokens`？**
  - 因为第 c 个 Chunk 的输入状态 S<sub>prev</sub> 是第 c−1 个 Chunk 的输出。所以必须让**同一个 `cid` 核串行循环完所有 Chunk**（`for ci in T.serial(T.ceildiv(tokens, chunk))`）。
  - **巨大红利**：隐藏状态 `state_ub` 在循环开始前从 GM 读入 UB 一次，整个序列算完之前**永远常驻在 UB 里**，不需要每个 Chunk 都去读写全局 `State`

### 3.2 组内分工：两个 Vector 核（`vid=0` 和 `vid=1`）怎么配合？

一个 Cube 核配了 2 个 Vector 核，如果两个 Vector 核干一样的活就浪费了一半算力。我们可以巧妙地设计三种分工模式**：

```mermaid
flowchart TD
    CID["一个 1C2V 计算组 (cid)<br/>负责 1 个 Head × 1 个 Value 块 (block_v 列)"]

    CID --> C["Cube 核<br/>独占全部 8 个矩阵乘 (GEMM)"]
    CID --> V0["Vector 0 (vid = 0)"]
    CID --> V1["Vector 1 (vid = 1)"]

    V0 --> V0T1["模式 A (按 Token 行对半切)<br/>token_offset = 0，处理行 0 ~ 31<br/>算 K_scaled, V_scaled, V_new, K_tilde, Output"]
    V1 --> V1T1["模式 A (按 Token 行对半切)<br/>token_offset = 32，处理行 32 ~ 63<br/>算 K_scaled, V_scaled, V_new, K_tilde, Output"]

    V0 --> V0T2["模式 B (按 Key 行对半切)<br/>key_offset = 0，常驻 state_ub 上半块<br/>形状: [k_dim/2, block_v]"]
    V1 --> V1T2["模式 B (按 Key 行对半切)<br/>key_offset = k_dim/2，常驻 state_ub 下半块<br/>形状: [k_dim/2, block_v]"]

    V0 --> V0T3["模式 C (if vid == 0 单核独揽)<br/>处理 64x64 矩阵求逆 A_inv 与因果掩码 A_qk<br/>原因: 矩阵求逆存在行间强依赖，单核在 UB 内闭环最快"]
```

> **细节注意**：每个 Chunk 开头，两个 Vector 核都会各自算一遍长度为 64 的 `g_ub`、`beta_ub`、`G_ub`、`exp_g_ub`。因为它们只有 64 个浮点数，各自算一遍比两个核之间通过 GM 同步要快得多

### 3.3 四个跨核中转 Workspace 的“槽位复用”地图

在 Host 端预分配了 4 个临时张量用来在 Cube 和 Vector 之间传球。为了省显存并提高 L2 Cache 命中率，可以把**相同形状、不同时间段使用的中间变量复用了同一个槽位**：

| **Workspace 张量** | **槽位索引** | **形状（单个 block）** | **阶段 1–3 存什么？**                  | **阶段 4–5 复用存什么？**                         | **生产者 → 消费者**            |
| ------------------ | ------------ | ---------------------- | -------------------------------------- | ------------------------------------------------- | ------------------------------ |
| **`Matrices`**     | `[0]`        | `[64, 64]`             | KK<sup>T</sup>                         | （不再使用）                                      | Cube → Vector 0                |
|                    | `[1]`        | `[64, 64]`             | A<sub>inv</sub> = (I+L)<sup>−1</sup>   | （不再使用）                                      | Vector 0 → Cube                |
|                    | `[2]`        | `[64, 64]`             | QK<sup>T</sup>                         | （不再使用）                                      | Cube → Vector 0                |
|                    | `[3]`        | `[64, 64]`             | （未使用）                             | 因果衰减后的 A<sub>qk</sub>                       | Vector 0 → Cube                |
| **`TokenK`**       | `[0]`        | `[64, k_dim]`          | K<sub>scaled</sub> = βe<sup>G</sup>K   | **复用覆盖**：K̃ = e<sup>G<sub>63</sub>−G</sup>K  | Vector 0/1 → Cube              |
|                    | `[1]`        | `[64, k_dim]`          | W = A<sub>inv</sub>K<sub>scaled</sub>  | （不再使用）                                      | Cube → Cube（借道 GM 倒回 L1） |
| **`TokenV`**       | `[0]`        | `[64, block_v]`        | V<sub>scaled</sub> = βV                | **复用覆盖**：V<sub>new</sub> = U − WS<sub>prev</sub> | Vector 0/1 → Cube              |
|                    | `[1]`        | `[64, block_v]`        | U = A<sub>inv</sub>V<sub>scaled</sub>  | （不再使用）                                      | Cube → Vector 0/1              |
|                    | `[2]`        | `[64, block_v]`        | WS<sub>prev</sub>                      | **复用覆盖**：A<sub>qk</sub>V<sub>new</sub>（块内输出） | Cube → Vector 0/1              |
|                    | `[3]`        | `[64, block_v]`        | QS<sub>prev</sub>（块间基础输出）      | （保留到阶段 5 合并输出）                         | Cube → Vector 0/1              |
| **`StateWs`**      | `[0]`        | `[k_dim, block_v]`     | 块入口状态 S<sub>prev</sub>            | （不再使用）                                      | Vector 0/1 → Cube              |
|                    | `[1]`        | `[k_dim, block_v]`     | （未使用）                             | 状态增量 ΔS = K̃<sup>T</sup>V<sub>new</sub>        | Cube → Vector 0/1              |

> **细心观察 `TokenK[1]`**：Cube 算出 `w_l0` 后先写到 `TokenK[1]`（GM），紧接着下一行又从 `TokenK[1]` 读进 `w_l1`（L1）。为什么不直接 `L0C -> L1`？因为昇腾硬件上 L0C 的输出通道 Fixpipe 主要是写回 GM（或特定支持路径），借道 GM（命中 L2）是最通用、最稳妥的数据格式转换方式（从 L0C 的分形累加格式转回标准行主序供下一轮 GEMM 作为左矩阵输入）。

### 3.4 硬件对齐与显存预算里的三个“魔数”

代码里藏着 3 个和昇腾硬件强相关的数字约束，如果看不明白，改参数时很容易直接编译失败或运行时崩溃：

1. **为什么 `value_heads` 和 `key_dim` 必须是 16 的倍数？**
   - 昇腾 Cube 矩阵乘的基本硬件分形块（Fractal）是 16 × 16；同时 DMA 搬运要求按字节对齐（通常 32B/64B）。FP32 每个元素占 4 字节，16 × 4B = 64B 刚好对齐。
   - 代码里有个超绝的避坑写法：想读单个标量 `Decay[t0 + r, head]` 时，**没有**直接 `T.copy` 1 个数，而是把整行 `Decay[t0 + r, 0]`（共 `num_heads` 个数，保证是 16 的倍数即 64B 对齐）搬进 `gate_row_ub`，再从 UB 里取 `gate_row_ub[head]`
2. **为什么 `l0_k_tile = min(64, k_dim)`？**
   - Cube 内部有 L0A 和 L0B 两个输入缓存，为了隐藏数据搬运延迟会开启 **Ping-Pong 双缓冲**（容量砍半）。默认配置是针对 FP16（2 字节）设 K 轴切块 128；本算子全程用 FP32（4 字节），元素体积翻倍，所以必须把 `kL0Size` 降到 `64`，否则 L0A/L0B 会直接 OOM（内存溢出）。
3. **为什么不针对最后一个不足 64 行的“尾块”重写逻辑？**
   - 假设 `tokens = 70`，第 2 个 Chunk 的有效行只有 6 行（64~69），后面 58 行越界了。
   - 代码采用“数学单位元填充法”：对越界行设 g = 0, β = 0，并且把 `k_ub`、`value_ub` 预先 `T.tile.fill(..., 0.0)` 清零。
   - 效果验证：g = 0 ⟹ e<sup>0</sup> = 1（状态不衰减），β = 0 且 K, V = 0 ⟹ ΔS = 0（状态不改变）。这样 Cube 核永远都在跑最规整、最高效的 64 × 64 矩阵乘，完全不需要为尾块写分支

## 四、 核内执行全流程：Cube 与 Vector 的 5 阶段同步流水线

这是整份代码最精彩的部分。**`T.Scope("C")` 和 `T.Scope("V")` 是同时开始执行的**，靠 5 个 Flag（顺序为 `4 → 0 → 1 → 2 → 3`）像接力赛一样把 8 个 GEMM 和向量运算严丝合缝地咬合起来。

### 4.1 跨核异步协同全景时序图

```mermaid
sequenceDiagram
    autonumber
    participant V0 as Vector 0 (vid=0)
    participant V1 as Vector 1 (vid=1)
    participant WS as GM Workspace (中转站)
    participant C as Cube 核 (矩阵引擎)

    Note over V0, V1: 循环前: 各自把初始 State 读入片上 state_ub (各管一半 key_dim)

    rect rgb(235, 245, 255)
        Note over V0, C: 【阶段一：双向并行重叠（隐藏延迟的关键！）】
        par Cube 侧开工
            C->>C: 搬入 Q, K 到 L1，执行 GEMM 1: K @ K^T
            C->>WS: 写入 Matrices[0]
            C-->>V0: set_cross_flag("FIX", 4)
            C-->>V1: (触发 Flag 4)
        and Vector 0 & 1 同时开工（不干等！）
            V0->>V0: 算 G, exp(G) — 算前32行 K_scaled, V_scaled
            V1->>V1: 算 G, exp(G) 算后32行 K_scaled, V_scaled
            V0->>WS: 写 TokenK[0]上半, TokenV[0]上半, StateWs[0]上半
            V1->>WS: 写 TokenK[0]下半, TokenV[0]下半, StateWs[0]下半
        end
    end

    rect rgb(255, 245, 235)
        Note over V0, C: 【阶段二：Vector 0 独揽 UB 内矩阵求逆】
        V0->>V0: wait_cross_flag(4)
        V0->>WS: 读 Matrices[0] (K @ K^T)
        V0->>V0: 构造严格下三角 L，前向代换求 A_inv = (I+L)^-1
        V0->>WS: 写入 Matrices[1] (A_inv)
        V0-->>C: set_cross_flag("MTE3", 0)
        V1-->>C: set_cross_flag("MTE3", 0) (V0/V1 均到达才放行 Cube)
    end

    rect rgb(235, 255, 240)
        Note over V0, C: 【阶段三：Cube 核 5 连发 GEMM 满载爆发】
        C->>C: wait_cross_flag(0)
        C->>WS: 读 Matrices[1], TokenK[0], TokenV[0], StateWs[0]
        C->>C: GEMM 2: W = A_inv @ K_scaled -> 写 TokenK[1] 并读回 w_l1
        C->>C: GEMM 3: U = A_inv @ V_scaled -> 写 TokenV[1]
        C->>C: GEMM 4: W @ S_prev -> 写 TokenV[2]
        C->>C: GEMM 5: Q @ S_prev -> 写 TokenV[3]
        C->>C: GEMM 6: Q @ K^T -> 写 Matrices[2]
        C-->>V0: set_cross_flag("FIX", 1)
        C-->>V1: (触发 Flag 1)
    end

    rect rgb(255, 240, 245)
        Note over V0, C: 【阶段四：因果掩码 + 槽位复用覆盖】
        V0->>V0: wait_cross_flag(1)
        V1->>V1: wait_cross_flag(1)
        V0->>WS: 读 Matrices[2] -> 构造因果衰减 A_qk -> 写 Matrices[3]
        V0->>WS: 读 TokenV[1,2] -> 算前32行 V_new=U-WS -> 覆盖 TokenV[0]
        V1->>WS: 读 TokenV[1,2] -> 算后32行 V_new=U-WS -> 覆盖 TokenV[0]
        V0->>WS: 读原始 Key -> 算前32行 K_tilde -> 覆盖 TokenK[0]
        V1->>WS: 读原始 Key -> 算后32行 K_tilde -> 覆盖 TokenK[0]
        V0-->>C: set_cross_flag("MTE3", 2)
        V1-->>C: set_cross_flag("MTE3", 2)
    end

    rect rgb(245, 240, 255)
        Note over V0, C: 【阶段五：最后 2 个 GEMM + 状态常驻更新 + 写出 Output】
        C->>C: wait_cross_flag(2)
        C->>WS: 读 TokenK[0](K_tilde), TokenV[0](V_new), Matrices[3](A_qk)
        C->>C: GEMM 7: dS = K_tilde^T @ V_new -> 写 StateWs[1]
        C->>C: GEMM 8: Intra = A_qk @ V_new -> 覆盖 TokenV[2]
        C-->>V0: set_cross_flag("FIX", 3)
        C-->>V1: (触发 Flag 3)
        V0->>WS: wait_cross_flag(3) 读 StateWs[1], TokenV[3,2]
        V1->>WS: wait_cross_flag(3) 读 StateWs[1], TokenV[3,2]
        V0->>V0: 片上更新 state_ub 上半块 合并并写出前32行 Output
        V1->>V1: 片上更新 state_ub 下半块 合并并写出后32行 Output
    end

    Note over V0, V1: 所有 Chunk 循环结束后: 各自把最终 state_ub 写回全局 State
```

### 4.2 逐阶段伪代码详解（特别是“UB 内向量化求逆”）

下面把核心代码翻译成极易理解的伪代码，并重点把源码中最晦涩的**阶段二：矩阵求逆**用 4 × 4 具体例子彻底掰开讲透。

#### 阶段一：并行重叠（Cube 算 KK<sup>T</sup>，Vector 备料）

```python
# === Cube 侧 ===
q_l1 = load(Query[t0 : t0+64, head, :])
k_l1 = load(Key[t0 : t0+64, head, :])
kk_l0 = gemm(k_l1, k_l1.T)                  # GEMM 1: [64, Dk] @ [Dk, 64] -> [64, 64]
store(kk_l0, Matrices[0])
signal_cube_to_vec(flag=4)                  # 通知 Vector: K @ K^T 好了！

# === Vector 侧 (与 Cube 同时执行！) ===
# 1. 读入 64 个 token 的 g 和 beta（越界自动填 0）
for r in range(64):
    if t0 + r < tokens:
        g[r]    = load_aligned_row(Decay[t0 + r])[head]
        beta[r] = load_aligned_row(Beta[t0 + r])[head]
    else:
        g[r], beta[r] = 0.0, 0.0

# 2. 串行算前缀和 G[r] = sum(g[0..r])，再向量化算 exp(G) 和 beta * exp(G)
G[0] = g[0]
for r in range(1, 64):
    G[r] = G[r - 1] + g[r]
exp_g      = vector_exp(G)
gated_beta = beta * exp_g

# 3. 两个 Vector 核各负责 32 行，准备 WY 变换输入
# vid=0: rows 0..31; vid=1: rows 32..63
k_half = zero_fill([32, Dk])
if t0 + token_offset < tokens:
    k_half = load(Key[t0 + token_offset : t0 + token_offset + 32, head, :])
store(k_half * gated_beta[token_offset : token_offset+32, None], TokenK[0, token_offset:])

v_half = zero_fill([32, block_v])
if t0 + token_offset < tokens:
    v_half = load(Value[t0 + token_offset : t0 + token_offset + 32, head, v_offset:])
store(v_half * beta[token_offset : token_offset+32, None], TokenV[0, token_offset:])

# 4. 把常驻 UB 的 state_ub（各管一半 key_dim）导出给 Cube 用
store(state_ub, StateWs[0, key_offset:])
```

#### 阶段二（重难点深挖）：如何在 UB 内用向量化前向代换求 (I + L)<sup>−1</sup>？

先看源码，第一眼绝对会看懵：

```python
# 1) 构造严格下三角矩阵 L (i > j 有效，其余为 0)
#    L[i, j] = (K @ K^T)[i, j] * beta[i] * exp(G[i] - G[j])
# 2) 紧接着一个非常神奇的循环：
for i in T.serial(2, chunk):
    T.tile.fill(red_ub, 0.0)
    for j, k in T.Parallel(chunk, chunk):
        mul_ub[j, k] = l_ub[j, k] * l_ub[i, j]
    T.reduce_sum(mul_ub, red_ub, dim=0)
    for j in T.Parallel(chunk):
        l_ub[i, j] = l_ub[i, j] - red_ub[j]
# 3) 最后翻符号、对角线置 1：
for i, j in T.Parallel(chunk, chunk):
    l_ub[i, j] = T.if_then_else(i == j, 1.0 - l_ub[i, j], 0.0 - l_ub[i, j])
```

**别慌！用数学定义 + 一个 4 × 4 的具体小矩阵手推一遍，包你秒懂。**

我们要找一个下三角矩阵 A，满足 (I + L)A = I。

把 A 写成 A = I − M（其中 M 也是严格下三角矩阵，即对角线和上三角全为 0）。代入 (I + L)(I − M) = I 展开：

I + L − M − LM = I ⟹ M = L − LM

看看矩阵乘法 LM 的第 i 行、第 k 列（其中 i &gt; k）是什么：

M<sub>i,k</sub> = L<sub>i,k</sub> − ∑<sub>j=0</sub><sup>C−1</sup> L<sub>i,j</sub>M<sub>j,k</sub>

注意因为 L 和 M 都是**严格下三角**的：

- L<sub>i,j</sub> 只有在 j &lt; i 时才非零；
- M<sub>j,k</sub> 只有在 j &gt; k 时才非零。
- 所以上面的求和其实只用到 **已经算好的前几行 M<sub>j,:</sub>（j &lt; i）**！这意味着我们可以**从上到下逐行原地更新 `l_ub`，把 L 一行一行直接变成 M**！

##### 用 4 × 4 矩阵手动走一遍代码：

初始时 `l_ub` 存着 L：

```
L = ⎡  0    0    0    0  ⎤
    ⎢ L10   0    0    0  ⎥
    ⎢ L20  L21   0    0  ⎥
    ⎣ L30  L31  L32   0  ⎦
```

- **为什么循环从 `i = 2` 开始？**

  - 第 0 行全是 0，不用算（M<sub>0,:</sub> = 0）。
  - 第 1 行只有一个元素 M<sub>1,0</sub> = L<sub>1,0</sub> − ∑L<sub>1,j</sub>M<sub>j,0</sub> = L<sub>1,0</sub> − 0 = L<sub>1,0</sub>，本来就等于 L<sub>1,0</sub>，也不用算！

- **`i = 2` 时**：

  - `mul_ub[j, k] = l_ub[i, j] * l_ub[j, k]` 把第 2 行的每个数 L<sub>2j</sub> 广播乘以第 j 行 M<sub>j,:</sub>：

    - j = 0 行乘 L<sub>20</sub>：全 0
    - j = 1 行乘 L<sub>21</sub>：[L<sub>21</sub>L<sub>10</sub>, 0, 0, 0]
    - j = 2, 3 行乘 0：全 0

  - `T.reduce_sum(mul_ub, red_ub, dim=0)` 沿列方向把 4 行加起来，得到向量 `red_ub` = [L<sub>21</sub>L<sub>10</sub>, 0, 0, 0]。

  - 更新第 2 行：`l_ub[2, :] -= red_ub`，于是第 2 行变成：

    M<sub>2,0</sub> = L<sub>2,0</sub> − L<sub>2,1</sub>L<sub>1,0</sub>,　　M<sub>2,1</sub> = L<sub>2,1</sub>

- **`i = 3` 时**：

  - 同理，`red_ub` 算出第 3 行乘以已经更新好的第 1、2 行之和：
    - `red_ub[0]` = L<sub>3,1</sub>M<sub>1,0</sub> + L<sub>3,2</sub>M<sub>2,0</sub> = L<sub>3,1</sub>L<sub>1,0</sub> + L<sub>3,2</sub>(L<sub>2,0</sub> − L<sub>2,1</sub>L<sub>1,0</sub>)
    - `red_ub[1]` = L<sub>3,2</sub>M<sub>2,1</sub> = L<sub>3,2</sub>L<sub>2,1</sub>
  - 更新第 3 行后，`l_ub` 整体已经完全变成了 M！

- **最后一步**：按 A = I − M，执行 `i == j ? 1.0 - l_ub[i, j] : 0.0 - l_ub[i, j]`（对角线原本是 0，减完变 1；下三角取负），得到精确的 A<sub>inv</sub> = (I + L)<sup>−1</sup>！

**为什么不写三层标量循环 `(i, j, k)` 而要浪费一半计算乘 0？**

在昇腾 Vector 核上，标量循环极慢，而整块 64 × 64 矩阵的向量乘加 + `reduce_sum` 可以瞬间跑满向量指令流水线！**用冗余算力换极致的向量化并行度**，是写 NPU/GPU 底层算子的核心思想。

#### 阶段三：Cube 核 5 连发 GEMM（最大化计算密度）

```python
# === Cube 侧 ===
wait_vec_to_cube(flag=0)                     # 等 A_inv, K_scaled, V_scaled, S_prev 全部就位

a_l1 = load(Matrices[1])                     # A_inv [64, 64]
ksc_l1 = load(TokenK[0])                     # K_scaled [64, Dk]
w_l0 = gemm(a_l1, ksc_l1)                    # GEMM 2: W = A_inv @ K_scaled
store(w_l0, TokenK[1])

v_l1 = load(TokenV[0])                       # V_scaled [64, block_v]
u_l0 = gemm(a_l1, v_l1)                      # GEMM 3: U = A_inv @ V_scaled
store(u_l0, TokenV[1])

w_l1 = load(TokenK[1])                       # 把刚写出的 W 搬进 L1
s_l1 = load(StateWs[0])                      # S_prev [Dk, block_v]
ws_l0 = gemm(w_l1, s_l1)                     # GEMM 4: W @ S_prev
store(ws_l0, TokenV[2])

qs_l0 = gemm(q_l1, s_l1)                     # GEMM 5: Q @ S_prev (复用阶段一留在 L1 的 q_l1!)
store(qs_l0, TokenV[3])

qk_l0 = gemm(q_l1, k_l1.T)                   # GEMM 6: Q @ K^T (复用留在 L1 的 q_l1 和 k_l1!)
store(qk_l0, Matrices[2])

signal_cube_to_vec(flag=1)                   # 一口气打包通知 Vector！
```

> **精妙细节**：注意 `q_l1` 和 `k_l1` 是阶段一加载进 L1 的，一直保留到阶段三的 GEMM 5 和 GEMM 6，**避免了重复从 GM 读取 `Query` 和 `Key`**！

#### 阶段四：因果掩码 + 算出 V<sub>new</sub> 和 K̃

```python
# === Vector 侧 ===
wait_cube_to_vec(flag=1)

# 1. 仅 vid=0: 给 Q @ K^T 加上因果下三角掩码 (i >= j) 和衰减 exp(G[i] - G[j])
if vid == 0:
    qk = load(Matrices[2])
    # 注意这里包含对角线 (i >= j)，因为 token i 可以看到自己刚写入的值
    A_qk[i, j] = qk[i, j] * exp(G[i] - G[j]) if i >= j else 0.0
    store(A_qk, Matrices[3])

# 2. 双 Vector 核分半算 V_new = U - W @ S_prev，并复用覆盖 TokenV[0]
u_half  = load(TokenV[1, token_offset:])
ws_half = load(TokenV[2, token_offset:])
v_new_half = u_half - ws_half
store(v_new_half, TokenV[0, token_offset:])  # 复用 TokenV[0]！

# 3. 双 Vector 核分半重新读入原始 Key，乘以 exp(G[63] - G[i]) 得到 K_tilde，复用覆盖 TokenK[0]
k_half = zero_fill([32, Dk])
if t0 + token_offset < tokens:
    k_half = load(Key[t0 + token_offset : t0 + token_offset + 32, head, :])
coeff = vector_exp(G[63] - G[token_offset : token_offset + 32])
store(k_half * coeff[:, None], TokenK[0, token_offset:])  # 复用 TokenK[0]！

signal_vec_to_cube(flag=2)
```

#### 阶段五：最后 2 个 GEMM + 原地状态更新与输出合并

```python
# === Cube 侧 ===
wait_vec_to_cube(flag=2)

ktilde_l1 = load(TokenK[0])                  # K_tilde [64, Dk]
vnew_l1   = load(TokenV[0])                  # V_new [64, block_v]
ds_l0 = gemm(ktilde_l1.T, vnew_l1)           # GEMM 7: transpose_A=True, 状态增量 dS [Dk, block_v]
store(ds_l0, StateWs[1])

aqk_l1 = load(Matrices[3])                   # A_qk [64, 64]
intra_l0 = gemm(aqk_l1, vnew_l1)             # GEMM 8: 块内注意力输出 [64, block_v]
store(intra_l0, TokenV[2])                   # 复用 TokenV[2]！

signal_cube_to_vec(flag=3)

# === Vector 侧 ===
wait_cube_to_vec(flag=3)

# 1. 原地更新常驻 UB 的状态（各管一半 key_dim），不写回全局 State！
ds_half = load(StateWs[1, key_offset:])
state_ub = state_ub * exp_g[63] + ds_half

# 2. 合并 块间历史输出 (exp(G) * Q@S) + 块内输出 (A_qk @ V_new)
qs_half    = load(TokenV[3, token_offset:])
intra_half = load(TokenV[2, token_offset:])
out_half   = qs_half * exp_g[token_offset : token_offset+32, None] + intra_half

if t0 + token_offset < tokens:
    store(out_half, Output[t0 + token_offset : t0 + token_offset + 32, head, v_offset:])

# === 等所有 Chunk 循环全部结束后 ===
store(state_ub, State[head, key_offset:, v_offset:])  # 整个序列只写回全局 State 一次！
```

## 五、 Python 宿主层封装与运行机制

看完了核函数内部，再回头看文件底部的 Python 调度代码，整个工程闭环就非常清晰了：

```mermaid
flowchart TD
    Call["外部调用: fused_chunk_gdn(q, k, v, decay, beta, state)"]
    Check["_fallback_reason() 校验<br/>1. 是否在 NPU 设备?<br/>2. 维度/形状是否合法?<br/>3. 是否 FP32 且 contiguous?<br/>4. _shape_error(): heads/Dk 整除 16, Dv 整除 32?"]

    Call --> Check
    Check -->|"不满足任意条件"| FB["告警 _warn_fallback()<br/>回退到 PyTorch 串行实现<br/>reference_recurrent_gdn()"]
    Check -->|"全部通过"| Cache["查询编译缓存 _chunk_kernels(heads, Dk, Dv)"]

    Cache -->|"缓存未命中"| Compile["调用 build_chunk_kernel()<br/>@tilelang.jit(target='ascendc')<br/>编译生成 chunk.so 并落盘缓存"]
    Cache -->|"缓存命中"| Alloc
    Compile --> Alloc

    Alloc["在 NPU 上预分配输出与 4 个 Workspace<br/>output, matrices, token_v, token_k, state_ws"]
    Alloc --> Launch["获取当前 NPU Stream<br/>launch(11个 tensor data_ptr, tokens, npu_stream)"]
    Launch --> Ret["返回 (output, state)<br/>注: NPU 核函数原地修改 state"]
```

几个工程设计要点：

1. **按形状缓存、对长度泛化**：`_chunk_kernels(heads, key_dim, value_dim)` 只把模型结构固定参数作为编译键，而把每次请求都在变的 `tokens` 设为运行时参数（`T.symbolic`）。推理引擎启动时可先调 `prepare_chunk_gdn(...)` 预热编译，避免首字延迟（TTFT）抖动。
2. **明确的状态语义差异**：看 `fused_chunk_gdn` 的 docstring——NPU 核函数是 **原地修改（in-place）** `state` 显存的（省了一次拷贝），而 PyTorch fallback 返回的是新张量。调用方统一接返回值 `output, state = fused_chunk_gdn(...)` 即可兼容两条路径。
3. **版本防御检查**：`build_chunk_kernel` 开头用 `hasattr(T, name)` 检查了 14 个 TileLang 原语是否存在，一旦昇腾版 TileLang 升级或环境缺失，立刻抛出 `TileLangUnavailable` 并平滑降级到 PyTorch，不会把整个推理服务搞崩。

## 六、 算子设计要点总结

1. **算法先“矩阵化”**：在 NPU 上，能转成 GEMM 扔给 Cube 核的，绝不用 Vector 核硬算；哪怕需要额外做一次 64 × 64 的小矩阵求逆，只要能把后面大维度的计算变成 8 个大 GEMM，就血赚。
2. **看清 1C2V 边界**：Cube 只做 `gemm_v0`，Vector 做所有非矩阵运算；两者靠 GM Workspace + `set_cross_flag / wait_cross_flag` 接力。
3. **跨核并行藏延迟**：像阶段一那样，在 Cube 跑第一个 GEMM 的同时让 Vector 同步准备下一阶段的素材，把双方串行等待的气泡压缩到最小。
4. **能常驻 UB 的绝不回写 GM**：`state_ub` 在两个 Vector 核的 UB 中常驻整个序列循环，大幅削减了 HBM 读写带宽压力。
5. **用数学单位元消灭尾块分支**：通过填 `0.0` 和设 `g=0, beta=0`，让不定长的最后一块变成规整的 64 × 64 计算，保持硬件满血流水。
6. **时刻敬畏硬件对齐与片上容量**：FP32 下关注 64 字节对齐（16 元素）、`kL0Size` 减半防止 L0 双缓冲溢出，以及善用 Workspace 槽位复用。
