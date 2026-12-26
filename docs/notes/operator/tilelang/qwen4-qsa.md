---
title: Qwen4 QSA 解析与融合算子设计
author: wenj-yan
---

# Qwen4 QSA 解析与融合算子设计

## overview

先看懂结构再设计：

![image-20261226211947281](./assets/image-20261226211947281.png)

上图为qwen4模型的QSA结构。有一个非常巧妙的设计：它不是直接拿主 KV Cache 的 Key 去打分，而是独立挂了一个极轻量的「旁路稀疏索引器（`Qwen4SparseIndexer`）」，而且主干上还多了 **Zero-Centered QK-Norm、25% Partial RoPE、以及 Output Sigmoid Gate**。

更加具体一点的计算流：

![image-20261226213753830](./assets/image-20261226213753830.png)

**QSA 的四大组成部分（与传统 Attention 的对比）**

| 组成部分                      | 传统 Attention                                       | Qwen4 QSA 的具体做法                                         |
| ----------------------------- | ---------------------------------------------------- | ------------------------------------------------------------ |
| **1. 投影与门控**             | 只投影 `Q, K, V`                                     | `q_proj` 额外输出一份等宽的 **`Gate [16, 256]`**；同时旁路多一个极窄的 `index_qk_proj`（仅 640 维）。推理优化时 4 个 W8A8 投影合为 1 次 `QuantMatmul`。 |
| **2. QK 预处理**              | 标准 RMSNorm + 全维度 RoPE                           | ① **Zero-Centered RMSNorm**：缩放权重为 `(1 + w)`； ② **25% Partial RoPE**：`head_dim = 256`，仅前 **64 维**做旋转位置编码，后 192 维直通不旋转。 |
| **3. 旁路索引器（核心创新）** | 对全部历史 Token 逐个算 `QKᵀ`（复杂度 O(L)O(L)O(L)） | ① **4:1 块压缩**：把历史 `idx_K` 每 **4 个 Token 求均值**压成 1 个 128 维块代表（`index_blocks`）； ② **轻量多头 ReLU 打分**：用 4 个 `idx_Q` 与所有块代表点积，计算 scoreb； ③ **预算截断**：完整块数 `≤ 512` 走全量稠密；超过则 **`TopK(512)`** 只取 512 块（2048 tokens）+ 尾部未满 4 token 的残块。 |
| **4. 稀疏主注意力 + Gate**    | 读全部 KV Cache，直接进 `o_proj`                     | ① **零拷贝子页读取**：把原本 `16-token` 物理页直接 `view` 成 `4×4-token` 子页，主路径 GQA 8:1 **只读被选中的最多 ~2051 个 Token**，128K 上下文时主 KV 访存量直降 **64×**； ② **Sigmoid 门控**：注意力输出逐元素乘以 σ(Gate) 后再送 `o_proj`。 |

1. 为什么采用部分PoPE?

   **位置信息与纯语义解耦（长上下文更稳）**

   - 如果把 256 维全部做 RoPE 旋转，每个特征通道都会被强行绑定相对位置相位；到了 64K / 128K 超长上下文，高频旋转分量容易产生相位混叠和注意力衰减，反而干扰跨长距离的纯语义匹配。
   - **只旋转前 25%（64 维）** 专门负责编码「相对位置关系」，**后 75%（192 维）** 不受位置旋转干扰、纯粹负责「内容/语义匹配」（与 GPT-NeoX、DeepSeek MLA 将 `k_rope` / `k_nope` 分离是同一核心思想）。

   **省计算、省访存**

   - `cos / sin` 查表与旋转乘法量直接减少 **75%**；后 192 维做完 RMSNorm 直接写回即可，完全不触碰 `cos / sin`。

2. 4 个 Token 求均值。后面还说取 512 块（2048 tokens），这里不应该直接当512个token吗？

   关键区别在于：**「4 个 Token 求均值」只用来做目录打分（选块），绝不用来算真正的主注意力！**

   可以把它类比成「查目录 → 读正文」：

   1. **索引器（查目录）**：把历史每 4 个 Token 的轻量 `idx_K` 取平均，压成 **1 条块摘要**（128 维）。全书 128K Token 只有 32K 条摘要，扫一遍开销极低，最后挑出得分最高的 **512 个块号**。
   2. **主注意力（读正文）**：拿到这 512 个块号后，**回到主 KV Cache 取出这 512 块里全部原始、未压缩的 `K` 和 `V`**。每个块里实打实有 **4 个完整 Token**，所以送进主 GQA 注意力做 `Softmax(QKᵀ / √256) · V` 的是完整的 **512×4=2048512 \times 4 = 2048512×4=2048 个精细 Token**（再加上尾部未凑满 4 个的 0~3 个最新 Token）。

   如果直接拿压缩后的均值向量去算主注意力，会丢失精确字词、数字、代码符号等逐 Token 细节；**「粗粒度压缩选块 + 细粒度原 Token 精算」**才同时保住了精度和长上下文速度。

3. 什么是 **零拷贝子页读取**？

   先看矛盾在哪里：

   - 底层 PagedKVCache 是按 **16-token 一页**分配的，HBM 里的形状是 `[总物理页 N, 16, 2, 256]`；
   - 但 QSA 索引器选出来的块粒度是 **4-token 一块**（一个 16-token 物理页里，恰好能切出 4 个 4-token 块）。

   对比两种读法：

   - **常规做法（有拷贝 Gather）**：先在 HBM 里新申请一块 `[2048, 2, 256]` 的连续显存，把选中的 512 个 4-token 块从零散物理页里拷贝出来拼好，再送进 Attention 算子。——**多出一次整段 HBM 读 + 写和额外显存占用**。

   - **零拷贝子页读取**

     1. **内存视图零拷贝切分**同一个 `16-token`物理页里的 16 个 Token 在显存里本来就是连续摆放的，直接做一次 **`view`（不拷贝任何 1 字节数据）**

        ```
        [N 页, 16 tokens, 2, 256]  ──.view()──▶  [4N 子页, 4 tokens, 2, 256]
        ```

     2. **纯整数索引换算（仅 2 KB 页表）**假设索引器选中了逻辑块号 `19`

        - 它落在第 `19 // 4 = 4` 个逻辑页里的第 `19 % 4 = 3` 个子块；
        - 查请求的 `block_ids[4]` 得到物理页号 `10`；
        - 于是它在 `4N` 子页池里的**物理子页号**就是 `10 × 4 + 3 = 43`。

     3. **核内 DMA 直读**：把这 512 个整数子页号（仅 **2 KB**）作为 `PageTable` 传给 Kernel，Cube 核的 MTE2 硬件直接按子页号从原始 HBM KV 池搬进片上 L1 拼成 64-token Tile 计算——**全程没有任何 HBM 到 HBM 的临时 KV 拷贝**。

4. 为什么只对index_k做平均池化

   **1. 因果性与 Decode 机制硬约束：当前只有 1 个 Q，根本没法“凑 4 个平均”**

   - **Decode（逐字生成）阶段**：模型一次只生成 **1 个新 Token**（第 t 个字），后面的第 t+1,t+2,t+3个字**根本还没生成出来**，不存在 4 个 Q 给你做平均。

   - **Prefill（并行处理输入）阶段**：如果把第 t,t+1,t+2,t+3个 Token 的 Q 混在一起求平均，相当于让第 t 个 Token 在选块时**提前偷看到了未来 3 个 Token 的信息**，会直接破坏自回归模型的**因果律（Causal Mask）**，导致训练和推理行为不一致（训练时偷看未来，推理 Decode 时看不到未来）。

​	**2. 语义精度：相邻 4 个词的「查询需求（Q）」可能天差地别**

- 举个例子，连续 4 个 Token 是 `["请", "输出", "变量", "x"]`：

- 走到 `"请"` / `"输出"` 时，只需要看附近几句话的指令格式；
- 走到 `"x"` 时，需要精准跳回几万字之前去找 `x = 42` 的定义。

- **每个 Token 必须保留自己独立的 Q**，才能按自己当下的需求去挑最相关的 512 个历史块；如果把 4 个 Q 平均成一个，相当于逼着 4 个截然不同的问题共用同一份历史资料，精确检索能力（代码、数字、人名）会明显下降。
- 而历史 **K** 是已经发生过的连续文本片段（4 个相邻 Token 通常正好是一个词组或短语），压成 1 个块代表只用来**粗筛目录**，选中后主注意力仍会把这 4 个原始 Token 全部展开精算，几乎不损失精度。

​	**3. 计算与显存瓶颈只在 K，不在 Q**

- **K 是随上下文长度 LLL 线性膨胀的**：把 K 做 4:1 压缩，直接让索引器的**历史显存占压降 4 倍**、每步打分点积的计算量从 1×L1 降到 1×(L/4)；
- **Q 不进 Cache，在 Decode 阶段长度永远只有 1**，算完当下这一步就扔掉了，本来就不占显存也不是计算瓶颈，没有压缩 Q 的必要。

## QSA融合算子设计

### **为什么非写融合算子不可？**

打开实机 Profiler，看一眼单 Token Decode 的时间线，你会看到一个极具冲击力的画面：

- 底部硬件利用率条里，**85% 以上的时间都标着 `Free`**。

算力没打满，问题在于 **三个结构性浪费**：

1. **Host 派发太碎**：一次 Attention 被拆成了几十个零散小算子（投影、切分、RMSNorm、RoPE、Gather、Repeat、Mask、Softmax、Gate……），CPU 还没发完下一条指令，NPU 早就算完干等了。
2. **HBM 反复倒腾**：明明只需读选中的少量历史 KV，Eager 路径却先把分页 KV 整段 Gather 成连续张量、再把 2 个 KV 头 `repeat` 8 份成 16 份、再在 HBM 里物化完整分数矩阵。
3. **芯片只用了 1/12**：Qwen4 是 GQA 8:1（16 个 Q 头、仅 2 个 KV 头）。如果只按 KV 头并行，全片 **24 颗 AI Core 只唤醒了 2 颗**，剩下 22 颗围观。

下面按 5 个层次，从宏观到微观拆解整个设计。

```mermaid

flowchart LR
    H["hidden (T, 2048)"] --> P["CANN 原生 4合1 W8A8 QuantMatmul"]
    P -->|"PackedProj (T, 9856)"| K1["自定义 Kernel #1 (纯 Vector)\n切分 + QK RMSNorm + 25% RoPE"]
    P -->|"idx_qk (T, 640)"| IDX["旁路索引器\n4:1 均值压缩 + Top-512 选块"]
    K1 -->|"K, V (1 token)"| KVC["写 1 Token 进 PagedKVCache\n(零 Gather)"]
    K1 -->|"Q, Gate"| K2["自定义 Kernel #2 (Cube + Vector)\nPaged FlashDecoding + Sigmoid Gate"]
    IDX -->|"512 块 → 2 KB 子页表"| K2
    KVC -->|"按页直读进 L1"| K2
    K2 -->|"Output (1, 4096)"| O["o_proj"]
```

### **二维并行切分：**

**Head 维（零通信）× 序列维（Split-KV）**：Ascend 910B 有 **24 颗 AI Core（24 AIC + 48 AIV）**。面对 `16 Q Heads / 2 KV Heads`：

1. **GQA 打包（8× 带宽复用）**：不把 KV 复制 8 份。把共享同一个 KV 头的 **8 个 Q 头打包成 1 个小矩阵**喂给同一颗 Cube 核，从 HBM 读 1 份 KV 同时服务 8 个 Q 头，KV 访存量立减 8 倍。
2. **沿历史序列切 12 段（Split-KV）**：2 个 KV 头 × 12 个 Split = **24 份任务**，刚好 **100% 打满 24 颗 AI Core**。

```mermaid

flowchart TD
    KV["离散 PagedKVCache (仅 2 个独立 KV 头)"]
    KV --> G0["KV Head 0 + Q[0..7]\n切 12 段历史 (Split 0..11)"]
    KV --> G1["KV Head 1 + Q[8..15]\n切 12 段历史 (Split 0..11)"]

    G0 --> C0["AI Core C0..C11 (12 核并行)\n每核管 1 段历史 · 彼此零通信"]
    G1 --> C12["AI Core C12..C23 (12 核并行)\n与 C0..C11 读写完全隔离"]

    C0 --> L2["Stream 栅栏 + L2 汇合 (194 KB)\nPartialO [16,12,256] + 32B PartialML"]
    C12 --> L2
    L2 --> S2["Stage 2: 32 AIV 并行\nLogSumExp 归约 12 段 + 融合 Sigmoid Gate"]
```

> - **C0 和 C12 之间要通信吗？** 不要.`C0..C11` 算的是 `Q[0..7]` 与 `KV Head 0`，`C12..C23` 算的是 `Q[8..15]` 与 `KV Head 1`，两组之间是纯粹的 Head 数据并行，**零通信**。真正需要汇总的是同组内部（`C0..C11` 各自算完局部结果，交给 Stage 2 合并）。
> - **长度太短、凑不够 24 份任务怎么办？** ：
>   1. `kv_len ≤ 128`：直接走短序列专用核 `single.so`（只起 2 核，一次融合 Gate 输出，省掉 Stage 2）；
>   2. `128 < kv_len < 768`：不够分的尾核算得 `split_tiles == 0`，Cube 直接跳过循环，Vector 写出 `m = -1e30, l = 0, O = 0` 立刻退出，Stage 2 归约时权重 $\exp(-10^{30} - m_{\max}) = 0$，数学上严格零干扰。

![image-20261226224603181](./assets/image-20261226224603181.png)

### **零拷贝子页读取：**

**一套核同时通吃「稠密 16t 页」与「稀疏 4t 块」**:QSA 超过 2048 token 后，旁路索引器按 **4-token 块**选出 Top-512 块（2048 tokens），但底层 PagedKVCache 是按 **16-token 一页**存的。难道要先把选中的块在 HBM 里拷贝拼接一遍吗？

**完全不需要**因为 1 个 16-token 物理页里，16 个 Token 在内存中本来就是连续排布的：

```py
# 零拷贝元数据 view：不搬运任何 1 字节 HBM 数据

# [N 页, 16 tokens, 2, 256]  --->  [4N 子页, 4 tokens, 2, 256]

sub_k_cache = key_cache.view(-1, 4, num_kv_heads, head_dim)

sub_v_cache = value_cache.view(-1, 4, num_kv_heads, head_dim)

# 仅在 CPU/NPU 上算一张 2 KB 的整数子页表：

# 选中逻辑 4-token 块 b -> 属于逻辑页 b // 4 的第 b % 4 个子块

phys_sub_page = block_ids[b // 4] * 4 + (b % 4)
```

把这张 2 KB 的 `sub_page_table` 传给同一个 Kernel ，核内 DMA 直接按子页号把离散的 4-token 块搬进片上 L1 拼成 `64-token` Tile。**零 HBM 临时拷贝，128K 上下文的主 KV 访存量直降 64 倍。**

### **用 Tile 级思维看 FlashAttention 核心递推**

为什么 Triton 和 TileLang 写算子比传统底层语言好写？ 因为**不需要把脑力耗在标量线程号和指针偏移上**，只需要站在 **Tile（二维小矩阵块）**的高度解决三个问题：

1. 片上放多大的块？
   - `Q` 块常驻：`[16, 256]`（仅 8 KB，8 个真实 Q 头 + 8 行补齐满足 Cube 16 行对齐）；
   - `K` / `V` 流式块：`[64, 256]`（各 32 KB，每次查页表拼 4 个 16t 页或 16 个 4t 子页）；
   - `S` / `P` 块：`[16, 64]`（仅 4 KB / 2 KB，**永不把 `[16, L]` 整张大表写回 HBM**）。
2. **怎么一遍扫完？**
     靠 **FlashAttention-2 的 Online Softmax**——每来一块新的 `64-token` Tile，只需修正历史缩放因子 α：（之前的笔记写过CUDA版本的FA）

```py
# === Tile 级 FlashAttention 单核核心伪代码===
q_tile = load(Q[kv_head * 8 : kv_head * 8 + 8, :])   # 驻留片上，循环全程只读 1 次
m_old  = fill(-1e30)                                 # 每个 Q 头的滚动最大值
l_acc  = fill(0.0)                                   # 每个 Q 头的滚动 Softmax 分母
o_acc  = fill(0.0)                                   # 每个 Q 头的未归一化输出累加器

for tile in range(split_start, split_end):

    # 1. 按页表直读 64 个历史 token 拼成连续 Tile（零 Gather）
    k_tile = gather_pages_to_onchip(KeyCache, PageTable, tile)     # [64, 256]
    v_tile = gather_pages_to_onchip(ValueCache, PageTable, tile)   # [64, 256]

    # 2. 算局部注意力分数（Cube / TensorCore 矩阵乘）
    s_tile = matmul(q_tile, k_tile.T) * (head_dim ** -0.5)         # [16, 64] FP32
    s_tile = where(token_pos < kv_len, s_tile, -1e30)              # 尾块越界掩码

    # 3. Online Softmax：发现更大的最大值时，给旧累加结果乘上衰减系数 alpha
    m_new  = max(m_old, row_max(s_tile))
    alpha  = exp(m_old - m_new)
    p_tile = exp(s_tile - m_new)                                   # [16, 64]
    l_acc  = l_acc * alpha + row_sum(p_tile)
    m_old  = m_new

    # 4. 累加本块输出（仍不除以 l_acc，留到最后统一归一化）
    o_tile = matmul(cast_bf16(p_tile), v_tile)                     # [16, 256] FP32
    o_acc  = o_acc * alpha + o_tile

# Stage 1 结束：只把局部 (o_acc, m_old, l_acc) 写到 L2，交给 Stage 2 合并 12 个 Split
store_to_l2(PartialO, PartialML, o_acc, m_old, l_acc)
```

### **Cube ∥ L2 双缓冲 ∥ Vector 协同流水**

如果你用的是 GPU Triton，到这里写完代码编译器已经帮你把 TensorCore 和 CUDA Core 调度得不错了；但如果你在 **Ascend 910B（分离式架构：1 颗 Cube 核 AIC + 2 颗 Vector 核 AIV）** 上追求极限硬件利用率，或者想成为真正懂硬件排布的资深算子工程师，这一步才是真正核心的地方。

**痛点：Cube 和 Vector 物理分离，串行互等就是浪费一半算力**

在昇腾上，AIC和 AIV各自拥有独立的片上内存（AIC 用 `L1/L0C`，AIV 用 `UB`），**彼此不能直接读写对方的片上内存，必须通过 192 MB L2 Cache 中转**。如果我们只开 1 份中转区，就会变成糟糕的乒乓串行：Cube 算完等 Vector，Vector 算完等 Cube。

**解法：L2 双槽中转（Slot 0 / Slot 1）+ 4-Flag 精密握手**

给每颗 AI Core 在 L2 里划两份极小的交替槽位（`slot = local_tile % 2`，每槽仅 22 KB，全片 24 核合计仅 **1.05 MB**，驻留 192 MB L2 且零 HBM 往返），同时把 2 颗 AIV 按 `4 + 4` 个 Q 头对半拆开（零通信），就能榨出 **两处关键硬件并发重叠**：

```mermaid

sequenceDiagram
    participant C as Cube Core (AIC · L1/L0C)
    participant S0 as L2 Slot 0 (偶 Tile)
    participant S1 as L2 Slot 1 (奇 Tile)
    participant V as 配对 2×AIV (UB · 4+4头)

    Note over C,V: Tile 0 使用 Slot 0
    C->>S0: Q@K₀ᵀ 写 Score[0] + 发 FIX(0)
    par 重叠 ①: V 预取 ∥ Online Softmax
        C->>C: 不等 Vector，立刻 MTE2 预取 V₀ → L1
    and
        S0->>V: wait(F0) 读 Score[0] → Mask+Softmax₀
        V->>S0: 写 Prob[0] + 发 MTE3(1)
    end
    S0->>C: wait(F1) 读 Prob[0] → 算 P₀@V₀
    C->>S0: 写 Out[0] + 发 FIX(2)

    Note over C,V: Tile 1 切到 Slot 1 — 读写完全隔离！
    par 重叠 ②: Cube 写 Slot 1 ∥ Vector 读 Slot 0
        C->>S1: 立刻 Load K₁ + Q@K₁ᵀ 写 Score[1] + FIX(0)
    and
        S0->>V: wait(F2) 读 Out[0] → o_acc = o_acc·α₀ + O₀
        V-->>S0: 发 MTE3(3) 释放 Slot 0 (放行 Tile 2)
    end

    par 重叠 ③: V₁ 预取 ∥ Softmax₁
        C->>C: MTE2 预取 V₁ → L1
    and
        S1->>V: wait(F0) 读 Score[1] → Softmax₁ → 写 Prob[1] + F1
    end
```

用 TileLang 写出来，就是非常干净的两个并行 `Scope`：

```python
with T.Scope("C"):                              # --- Cube Core ---
    for local_tile in T.serial(split_tiles):
        slot = local_tile % 2
        if local_tile >= 2:
            T.wait_cross_flag(3)                # 等两轮前同槽位的 Out 被 Vector 读完
        load_k_pages(k_l1, ...)
        T.gemm_v0(q_l1, k_l1, s_l0c, transpose_B=True, init=True)
        T.copy(s_l0c, ScoreWs[cid, slot])
        T.set_cross_flag("FIX", 0)              # [F0] 通知 Vector: Score 就绪

        load_v_pages(v_l1, ...)                 # ★ 立即预取 V，与 Vector Softmax 重叠！
        T.wait_cross_flag(1)                    # [F1] 等 Vector 写完 Prob
        T.copy(ProbWs[cid, slot], p_l1)
        T.gemm_v0(p_l1, v_l1, o_l0c, init=True)
        T.copy(o_l0c, OutWs[cid, slot])
        T.set_cross_flag("FIX", 2)              # [F2] 通知 Vector: Out 就绪，立刻切下槽！

with T.Scope("V"):                              # --- Paired 2×AIV (4+4 Heads) ---
    for local_tile in T.serial(split_tiles):
        slot = local_tile % 2
        T.wait_cross_flag(0)                    # 等 F0 -> 读 Score -> Online Softmax
        compute_online_softmax_and_store_prob(ScoreWs[cid, slot], ProbWs[cid, slot])
        T.set_cross_flag("MTE3", 1)             # [F1] FFTS 汇合两颗 AIV 后唤醒 Cube

        T.wait_cross_flag(2)                    # 等 F2 -> 读 Out -> 累加 o_acc
        accumulate_output(OutWs[cid, slot], o_acc_ub, alpha_ub)
        if local_tile + 2 < split_tiles:        # ★ 关键！仅在还有 k+2 轮时才发 F3
            T.set_cross_flag("MTE3", 3)         # [F3] 归还当前槽位，零死锁零残留
```

![image-20261226230515280](./assets/image-20261226230515280.png)