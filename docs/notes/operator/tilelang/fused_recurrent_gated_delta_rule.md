---
title: Gated DeltaNet Decode 算子解析
author: wenj-yan
---

# Gated DeltaNet Decode 算子解析

## 算子介绍

普通 Transformer 在 Decode 时，需要读取之前所有 Token 的 KV Cache。

O<sub>t</sub> = Softmax(Q<sub>t</sub>K<sub>1:t</sub><sup>T</sup> / √d) · V<sub>1:t</sub>

随着上下文长度增加，需要读取的 KV Cache 越来越大。GDN 属于一种线性注意力机制，它将历史信息不断更新到一个固定大小的状态矩阵 State 中。每生成一个 Token，就更新一次 State，然后通过 Query 从 State 中读取信息。

| 对比项             | 普通 Attention     | Gated DeltaNet         |
| ------------------ | ------------------ | ---------------------- |
| 历史信息           | KV Cache           | State 矩阵             |
| 历史缓存大小       | 随序列长度增长     | 固定                   |
| 单步核心计算复杂度 | O(Ld)              | O(d<sub>k</sub>d<sub>v</sub>) |
| 主要计算           | QK、Softmax、PV    | 矩阵向量乘、外积、归约 |
| Decode 特点        | 长上下文访存压力大 | 状态矩阵反复读写       |

这里的固定大小指每个请求、每层、每个 Head 的递归状态。可以把 State 理解为一个不断被修改的记忆矩阵。

```mermaid
flowchart LR
    A["历史状态 Sₜ₋₁"] --> B["遗忘部分旧记忆"]
    B --> C["读取已有记忆"]
    C --> D["计算预测误差"]
    D --> E["写入新记忆"]
    E --> F["新状态 Sₜ"]
    F --> G["Query 读取"]
    G --> H["输出 Oₜ"]
    F --> I["下一个 Token"]

    style A fill:#dbeafe,stroke:#2563eb
    style B fill:#bfdbfe,stroke:#2563eb
    style C fill:#bfdbfe,stroke:#2563eb
    style D fill:#fef3c7,stroke:#d97706
    style E fill:#bfdbfe,stroke:#2563eb
    style F fill:#2563eb,color:#fff
    style H fill:#dcfce7,stroke:#16a34a
```

输入与形状如下：

| 输入   | Shape        | 作用                   |
| ------ | ------------ | ---------------------- |
| Query  | [1,32,128]   | 从记忆中查询信息       |
| Key    | [1,32,128]   | 决定修改哪部分记忆     |
| Value  | [1,32,128]   | 希望写入的新信息       |
| Decay  | [1,32]       | 控制遗忘程度的对数门值 |
| Beta   | [1,32]       | 控制记忆更新强度       |
| State  | [32,128,128] | 历史记忆矩阵           |
| Output | [1,32,128]   | 当前 Token 的输出      |

其中最重要的就是 State。一个 Head 对应一个 128 × 128 的矩阵。

FP32 下，一个 Head 的 State 占用：

128 × 128 × 4 = 64 KiB

32 个 Head 总共占用：

32 × 64 = 2048 KiB = 2 MiB

每生成一个 Token，都需要读取并更新这 2 MiB 的状态矩阵。这已经暗示了这个算子的一个重要性能问题。**计算量可能不大，但是状态矩阵的数据搬运量比较大。**

## 数学原理

先看`pytorch`参考实现：

```py
for token in range(tokens):
    state = state * decay[token].exp()[:, None, None] #第一步：遗忘历史信息
    column = key[token].unsqueeze(-1)#第二步：读取已有记忆
    prediction = (state * column).sum(dim=-2)
    delta = (value[token] - prediction) * beta[token, :, None]#第三步：计算预测误差
    state = state + column * delta.unsqueeze(-2) #第四步：更新记忆矩阵
    output[token] = (
        state * query[token].unsqueeze(-1)
    ).sum(dim=-2) #第五步：生成输出
```

整个算子可以拆成五步。

- 第一步就是一个指数衰减函数

- 第二部对应数学公式：

  p<sub>t</sub> = S̄<sub>t</sub><sup>T</sup>k<sub>t</sub>

  这是一个矩阵向量乘法，也就是 GEMV。

  [128,128]<sup>T</sup> × [128,1] → [128,1]

  它的含义是：**根据当前 Key，看看之前的记忆能够预测出什么 Value。**

- 第三步对应数学公式：

  δ<sub>t</sub> = β<sub>t</sub>(v<sub>t</sub> − p<sub>t</sub>)

  这就是 DeltaNet 中 Delta 的含义。

- 第四步数学公式：

  S<sub>t</sub> = S̄<sub>t</sub> + k<sub>t</sub>δ<sub>t</sub><sup>T</sup>

  其中：

  k<sub>t</sub>δ<sub>t</sub><sup>T</sup>

  是一个外积（Outer Product）。

  [128,1] × [1,128] → [128,128]

- 第五步数学公式：

  o<sub>t</sub> = S<sub>t</sub><sup>T</sup>q<sub>t</sub>

  利用当前 Query 从更新后的记忆矩阵中获取信息。这又是一次 GEMV。

| 步骤 | 数学公式                              | 算子类型   | 主要计算规模 |
| ---- | ------------------------------------- | ---------- | ------------ |
| 遗忘 | S̄ = αS                                | 逐元素乘法 | K × V        |
| 预测 | p = S̄<sup>T</sup>k                    | GEMV       | K × V        |
| 误差 | δ = β(v − p)                          | 向量运算   | V            |
| 更新 | S′ = S̄ + kδ<sup>T</sup>               | 外积与累加 | K × V        |
| 输出 | o = S′<sup>T</sup>q                   | GEMV       | K × V        |

其中：

α = e<sup>decay</sup>

整段代码本质上在执行：**两次 GEMV、一次 Rank-1 Update、一次矩阵缩放和少量向量运算。**理解这个特点，对后续优化非常重要。

## tilelang的算子实现

### 并行策略：按照 Head 和 Value 维度切分

```
vec_num = 2
block_v = v_dim // vec_num
```

假设：

```
v_dim = 128
```

那么：

```
block_v = 64
```

接着：

```
with T.Kernel(num_heads, is_npu=True) as (cid, vid):    
	head = cid    
	v_offset = vid * block_v
```

按照这份代码预期的 1:2 执行映射：

- `cid` 决定当前计算哪个 Head。
- `vid` 决定当前处理 Value 的哪一半。
- 每个逻辑 Block 使用两个 Vector 执行单元。

TileLang Ascend 对 `vid` 的具体映射与目标架构及编译配置相关，需要在实际平台确认。[GitHub](https://github.com/tile-ai/tilelang-ascend/blob/ascendc_pto/docs/tutorials/vid_reduction_and_auto_cv_ratio.md?utm_source=chatgpt.com)

假设有 32 个 Head。

```mermaid
flowchart TB
    A["State<br/>32 × 128 × 128"] --> B["Head 0"]
    A --> C["Head 1"]
    A --> D["……"]
    A --> E["Head 31"]

    B --> F["Vector 0<br/>128 × 64"]
    B --> G["Vector 1<br/>128 × 64"]
    C --> H["Vector 0<br/>128 × 64"]
    C --> I["Vector 1<br/>128 × 64"]
    E --> J["Vector 0<br/>128 × 64"]
    E --> K["Vector 1<br/>128 × 64"]

    style A fill:#1e40af,color:#fff
    style B fill:#93c5fd
    style C fill:#93c5fd
    style E fill:#93c5fd
    style F fill:#dbeafe
    style G fill:#bfdbfe
    style H fill:#dbeafe
    style I fill:#bfdbfe
    style J fill:#dbeafe
    style K fill:#bfdbfe
```

每个 Vector 负责一个：

128 × 64

的状态子矩阵。整个 Kernel 共形成 64 个这样的逻辑 Vector 任务。

#### 为什么沿着 V 维度切分？

这是设计得比较好的地方。因为：

p<sub>j</sub> = ∑<sub>i=0</sub><sup>K−1</sup> S<sub>ij</sub>k<sub>i</sub>

归约发生在 K 维度。假设 State 为：

```
S = ⎡ a  b │ c  d ⎤
    ⎢ e  f │ g  h ⎥
    ⎢ i  j │ k  l ⎥
    ⎣ m  n │ o  p ⎦
```

按照 V 方向切分：

- Vector 0 负责左边两列。
- Vector 1 负责右边两列。

每个 Vector 都拥有完整的 K 维度，因此可以独立完成归约计算。如果沿 K 维度切分，每个 Vector 只能得到部分结果，还需要额外的跨核归约和同步。**所以选择沿 V 维度并行是合理的。**

### UB是怎么分配的

UB（Unified Buffer）是昇腾 Vector 计算使用的片上存储。代码中分配了以下 Buffer。

```py
state_ub = T.alloc_ub([k_dim, block_v], "float32")
prod_ub = T.alloc_ub([k_dim, block_v], "float32")
update_ub = T.alloc_ub([k_dim, block_v], "float32")
q_ub = T.alloc_ub([k_dim], "float32")
k_ub = T.alloc_ub([k_dim], "float32")
prediction_ub = T.alloc_ub([block_v], "float32")
residual_ub = T.alloc_ub([block_v], "float32")
output_ub = T.alloc_ub([block_v], "float32")
decay_row_ub = T.alloc_ub([num_heads], "float32")
beta_row_ub = T.alloc_ub([num_heads], "float32")
```

按照前面假设的参数逐个计算。

| Buffer          | Shape    | 占用空间   | 用途          |
| --------------- | -------- | ---------- | ------------- |
| `state_ub`      | [128,64] | 32 KiB     | 状态矩阵      |
| `prod_ub`       | [128,64] | 32 KiB     | GEMV 中间乘积 |
| `update_ub`     | [128,64] | 32 KiB     | 外积矩阵      |
| `q_ub`          | [128]    | 512 B      | Query         |
| `k_ub`          | [128]    | 512 B      | Key           |
| `prediction_ub` | [64]     | 256 B      | 预测值        |
| `residual_ub`   | [64]     | 256 B      | 误差          |
| `output_ub`     | [64]     | 256 B      | 输出          |
| `decay_row_ub`  | [32]     | 128 B      | 衰减参数      |
| `beta_row_ub`   | [32]     | 128 B      | 更新参数      |
| **合计**        |          | **98 KiB** |               |

这里有一个很明显的特点：

三个矩阵 Buffer 就占用了 96 KiB。其中只有一个是必须保留的 State。另外两个都是中间计算结果。**这意味着我们有机会通过 Buffer 复用和计算融合，大幅减少 UB 占用。**

### 逐段分析kernel实现

#### 1.State 的加载和写回

```py
T.copy(State[head, 0, v_offset], state_ub)

for token in T.serial(tokens):
    ...
    
T.copy(state_ub, State[head, 0, v_offset])
```

这里做了一个比较重要的优化。在 Token 循环开始之前，将 State 从 GM 加载到 UB。处理完全部 Token 后，再将 State 写回 GM。

```mermaid
flowchart LR
    A["GM<br/>State"] -->|"读取一次"| B["UB<br/>State"]
    B --> C["Token 0"]
    C --> D["Token 1"]
    D --> E["Token 2"]
    E --> F["UB<br/>最终 State"]
    F -->|"写回一次"| G["GM<br/>State"]

    style A fill:#cbd5e1
    style B fill:#93c5fd
    style C fill:#dbeafe
    style D fill:#dbeafe
    style E fill:#dbeafe
    style F fill:#93c5fd
    style G fill:#cbd5e1
```

假设一次处理 8 个连续 Token。如果每次都读写 State，理论 State 搬运量为：8*4=32MiB

现在只需要：4MiB

State 的 GM 搬运量减少了 87.5%。但是**对于常规单 Token Decode，`tokens=1`，这个跨 Token 复用优化并没有额外收益。**当然，整个计算过程保持 State 在 UB 中，仍然能够避免多个独立算子之间的中间结果落回 GM。

#### 2.Query、Key、Value 的加载

```
T.copy(Query[token, head, 0], q_ub)
T.copy(Key[token, head, 0], k_ub)
T.copy(Value[token, head, v_offset], residual_ub)
```

这里两个 Vector 分别读取：

- 完整的 Query。
- 完整的 Key。
- 一半的 Value。

因此 Query 和 Key 都存在两次重复加载。

#### 3.Decay 和 Beta 的加载

```
T.copy(Decay[token, 0], decay_row_ub)
T.copy(Beta[token, 0], beta_row_ub)

for h in T.Parallel(num_heads):
    decay_row_ub[h] = T.exp(decay_row_ub[h])
```

这里存在明显的冗余。每个 Vector 明明只需要当前 Head 对应的：

```
Decay[token, head]
Beta[token, head]
```

但是目前将所有 Head 的参数全部加载进来了。并且对所有 Head 都执行了一次 Exp。假设：

```
num_heads = 32
```

那么一个 Token 理论上只需要计算 32 个不同的 Exp。

当前代码在源码层面执行：

32 × 2 × 32 = 2048

个 Exp 元素计算。

| 项目       | 理论不同元素数 | 当前源码计算元素数 |
| ---------- | -------------- | ------------------ |
| Decay Exp  | 32             | 2048               |
| Decay 加载 | 32             | 2048               |
| Beta 加载  | 32             | 2048               |

存在 64 倍的元素级重复。不过，这并不意味着优化之后算子就能快 64 倍。向量指令有固定执行粒度，缓存和 DMA 对齐也会影响实际收益。这样写是有原因的。

```
# Load the full per-token gate row so every block reads# an aligned row and selects its own head value.
```

是在规避小数据非对齐搬运问题—— Ascend 的 DMA 约束：

- 向量核访问 GM 用 `T.copy` 生成的是 `DataCopy`，起始地址和长度都要满足 32 字节对齐（5 个 float 之后的任意 `Decay[token, head]` 既不是 32 字节对齐，长度 4 字节也不够一次搬运粒度）；
- 整行搬运天然对齐：每行 stride = `num_heads * 4` 字节，在 `num_heads` 为 16 的倍数时是 64 字节的倍数，行首地址也对齐；
- `decay` 的 `exp` 放在片上对整行用向量指令一起算，避免标量 `exp` 调用，也顺带避免标量读 GM 的性能问题。

**如何优化？**

可以考虑三种方式。

1. 只加载包含当前 Head 的对齐数据块，例如 8 个 FP32 元素。
2. 在上游 Gate 生成算子中提前完成 Exp。
3. 将 Decay、Beta 的处理与其上游算子融合，并重新安排数据布局。

#### 4.State 衰减

```
for i, j in T.Parallel(k_dim, block_v):    
	state_ub[i, j] = (
	state_ub[i, j] * decay_row_ub[head]    
)
```

这里对整个 State 做了一次逐元素乘法。对于一个 Vector：

128 × 64 = 8192

次乘法。

这一步单独看没有问题。但是从整个数学公式来看，可以尝试将它和后面的 State 更新融合。后面我会详细讲这个优化。

#### 5.Prediction 计算

```py
T.copy(state_ub, prod_ub)

for i, j in T.Parallel(k_dim, block_v):
    prod_ub[i, j] = prod_ub[i, j] * k_ub[i]

T.reduce_sum(prod_ub, prediction_ub, dim=0)
```

这里实现：

p = S̄<sup>T</sup>k

作者拆成了三个步骤。

1. 将 State 完整复制到 `prod_ub`。
2. 对每一行乘以对应的 Key。
3. 沿 K 维度进行求和。

例如：

```
S = ⎡ 1  2 ⎤      k = ⎡ 2 ⎤
    ⎣ 3  4 ⎦          ⎣ 3 ⎦
```

经过逐元素相乘：

```
prod = ⎡ 2   4 ⎤
       ⎣ 9  12 ⎦
```

然后：

```
p = [ 11  16 ]
```

**这里有什么问题？**最明显的就是：

```
T.copy(state_ub, prod_ub)
```

在乘法之前进行了一次完整矩阵复制。理论上可以尝试直接写：

```
for i, j in T.Parallel(k_dim, block_v):    
	prod_ub[i, j] = state_ub[i, j] * k_ub[i]
	
T.reduce_sum(prod_ub, prediction_ub, dim=0)
```

这样就可以消除一次显式复制。不过，后面的注释已经提到某些广播形式无法正确 Lower，所以必须在当前使用的 TileLang Ascend 版本上验证。更进一步的优化是分块乘加归约，减少完整 `prod_ub` 的物化。

#### 6.Residual 计算

```py
for j in T.Parallel(block_v):
    residual_ub[j] = (
        residual_ub[j] - prediction_ub[j]
    )

for j in T.Parallel(block_v):
    residual_ub[j] = (
        residual_ub[j] * beta_row_ub[head]
    )
```

对应：

δ = β(v − p)

这里可以尝试合并：

```py
for j in T.Parallel(block_v):
    residual_ub[j] = (
        residual_ub[j] - prediction_ub[j]
    ) * beta_row_ub[head]
```

但是它只涉及 64 个元素。即使优化了，对整体性能的影响也可能比较有限。

#### 7.State 更新

```py
T.tile.fill(update_ub, 0.0)

for i, j in T.Parallel(k_dim, block_v):
    update_ub[i, j] = (
        update_ub[i, j] + residual_ub[j]
    )
for i, j in T.Parallel(k_dim, block_v):
    update_ub[i, j] = (
        update_ub[i, j] * k_ub[i]
    )
for i, j in T.Parallel(k_dim, block_v):
    state_ub[i, j] = (
        state_ub[i, j] + update_ub[i, j]
    )
```

数学上只有一句：

S<sub>ij</sub> ← S<sub>ij</sub> + k<sub>i</sub>δ<sub>j</sub>

但是这里用了四次完整矩阵操作。

| 步骤 | 操作                 | 处理元素数 |
| ---- | -------------------- | ---------- |
| 1    | 初始化为 0           | 8192       |
| 2    | 广播 residual 并加零 | 8192       |
| 3    | 乘以 Key             | 8192       |
| 4    | 加到 State           | 8192       |

其中前两步只是为了构造广播矩阵。

如果后端能够生成高效的广播乘加指令，就有机会消除完整的 `update_ub`。

**为什么没有这样写？**

其实已经解释了。

```
# Build the outer product in two passes;# broadcasting an outer loop variable in# one out-of-place assignment does not lower.
```

说明遇到了 TileLang 编译器对广播操作的 Lowering 限制。这也是一个很值得研究的方向。

如果 TileLang 高层表达无法生成理想代码，可以进一步考虑：

- 调整循环和广播的表达方式。
- 使用更小的行分块。
- 使用后端提供的 Vector Intrinsic。
- 手写 AscendC 局部计算。
- 从 TileLang Lowering Pass 层面支持这种模式。

### 性能瓶颈在哪（Roofline 理论分析）

#### 6.1 计算量分析

假设：

H = 32，K = 128，V = 128

对于单个 Head，数学上需要的主要计算量为：

| 操作       | FLOPs       |
| ---------- | ----------- |
| State 衰减 | 16,384      |
| Prediction | 32,640      |
| Residual   | 256         |
| State 更新 | 32,768      |
| Output     | 32,640      |
| **合计**   | **114,688** |

对于 32 个 Head：

F = 32 × 114,688 = **3,670,016 FLOPs**

也就是约 3.67 MFLOPs。这是非常小的计算量。

---

#### 6.2 显存访存量分析

理论必要的数据读写量如下。

| 数据         | 读取     | 写回     |
| ------------ | -------- | -------- |
| Query        | 16 KiB   | —        |
| Key          | 16 KiB   | —        |
| Value        | 16 KiB   | —        |
| State        | 2048 KiB | 2048 KiB |
| Output       | —        | 16 KiB   |
| Decay + Beta | 256 B    | —        |

总计约：**4.063 MiB**

其中 State 的读写占比约为：

4096 / 4160.25 = 98.46%

注意这是必要逻辑数据量，实际 HBM 流量还会受到 L2 命中、重复加载和搬运方式的影响。这给出了一个非常重要的结论。**如果实际性能受 GM 访存限制，那么 State 的读写就是最应该优化的对象。**

---

#### 6.3 算术强度分析

算术强度 Arithmetic Intensity：

AI = FLOPs / Bytes

代入：

AI = 3,670,016 / 4,260,096

得到：

**AI ≈ 0.86 FLOPs/Byte**

这个算术强度非常低。作为对比，一个大规模方阵 GEMM 可以具有数百 FLOPs/Byte 的算术强度。因此，这个 GDN Decode 算子具有非常明显的访存受限倾向。

但是因为这份实现的 UB 冗余操作也很多，还可能受到以下因素限制：

- Vector 指令吞吐。
- Reduce 效率。
- UB 内部搬运。
- MTE 数据搬运效率。
- 核心利用率。
- Kernel Launch 开销。

需要通过 Profiling 判断实际瓶颈。

---

#### 6.4 理论最低耗时是多少？

假设某个硬件的有效可用内存带宽为：

BW = 2 TB/s

如果必要数据全部通过 HBM 传输，那么带宽对应的理想耗时为：

T<sub>memory</sub> = 4,260,096 / (2 × 10<sup>12</sup>) ≈ **2.13 μs**

不同带宽对应的参考值如下。

| 假设带宽 | 理想数据搬运耗时 |
| -------- | ---------------- |
| 1 TB/s   | 4.26 μs          |
| 2 TB/s   | 2.13 μs          |
| 3 TB/s   | 1.42 μs          |
| 4 TB/s   | 1.07 μs          |
| 5 TB/s   | 0.85 μs          |

如果实际测出来这个算子的耗时是 20 μs，假设带宽峰值是 2 TB/s，那么按必要数据量估算：

BW<sub>effective</sub> = 4,260,096 / (20 × 10<sup>−6</sup>) ≈ 213 GB/s

对应约 10.65% 的峰值带宽。这时就需要分析为什么利用率这么低。但如果 State 大量命中 L2，就不能直接用 HBM 峰值来解释结果。
