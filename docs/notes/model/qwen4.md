---
title: Qwen4-35B-A3B 架构解析
date: 2026-12-04
---

# Qwen4-35B-A3B 架构解析

26年12月4日，阿里千问宣布开源Qwen4-35B-A3B。模型采用新一代架构，具备原生多模态和百万级上下文能力，单次推理激活参数约3B，在部分能力上对标千亿参数模型，并在多数评测中超过海外同等参数规模模型及稠密模型Qwen3.8-27B。虽然模型结构与qwen3.8-next并无二致，但是我觉得表现还是很惊艳的。

![img](./assets/0485d60f-7d32-4ff3-b4fb-4004206e879e.png)

现在的小参数模型已经能达到原先大模型的部分能力，并且原生支持多模态和百万上下文。这放在哪怕是半年前也是不敢想像的。所以未来技术下沉，相对较小的模型应用前景和能力还是比较客观的。

所以我这篇会从模型与代码出发，剖析一下千问的巧妙设计。

## 1.架构预览

![Qwen3.8-Flash 上线千问AI平台：全新架构，迈向极致性价比-阿里云开发者社区](./assets/3EjyiuQ4deyS-hQttPKMOYVcKApjH1HBqgDZ0IU6RC7DlZMhs4Q8ieI96qQoLdfnkdNf2CkCaeHLeasdEMV9OfqtL2A5CsB0s8KYWq3cjLxBG3Upo6UwZiPOsk2BQ0OInkZWD-r7BM86AxxyY9_PIYjwWj5xtOequrrmiXxWxb7JHce8v2iGfUeqx3_GNvXV.jpeg)

### **核心结构参数**

| 结构参数                    | Qwen4-35B-A3B     |
| --------------------------- | ----------------- |
| 主干参数量                  | 35B               |
| 激活参数量                  | 3B                |
| Decoder 层数                | 40                |
| Hidden Size                 | 2048              |
| Gated DeltaNet              | 30x               |
| Qwen Sparse Attention（QSA) | 10x               |
| 路由专家数量                | 256               |
| 每次激活专家                | 8路由+1共享       |
| Expert Intermediate Size    | 512               |
| Gated Residual              | 4条残差分支       |
| N-gram Embedding            | 约20B额外参数     |
| MTP                         | 1层，约2B额外参数 |
| 原生上下文长度              | 1,048,576         |

### QSA稀疏注意力内部结构图

![Qwen3.8-Flash-Next：全新架构，迈向极致性价比 - 系统极客](./assets/4fbYMFr0jGXQydijwBeASNqF61llebJzCwsNzyqFr2Xkpzp6eRCDXGSk4SuxPhihnPrJJFhtqQLQu3Sy-HpgUhf3PybLtIc0x4uzTwPIkMmztaeu91dy4nk0D-gnXEqv8XCmhCP194xibse2VT_icoTgZ-r9XFGVEUr-n4Yyj7bGpK84_Bg9jGRT4_VHoyol.jpeg)

Qwen4-35B-A3B 与普通大语言模型（例如传统 Dense Transformer 架构的 Llama、Qwen2.5）相比，改变了注意力机制、前馈网络、词嵌入以及残差连接的结构。

### N-gram embedding

除了常见的Dense变为MOE与用混合注意力替换完全的self attention。

新增了**N-gram Embedding**，也就是词组嵌入

普通模型主要通过单个 Token 的 Embedding 获得初始表示。而Qwen4 额外通过相邻 Token 的组合查找嵌入信息。

![image-20261204165337200](./assets/image-20261204165337200.png)

这个模块位于第2层，额外拥有约200亿参数。它通过查表补充局部语言模式。

### **单流残差 → 四流门控残差**

Qwen4 维护四条持续传递的隐藏状态流，通过学习得到的门控机制控制各条分支之间的信息交互。其设计目的是提高隐藏状态的信息传递与特征表达能力。

![image-20261204165428712](./assets/image-20261204165428712.png)

### **NTP → NTP + MTP**

- **NTP（Next Token Prediction）：** 预测下一个 Token。
- **MTP（Multi-Token Prediction）：** 增加额外预测模块，学习预测更后面的 Token，并可用于辅助推测解码。

Qwen4 额外拥有约2B参数的 MTP 模块。

所以大家看到模型只有35B，这个只是主干的参数。零零散散加起来总共有57B，将近120G的FP16参数容量。还是比较大的。想要单卡部署必须做量化或者卸载等优化。

**总结：Qwen4 不仅是一个 MoE 模型，更是一个融合线性注意力、稀疏注意力、混合专家、词组记忆和多流残差的混合架构模型。**

## 2.模型代码怎么读

上一节大致梳理了一下模型的结构，我让`qwen4MAX`原汤化原食，给我写了对应的推理代码与模型设计。我会对照着图来展开。

### 2.1视觉编码器

```python
class Qwen4VisionEncoder(nn.Module):
    def __init__(self, config):
        self.patch_embed = VisionPatchEmbed(config)          # 1. patch 投影
        self.pos_embed   = nn.Embedding(...)                 # 2. 绝对位置表
        self.blocks      = [VisionBlock(config) for _ in range(config.depth)]  # 3. 视觉 Transformer
        self.merger      = VisionMerger(config)              # 4. 空间合并 + 投影到 LLM 维度

    def forward(self, patches, grid_thw):
        frames, height, width = grid_thw
        merge = self.config.spatial_merge_size

        # ---- 1. patch 嵌入 ----
        hidden = self.patch_embed(patches).reshape(frames, height * width, -1)

        # ---- 2. 绝对位置编码（可学习表 → 双线性插值 → 按 merge 重排）----
        order = arange(height * width).reshape(H/merge, merge, W/merge, merge) \
                                      .transpose(1, 2).flatten()
        table    = pos_embed.weight.T.reshape(1, hidden_size, side, side)
        resized  = F.interpolate(table, (height, width), mode="bilinear")
        absolute = resized.flatten(2).T[order]
        hidden  += absolute

        # ---- 3. 2D RoPE（height/width 角度拼接，cos/sin 共享给所有 block）----
        frequencies  = theta ** (-arange(0, d, 2) / d)
        height_angles = (order // width)[:, None] * frequencies
        width_angles  = (order %  width)[:, None] * frequencies
        angles = cat((height_angles, width_angles), -1).repeat(1, 2)
        cos, sin = angles.cos(), angles.sin()

        # ---- 4. 逐层 Transformer ----
        for block in self.blocks:
            hidden = block(hidden, cos, sin)

        # ---- 5. 空间合并 + 投影 ----
        return self.merger(hidden)
```

实际上编码器会对每张图片进行两次空间压缩，Qwen4 的视觉编码器输出的 Token 数量并不是固定的，**是由预处理后的图像分辨率、Patch Size 和 Spatial Merge Size 共同决定的。**

![image-20261204213447263](./assets/image-20261204213447263.png)

- 第一次压缩：Patch Embedding：假设图像大小为448 × 448像素，Patch Size 为16，那么每16 × 16个像素被划分为一个 Patch。
- 第二次压缩：Vision Merger:假设 `spatial_merge_size = 2`，每相邻的2 × 2个 Patch Token 合并为一个视觉 Token。

压缩完之后进行多轮的注意力计算得到对应的视觉token。这里的编码器也是采用的self Attention+MLP的形式进行计算，具体的不展开。

![image-20261204213824970](./assets/image-20261204213824970.png)

还有一个需要注意的是，对视觉token的位置分配有一定的讲究。视觉token不仅和文本token一样包含时间维度信息（也就是顺序），还包含空间位置，不同的视觉token要区分出是属于不同的图片还是同一图片的不同位置。所以需要用三维来表示位置信息。

假设 prompt 有 **2 个文本 token + 6 个图像占位 token + 2 个文本 token**，图像合并后是 `2×3` 网格：

| 段               | 原始 token 下标 | RoPE 坐标 `(时间, 高度, 宽度)` |
| ---------------- | --------------- | ------------------------------ |
| 前两个文本 token | `0, 1`          | `(0,0,0), (1,1,1)`             |
| 图像第一行       | `2, 3, 4`       | `(2,2,2), (2,2,3), (2,2,4)`    |
| 图像第二行       | `5, 6, 7`       | `(2,3,2), (2,3,3), (2,3,4)`    |
| 后两个文本 token | `8, 9`          | `(5,5,5), (6,6,6)`             |

![image-20261204212530847](./assets/image-20261204212530847.png)

其实还是很容易看懂的，每一个位置ID都是独一无二的。在经过这个处理之后就会和文本一起进入后续的处理。



![image-20261204212516926](./assets/image-20261204212516926.png)

### 2.2模型主体

```python
class Qwen4TextModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.streams = config.hc_count
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Qwen4DecoderLayer(config, index) for index in range(config.num_hidden_layers))
        self.hyper_connection_mixer = GatedResidual(config, inject=False)
        self.rotary_emb = RotaryEmbedding(config.rotary_dim, config.rope_parameters["rope_theta"])
        self.mrope_section = tuple(config.rope_parameters.get("mrope_section", (11, 11, 10)))

    def _mrope(self, hidden, positions):
        half = self.rotary_emb.head_size // 2
        dimensions = torch.arange(half, device=hidden.device)
        inv_freq = 1.0 / (self.rotary_emb.base ** (dimensions.float() / half))
        # Take interleaved columns from the height and width axes.
        axes = torch.zeros_like(dimensions)
        for axis in (1, 2):
            indices = dimensions[axis:self.mrope_section[axis] * 3:3]
            axes[indices] = axis
        angles = positions[axes].T.float() * inv_freq
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos().to(hidden.dtype), angles.sin().to(hidden.dtype)

    def forward(self, tokens, positions, vision=None):
        hidden = self.embed_tokens(tokens)
        if vision is None:
            cos, sin = self.rotary_emb(hidden, positions)
            cos, sin = cos.squeeze(0), sin.squeeze(0)
        else:
            hidden[vision.indices] = vision.features.to(hidden.dtype)
            # Text generated after the prompt continues on all three axes.
            prompt_length = vision.positions.shape[1]
            tail = positions[prompt_length:] - prompt_length + vision.next_position
            rotary_positions = torch.cat((vision.positions, tail.expand(3, -1)), dim=1)
            cos, sin = self._mrope(hidden, rotary_positions)
        # Causality follows sequence order, even when spatial positions repeat.
        causal = positions[:, None] >= positions[None, :]
        residual = hidden.repeat(1, self.streams)
        for layer in self.layers:
            residual = layer(residual, tokens, cos, sin, causal)
        hidden, _ = self.hyper_connection_mixer(residual)
        return hidden

```

这部分是Qwen4-MoE 的语言模型主体及视觉–语言集成部分。

这部分的结构更加复杂，主要涉及：

- **MoE（混合专家网络）**：决定每个 Token 由哪些专家处理。
- **Gated Residual（门控多流残差）**：控制不同残差流之间的信息传递。
- **Hybrid Attention（混合注意力）**：结合 `Gated DeltaNet` 和 `Indexed Attention`。
- **PLE（逐层嵌入）**：在指定网络层补充额外的嵌入信息。
- **M-RoPE（多模态旋转位置编码）**：处理图文混合序列的位置信息。

#### A.**Token Embedding：将图文转换为统一向量**

![image-20261204215350064](./assets/image-20261204215350064.png)

对应代码：

```python
hidden = self.embed_tokens(tokens)
#直接替换文本序列中预留的视觉占位符对应的向量。
hidden[vision.indices] = vision.features.to(hidden.dtype)
```

从这一刻开始，文本 Token 和视觉 Token 都被统一表示为2048维向量，进入同一个语言模型。

#### B.**M-RoPE 多模态位置编码**

```python
tail = positions[prompt_length:] - prompt_length + vision.next_position
rotary_positions = torch.cat((vision.positions, tail.expand(3, -1)), dim=1)
cos, sin = self._mrope(hidden, rotary_positions)
```

上一段 `encode_multimodal()` 也就是视觉编码器部分，负责生成三维位置索引，而这里负责将这些索引转换成实际的旋转角度。

![image-20261204215635712](./assets/image-20261204215635712.png)

例如代码默认：

```
mrope_section = (11, 11, 10)
```

假设旋转维度为64，那么一半的旋转维度为32，按照这段 `_mrope()` 实现，其轴分配为：

- 时间维度 T：11个。
- 高度维度 H：11个。
- 宽度维度 W：10个。

最后将角度复制一次，计算 `cos` 和 `sin`。

**为什么普通 RoPE 不适合直接处理图像？**

因为普通文本是一维序列。

但图像是二维空间结构，视频则还具有时间维度。

M-RoPE（Multimodal Rotary Position Embedding）将位置从一个数字扩展为三个数字。

用不同的空间轴表示不同的维度信息。

**为什么文本也可以使用 M-RoPE？**

因为文本的三个位置轴是相同的。即使不同的旋转频率使用不同的轴，最终取出的编号也都是一样的。

这就是 M-RoPE 设计中非常巧妙的地方：它能够使用同一套位置编码计算方式兼容一维文本和多维视觉信息。

**M-RoPE 本质上没有改变 RoPE 的旋转原理，只是改变了不同旋转维度所使用的位置编号。**

#### C.**Gated Residual：四流门控残差**

![image-20261204220634425](./assets/image-20261204220634425.png)

这部分和和普通 Transformer 的区别非常大。普通 Transformer 中，通常只有一条残差流。而这个模型有四条。

代码：

```py
normalized = self.hc_norm(residual)
mixing = F.silu(self.input_mix_weight_down(normalized) / self.streams)
mixing = self.input_mix_weight_up(mixing).sigmoid()
mixed = (mixing * normalized).unflatten(-1, (self.streams, self.hidden_size)).mean(dim=-2)
```

假设 `self.streams = 4`，原本2048维的特征会被复制四份。唯独变成8192（将每个 Token 的2048维向量复制成8192维。）

接下来处理：

![image-20261204220822820](./assets/image-20261204220822820.png)

- 第一步，归一化8192维残差状态。

- 第二步，通过一个低秩网络计算8192个门控系数，每个系数经过 Sigmoid 后处于0到1之间。

- 第三步，将门控系数与归一化后的残差特征逐元素相乘，再将四条流取平均，恢复为2048维。

假设 Attention 计算完成后输出一个2048维向量，现在需要将这个向量写回四条残差流中。

但四条流接收到的更新幅度可以不同。

```py
        if self.block_inject_weight is not None:
            injection = 2 * (self.block_inject_weight(normalized) / self.streams).sigmoid()
        return mixed, injection

def inject_residual(residual, hidden, weights):
    injected = hidden.unsqueeze(-2) * weights.unsqueeze(-1)
    return residual + injected.flatten(-2)
```

![image-20261204221208651](./assets/image-20261204221208651.png)

**核心思想：四条流负责保存信息，但 Attention 和 MoE 仍然处理2048维特征，而不是8192维特征。**

这样就可以在扩展残差状态的同时，避免直接将主要计算模块的隐藏维度扩大四倍。

**为什么要这么做？**

先回想为什么需要残差。如果某一层的变换丢失了某些输入信息，后续网络可能难以恢复。同时，网络过深也可能产生梯度传播困难等优化问题。于是 ResNet 提出了残差连接的设计思想。这样，原始信息就可以通过残差路径继续向后传递，神经网络只需要在已有信息的基础上学习如何更新。

Transformer 也采用了这个思想。

假设整个模型的 Hidden Size 为2048。

传统 Transformer 的所有层，都使用同一条2048维的残差流保存和更新信息。随着网络不断加深，同一个2048维的向量需要容纳越来越复杂的特征。

![image-20261204223445642](./assets/image-20261204223445642.png)

Qwen4 的设计是在此基础上探索一种更大的信息保存空间和更灵活的信息交互机制。

可以把传统 Transformer 理解为一个工作台，而 Qwen4 有四个保存信息的空间，外加一个工作台。

四个空间负责保存特征，但每次真正进行 Attention 或 MoE 计算时，只将需要的信息读取到一个2048维的工作空间中。

![image-20261204223543947](./assets/image-20261204223543947.png)

虽然四条流开始时完全相同，但只要更新幅度不同，经过一次计算就可以产生不同的特征表示。

随着网络层数不断增加，它们就有可能保存不同的历史特征组合。

#### D.**MoE 混合专家网络**

![image-20261204221456646](./assets/image-20261204221456646.png)

这部分都老生常谈了，没有什么值得说的。

MoE 可以分为两条路径：路由专家路径（Routed Experts）和共享专家路径（Shared Expert）。两条路径的计算结果最终相加。

每个专家的参数量为：

3 × 2048 × 512 = 3,145,728

256个路由专家的总参数量约为：805M(256个专家)

单 Token 激活的专家参数:25M(8个专家，不含共享专家)

这就是 MoE 能够拥有较大的总参数量，而每个 Token 只使用部分专家参数进行计算的原因。

#### E.**Hybrid Attention 混合注意力机制**

对应代码：
````py
self.linear = (
    config.layer_types[index]
    == "linear_attention"
)

if self.linear:
    self.linear_attn = Qwen4GatedDeltaNet(config)
else:
    self.self_attn = Qwen4IndexedAttention(config)
````

这里说明 Qwen4 并不是所有层都采用相同的 Attention。

模型在初始化每个 Decoder Layer 时，就根据 `config.layer_types` 决定该层使用哪一种注意力机制。

这个模型的配比是3：1

![image-20261204221926101](./assets/image-20261204221926101.png)

Gated DeltaNet 的核心思想是通过递归状态保存和更新历史信息，而不是让当前 Token 每次都直接与全部历史 Token 计算注意力。

线性注意力类方法试图解决的问题：**有没有办法不保存每个历史 Token 的 Key 和 Value，而是将它们压缩到一个固定大小的记忆矩阵中？**

怎么理解？

普通 Attention 的核心计算为：

Y = (QK<sup>T</sup>)V

根据矩阵乘法结合律：

(QK<sup>T</sup>)V = Q(K<sup>T</sup>V)

这两个计算顺序，在不考虑 Softmax 的情况下，数学结果是相同的。

但是中间矩阵的大小却完全不同。

![image-20261204224732574](./assets/image-20261204224732574.png)

当然，真正的 Softmax Attention 不能简单使用矩阵乘法结合律进行这种转换。以上只是理解线性注意力基本思想的一个入口。

其实基本思想就是这样，KV为状态，进行更新和保存，这样中间信息就很少，然后用Q去读取信息。

线性注意力可以维护一个状态矩阵：

S<sub>t</sub> = ∑<sub>i = 1</sub><sup>t</sup> k<sub>i</sub>v<sub>i</sub><sup>T</sup>

每个新 Token 到来时，不需要重新计算全部历史信息，只需要：

S<sub>t</sub> = S<sub>t−1</sub> + k<sub>t</sub>v<sub>t</sub><sup>T</sup>

然后使用 Query 从这个矩阵读取信息：

o<sub>t</sub> = S<sub>t</sub><sup>T</sup>q<sub>t</sub>

![image-20261204225051844](./assets/image-20261204225051844.png)

不论输入100个 Token，还是100000个 Token，State Matrix 的尺寸都不会随着序列长度扩大。

这里需要理解：状态矩阵并不是逐个保存历史 Token，而是保存历史 Key 与 Value 之间的关联信息。

但这种简单的线性注意力仍然存在问题。

问题在于，固定大小的记忆空间不可能无损地保存无限长的历史。

如果一直将新信息累加进去：

- 旧记忆可能与新记忆发生干扰。
- 重复信息可能被反复写入。
- 无关的历史信息可能长期占据记忆空间。
- 难以根据当前内容有针对性地修正历史关联。

所以 Gated DeltaNet 在普通线性状态更新的基础上，加入了两种机制：

- **Gated：控制旧记忆保留多少。**

- **Delta Rule：根据预测误差，决定新记忆应该怎样写入。**

我们来看Gated DeltaNet整体结构：

![image-20261204225439074](./assets/image-20261204225439074.png)

可以看到，与 Indexed Attention 相比，Gated DeltaNet 多了几个非常重要的模块：因果卷积、衰减门控、更新门控和递归记忆矩阵。

在输入进来时会生成了六种不同的向量或参数。

| 符号 | 作用                     |
| ---- | ------------------------ |
| Q    | 从状态矩阵读取所需信息   |
| K    | 指定记忆读取和写入的方向 |
| V    | 当前需要学习的目标信息   |
| a    | 控制历史状态的衰减速度   |
| b    | 控制新信息的更新幅度     |
| z    | 控制最终输出特征的门控   |

其中最容易混淆的是 a、b、z。

它们分别对应**忘记多少、学习多少、输出多少**。

**看代码，为什么需要卷积？**

```py
mixed = self.in_proj_qkv(hidden).T

mixed = F.silu(
    self.conv1d(mixed)[:, :length].T
)
```

这是 Gated DeltaNet 与普通 Attention 的另一个区别。

普通 QKV Projection 对每个 Token 独立执行线性映射。这里则先生成 QKV 混合特征，再通过一维因果卷积，将相邻历史 Token 的局部信息加入其中。卷积的作用是捕捉局部序列模式，例如相邻词语之间的关系。

而后面的递归状态矩阵负责整合更长范围的历史信息。

然后就是会拆分 Q、K、V 并匹配 Head

**Gated DeltaNet 最核心的部分：状态矩阵**

初始状态：

```
state = value.new_zeros(
    self.value_heads,
    self.key_dim,
    self.value_dim
)
```

![image-20261204230151607](./assets/image-20261204230151607.png)

这个矩阵在整个输入序列的处理过程中不断更新，但尺寸始终保持不变。

无论序列长度是16还是10000，都具有相同大小的状态矩阵。

- **步骤一：Decay——让旧记忆适当遗忘**

  - ```py
    decay = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden).float() + self.dt_bias)
    ```

- **步骤二：使用当前 Key 查询已有记忆**

- **步骤三：Delta Rule——计算预测误差**

  - 这就是 DeltaNet 名字中 Delta 的来源。
  - 这个设计的核心是：**不是将当前 Value 全部写入记忆，而是只写入当前记忆与目标 Value 之间的差值。**如果现有记忆已经非常准确，就没有必要大量更新。如果现有记忆完全错误，就需要更大的修正.这个思想和误差驱动学习非常相似。

- **步骤四：将 Delta 写入状态矩阵**

- **步骤五：使用 Query 读取更新后的状态**

  - 前面使用 Key 查询状态，是为了确定应该怎样更新记忆.这里使用 Query 查询状态，是为了提取当前 Token 真正需要的输出信息。

#### F.**PLE：Per-Layer Embedding逐层嵌入**

传统语言模型通常只在最开始执行一次 Token Embedding。

而这里允许在特定 Decoder Layer 中再次补充嵌入信息。

这个模块与前面学习的 Attention、MoE 有很大的区别。Attention 和 MoE 主要依靠神经网络计算来处理信息，而 PLE 采用了另一种思路：**通过 N-gram 哈希查表，直接获取与局部 Token 组合相关的特征，再根据当前隐藏状态判断这些特征是否值得使用。**

这次我们重点解决五个问题：

- 为什么已经有 Token Embedding，还需要 N-gram Embedding？
- N-gram 如何通过哈希算法实现查表？
- 为什么需要多个 N-gram Head 和分片存储？
- 查表获得的特征如何与四条残差流结合？
- 最后为什么还要使用一个膨胀卷积（Dilated Conv1D）？

**普通 Token Embedding 的局限**

假设有这样两个词组：

- 苹果手机
- 苹果水果

为了方便说明，假设“苹果”“手机”“水果”分别对应一个 Token。

普通 Token Embedding 会为每个 Token ID 查找对应的嵌入向量。

两个“苹果”在普通 Token Embedding 中会得到相同的初始向量。

模型当然可以通过后面的 Attention 和 FFN 理解它们的不同含义。但这些局部组合信息，需要由后续神经网络从上下文中构建。

N-gram Embedding 提供了一条额外路径。**不仅为单个 Token 建立嵌入，还为相邻多个 Token 的组合建立嵌入。**

N-gram 就是连续 N 个 Token 的组合。

![image-20261204231715183](./assets/image-20261204231715183.png)

传统 Transformer 依靠逐层计算，从单个 Token 特征中学习局部组合关系。

而 PLE 可以直接通过查表提供某个局部组合对应的、已经训练好的特征表示。从设计思想上讲，这相当于将一部分原本可能需要神经网络计算获得的局部组合特征，转化为可学习的参数表中的直接查询。

它和 MoE 有一个相似之处：都可以扩大模型的参数容量，不需要每个 Token 对全部参数进行矩阵乘法。

**为什么需要哈希表，而不是直接存储所有 N-gram？**

因为此表太大了，存不下。

如果为每一个组合都分配一个独立的可学习向量，那么参数量将变得难以接受。

因此，代码采用了哈希映射（Hashing）。

假设我们有非常多的 Token 组合，但只有一个包含10行的嵌入表。

可以通过哈希函数，将数量庞大的组合映射到有限数量的表格行中。

![image-20261204231918932](./assets/image-20261204231918932.png)

这就解决了组合数量爆炸的问题。

但是，不同的 Token 组合可能映射到相同的表格位置，这种情况称为**哈希冲突（Hash Collision）**。

后面使用多个 Head 和不同素数表格尺寸，就是一种增加哈希表示多样性、降低不同组合完全冲突风险的设计。

**N-gram Table 是如何构建的？**

```py
def ngram_table_size(config, layer_index):
    heads = (config.ngram_size - 1) * config.heads_per_ngram
    first_head = layer_index * heads
    candidate = config.ngram_vocab_size_base
    head_sizes = []
    while len(head_sizes) < first_head + heads:
        #素数判断
        if candidate >= 2 and all(candidate % divisor for divisor in range(2, math.isqrt(candidate) + 1)):
            head_sizes.append(candidate)
        candidate += 1
    rows = sum(head_sizes[first_head:])
    alignment = config.make_ngram_vocab_size_divisible_by
    return ((rows + alignment - 1) // alignment) * alignment
```

这个函数虽然比较长，但实际上只负责一件事：

**计算当前 PLE 层的 N-gram 嵌入表一共需要多少行。**

假设：

```
ngram_size = 3(树的深度)
heads_per_ngram = 2（树的孩子节点个数）
```

那么一共有 (3 − 1) × 2 = 4 个 N-gram Head。

**为什么要寻找素数？**

![image-20261204232720992](./assets/image-20261204232720992.png)

每个 Head 使用不同的表格尺寸。为什么不同 Head 使用不同素数？因为后面的查表索引是这样计算的：

```
bucket = mixed % vocab_size
```

如果两个不同的哈希值，在一个模数下恰好发生冲突，那么换一个不同的模数，它们就可能得到不同的结果。

例如：

| 哈希值 | 对11取模 | 对13取模 |
| ------ | -------- | -------- |
| 25     | 3        | 12       |
| 36     | 3        | 10       |

两个哈希值在 Head 0 中发生冲突，却在 Head 1 中得到不同的索引。这就是多 Head 哈希的价值。

**为什么不同 PLE 层也使用不同素数？**

假设每个 PLE 层使用4个 Head。

那么：

| PLE 层索引      | Head 对应素数  |
| --------------- | -------------- |
| layer_index = 0 | 11、13、17、19 |
| layer_index = 1 | 23、29、31、37 |
| layer_index = 2 | 41、43、47、53 |

这样，不同 PLE 层的表格尺寸也可以不同。

重点：**N-gram 的哈希值究竟是怎样计算的？**

现在进入 `NGramEmbedding.forward()`。

```py
    def forward(self, tokens):
        positions = torch.arange(tokens.numel(), device=tokens.device)
        eos_positions = torch.where(tokens == self.eos, positions, -1)
        previous_eos = F.pad(eos_positions.cummax(dim=0).values[:-1], (1, 0), value=-1)
```

我们使用一个非常简单的输入序列：

```
tokens = [12, 25, 8, 17, 32, 9]
```

先处理 EOS 边界:

为什么需要这一步？

因为模型在训练或推理中可能遇到多个由 EOS（End of Sequence）分隔的序列。

构造 N-gram 时，不应该把上一段已经结束的序列与下一段序列随意组合。

![image-20261204233057856](./assets/image-20261204233057856.png)

以这组数据为例：

```
tokens = [A, B, C, EOS, D, E]
positions = [0, 1, 2, 3, 4, 5]
eos_positions = [-1, -1, -1, 3, -1, -1]
previous_eos = [-1, -1, -1, -1, 3, 3]
```

`previous_eos` 保存的是每个当前位置之前最近一个 EOS 的索引。

随后如果需要访问的位置越过了 EOS 边界，或者超出序列开头，就用 EOS Token 替代。因此 N-gram 始终使用当前位置及其有效的历史 Token，不会读取未来 Token。

**核心哈希操作。**

```py
        mixed = tokens * self.layer_multipliers[0]
        for lag in range(1, self.ngram_size):
            source = positions - lag
            shifted = torch.where(source > previous_eos, tokens[source.clamp_min(0)], self.eos)
            mixed = mixed ^ (shifted * self.layer_multipliers[lag])
```

其中 `^` 是**按位异或运算（Bitwise XOR）**。

这一步是用带位置盐的按位异或，把当前 token 与前 n-1 个 token 的整数 ID 混合成一个紧凑的 n-gram 哈希键；XOR 提供可逆、无进位、易增量更新的混合，`layer_multipliers` 区分不同 lag 避免碰撞，`previous_eos` 保证样本边界隔离。这个哈希键随后用于查表/路由/统计，替代显式 n-gram 元组表。

**多个 N-gram Head 如何进行查表？**

哈希值计算完成后，代码会继续执行：

```py
            first_head = (lag - 1) * self.heads_per_ngram
            heads = slice(first_head, first_head + self.heads_per_ngram)
            bucket = mixed[:, None] % self.ngram_heads_vocab_sizes[heads]
            ids_by_order.append(bucket + self.ngram_heads_offsets[heads])
```

![image-20261204233707880](./assets/image-20261204233707880.png)

最终每个 Token 对应4个查表索引。这4个索引分别来自不同 N-gram 阶数与不同的 Head。

剩下的就太细节了，后面需要详细讲解ngram可以再额外另说。

总之：MOE与PLE这两个模块都体现出一种思想：**模型的总参数量与每个 Token 实际使用的参数量，不必完全绑定。**

但它们实现这个目标的方式不同。

MoE 通过选择少量专家来降低每个 Token 所需的专家计算量。PLE 通过哈希查表访问少量嵌入参数，然后使用相对较小的投影及门控网络，将这些特征注入模型。

这使得 PLE 可以增加大量模型参数，而不必让每个 Token 都参与这些参数的矩阵乘法。







