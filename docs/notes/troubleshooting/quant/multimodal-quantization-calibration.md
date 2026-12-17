---
title: "量化校准数据集怎么影响模型计算的"
author: wenjyan
---

# 量化校准数据集怎么影响模型计算的

作者 wenjyan

最近在使用量化模型，遇到了一个挺有意思的问题。

我量化的是模型的 AR 部分。单独拿 AR 做文本生成，BF16 和 INT8 对比可以通过测试。接上后面的 DiT 做文生图，两个模型出来的图差别就比较大了。最开始我觉得很奇怪，后面的 DiT 用的是同一份 BF16 权重，前面的 AR 我又单独测过，那误差是从哪来的？

再看一下我用的校准数据集，Flickr30k，里面有图片，每张图片还配了 5 条英文描述。模型是多模态的，我用的也是多模态的数据集，好像没什么问题。

后来我发现，我下载了四百多 MB 的图文对，**校准的时候，里面的英文描述我好像一条也没用上。**

## 1. 拿什么做了校准

直接看一下量化代码。

```python
messages = [
    {"role": "user", "content": [
        {"type": "image", "image": example["image"]},
        {"type": "text", "text": "Describe this image in detail."},
    ]}
]
```

每次从数据集中取一张图片，后面拼一句固定的英文，让模型详细描述一下这张图片。

这里还有一个细节。虽然我写的是让模型描述图片，但是校准的时候，代码把输入处理好以后做的是前向计算，并没有调用 generate，让模型把这段描述一个字一个字地生成出来。

所以从这个数据集中，我实际取出来的只有 `example["image"]`。换一张图片，视觉特征会变，问的问题不变，任务也没变。

假设现在有一张猫坐在笔记本电脑键盘上的图片，对应的描述为 `A cat sitting on a laptop keyboard`。

| 任务 | 给模型什么 | 希望模型接下来生成什么 |
| --- | --- | --- |
| I2T，图生文 | 猫的图片和一句提问 | 描述这张图片的文本 Token |
| T2I，文生图 | A cat sitting on a laptop keyboard | 表示这张图片的离散视觉 Token |

看起来无非就是把图片和文字的位置换一下。对于 MammothModa2-Dev 来说，这两种任务在模型内部用到的参数都不完全一样。

## 2.输入了图片，为什么没有校准到生成专家

### 2.1 先看模型是怎么选择专家的

MammothModa2-Dev 在 Qwen3-VL 的基础上做了修改。这里说的专家是 Decoder 层里面的前馈网络，和最后输出词表概率的 `lm_head`、`gen_head` 要区分开。

在这个版本的 Dev 里面，第 18 到 35 层有两套 MLP。平时我们看到 MoE，可能会先去找 router，看看每个 Token 选了哪几个专家。这个模型的分流方式很直接。

```python
gen_token_mask = input_ids >= self.gen_vocab_start_index
```

Dev 的 `gen_vocab_start_index` 是 152064。再看 Decoder 层的计算，省略部分代码。

```python
hidden_states = self.post_attention_layernorm(hidden_states)
gen_token_mask = gen_token_mask if self.moe_enable else None
hidden_states = moe_forward(
    hidden_states, self.mlp, self.gen_mlp, gen_token_mask
)
```

继续往下看 [moe_forward](https://github.com/bytedance/mammothmoda/blob/ba41c0b90a2a0b626a21a4f36139275e9700e0c3/mamoda2/mammothmoda2/model/mammothmoda2_qwen3_vl/modeling_mammothmoda2_qwen3_vl.py#L409-L443)。

```python
if gen_token_mask is None or not gen_token_mask.any():
    return und_expert(hidden_states)
if gen_token_mask.all():
    return gen_expert(hidden_states)
```

如果两种 Token 都有，就把对应位置的 hidden states 取出来，分别送到两套 MLP 里面计算，再按原来的顺序放回去。

所以图片进了模型，和图片对应的位置进了哪一套 MLP不一样。做图像理解时，输入图片经过视觉编码器，得到的特征填到输入序列里预留的图片位置。做文生图时，AR 模型生成一个离散视觉 Token，下一步又把这个 Token 作为输入继续计算。这时生成专家才会反复收到生成过程中的 hidden states。

**我用 I2T 做校准，共享的 Attention、理解专家都能拿到输入。但是生成一张图的过程中，连续几百个视觉 Token 送给生成专家的那些输入，在我的校准样本里没有。**

这一点也解释了为什么单独测 AR 会通过。那个测试让模型用三句话解释一下多模态生成，模型回答的还是文字。把问题改成“请解释一下文生图”，也不会因此走一遍文生图的计算过程。

## 3.校准数据怎么影响到最后的计算

当时还有个疑问，我用的是 W8A8，激活值又是动态按 Token 量化的，推理的时候会根据当前输入重新算 scale。那我校准的时候喂的是什么数据，为什么还会影响结果？我这里用了 SmoothQuant 和 GPTQ。可以分开来看。

### 3.1 GPTQ 怎么知道哪一个权重更重要

拿一个只有两个输入、一个输出的 Linear 举例，先不考虑 bias。

y = w<sub>1</sub> × x<sub>1</sub> + w<sub>2</sub> × x<sub>2</sub>

假设权重量化以后，两个权重的误差分别是 0.01 和 0.1。直观上第二个权重的误差大了 10 倍，应该想办法让第二个权重精确一点。

现在把输入代进去看看。下面是为了方便计算随手举的数。

| 输入 | 第一个权重引入的输出误差 | 第二个权重引入的输出误差 | 总误差 |
| --- | ---: | ---: | ---: |
| (100, 1) | 100 × 0.01 = 1 | 1 × 0.1 = 0.1 | 1.1 |
| (1, 100) | 1 × 0.01 = 0.01 | 100 × 0.1 = 10 | 10.01 |

同样一份量化权重，仅仅换了输入，输出误差就差了接近一个数量级。第一组输入里面，反倒是权重误差小的那个通道对结果影响更大。

把上面的计算写成矩阵形式。假设每一列代表一个 Token 的输入，原始权重为 W，量化再反量化后的权重为 Ŵ，那么 GPTQ 要尽量减小的是这一层的输出重建误差。

min<sub>Ŵ</sub> ‖WX − ŴX‖<sub>F</sub><sup>2</sup>

对一行权重而言，对应的二阶信息来自

H = 2XX<sup>T</sup>

这里的X就是我们拿校准数据跑前向的时候，**实际送到这个 Linear 的输入**。对角线上可以看到每个输入通道的平方和，非对角线上还包含通道之间的关联。GPTQ 利用这些信息，在量化一部分权重以后，调整剩下的权重去补偿误差。

现在回过头来看前面的代码。如果这个 Token 被送去了 `mlp`，它就能给 `mlp.gate_proj` 提供一条输入，但不会顺便也给 `gen_mlp.gate_proj` 提供一条输入。即使两个 Linear 的 shape 一模一样也没有用。

所以我把同样格式的 I2T 样本从 32 条加到 512 条，可以让理解路径看到更多图片。至于生成专家能多看到多少个生成中的视觉 Token，答案仍然可能是 0。

### 3.2 SmoothQuant 又用到了哪些数据

有些激活通道的值特别大，SmoothQuant 会把一部分量化难度从激活转移到权重上。还是用刚才的 Linear，给第一个通道除以 10，再给对应的权重乘以 10。

w<sub>1</sub> × x<sub>1</sub> + w<sub>2</sub> × x<sub>2</sub> = (10 × w<sub>1</sub>) × (x<sub>1</sub> / 10) + w<sub>2</sub> × x<sub>2</sub>

在浮点计算下，两边是等价的。实际每个通道缩放多少，要参考校准时统计到的激活幅值和对应的权重幅值。换一批数据，统计到的通道峰值就可能发生变化。这里还有个和模型结构有关的坑。再看一眼上面的 `post_attention_layernorm`，它的输出同时供两套专家使用。

```text
                         ┌── mlp.gate_proj / up_proj
post_attention_layernorm ┤
                         └── gen_mlp.gate_proj / up_proj
```

假设我把这个 Norm 输出的第一个通道除以 10，只把理解专家对应的权重乘以 10。理解专家算出来的结果没变。那生成专家呢？

它收到的第一个通道也已经除以 10 了，权重却原封不动。**哪怕生成专家保留了浮点权重，它算出来的结果也已经变了。**

所以这次重新导出的时候，我把 SmoothQuant 的映射范围收到了 Q、K、V 的输入，先不去动两套专家共用的这个 Norm。到这里我才把动态量化和离线校准的关系理清楚。推理时动态计算的是当前 Token 的激活 scale。前面 GPTQ 做的权重补偿、SmoothQuant 做的通道缩放，在导出模型的时候就已经确定了。

## 4.我已经把生成专家忽略了，怎么还是过不了

如果只讲到上面，很容易得出一个结论，给校准集补一点 T2I 数据，这次测试就能过。

但我当时的量化脚本里其实已经写了下面这行。

```python
"re:.*gen_mlp.*"
```

既然我知道没有生成数据，也主动跳过了生成专家，为什么重新量化以后，文生图还是有问题？

这一次我在 AR 和 DiT 中间把视觉 Token 截了下来。测试分辨率是 256 × 256，AR 生成一个 16 × 16 的网格，每行还有一个换行符。所以日志里看到的序列长度是 272，去掉 16 个换行符，剩下 256 个位置。

统计一下这 256 个位置里面，每个 Token 出现了多少次。

| 修复前的视觉 Token ID | 出现次数 |
| --- | ---: |
| 153098 | 155 |
| 154738 | 99 |
| 165965 | 2 |

我一开始还以为自己统计错了。整张图 256 个位置，光前两个 Token 就占了 254 个。这个时候还没有进 DiT，AR 输出就已经出现了大量重复。

再去看第 18 层生成专家的 `gate_up_proj`，打印实际加载后的计算方法和权重类型。

```text
BF16     UnquantizedLinearMethod        torch.bfloat16
INT8     CompressedTensorsLinearMethod  torch.int8
修复后    UnquantizedLinearMethod        torch.bfloat16
```

我在导出目录里面把 18 到 35 层的权重都看了一遍。每层有 gate、up、down 三个投影，一共 54 个，磁盘上全是 F32，也没有对应的量化 scale。再去查原始 Dev 模型，这 54 个权重本来就是 F32。这里还顺手发现了我写的测试有个问题，原来把 Preview 和 Dev 都写死成了 BF16。后来我把这两套模型的生成专家和生成 Embedding 分开校验，Preview 检查 BF16，Dev 检查 F32。

这就比较有意思了，磁盘上是 F32，加载到框架里却用 INT8 去计算。去翻导出的 `config.json`，里面保存的是原生模型展开后的完整模块名，例如

```text
llm_model.model.language_model.layers.18.gen_mlp.gate_proj
llm_model.model.language_model.layers.18.gen_mlp.up_proj
```

到了 vLLM 里面，模块前缀发生了变化，gate 和 up 还会合并成 `gate_up_proj`。原来保存的完整名称没能匹配到运行时的生成专家。

所以我保留原来的 ignore 列表，在导出后的配置里面再追加一条规则。

```python
config["quantization_config"]["ignore"].append(r"re:.*\.gen_mlp\..*")
```

这一步用的是同一份已经改成只对 QKV 做平滑的权重。没有换校准集，没有重新跑 GPTQ，也没有改 DiT，只改了一份配置文件。

| 同一个 Prompt | 修复前 | 修复后 |
| --- | ---: | ---: |
| 图像 PSNR ↑ | 17.602388 | 29.170128 |
| 相对 L2 误差 ↓ | 0.358199 | 0.094563 |
| LPIPS ↓ | 0.220526 | 0.019109 |

这次测试要求 LPIPS 小于等于 0.15。改完配置以后就通过了。

还有一个挺有意思的现象。修复以后把生成的序列和 BF16 逐个位置对齐，256 个图像位置里面，仍然有 243 个位置的 Token ID 不一样。可这次视觉 Token 的种类从 3 种恢复到了 167 种，最后解码出来的两张图也很接近。所以排查的时候，我会看 Token 有没有大量重复，最后再用解码后的图像判断这次回归测试能不能过。

所以有两个问题需要分开。**只用 I2T 校准，决定了我没有足够的依据去量化生成专家。已经决定保留生成专家的精度以后，框架加载时有没有真正执行这条规则，又是另外一件事。** 这次对照实验直接验证了后者。混合校准以后能不能把生成专家也量化成 INT8，还需要单独做实验。

## 5.如果重新选校准集，我会怎么选

### 5.1 先把已经下载的 Flickr30k 用完

我原来想再去找一份专门的文生图数据集。其实手头这份 Flickr30k 每张图片都有 5 条描述，完全可以从里面取一条当文生图的 Prompt。

```python
image = example["image"]
prompt = example["caption"][0]
```

图片继续拿来做 I2T，描述拿来做 T2I。接下来比较关键的一步是让模型真的走到生成图像的过程。假如我只把描述换成一句很长的文生图 Prompt，然后做一次文本 prefill，生成专家仍然看不到后面连续生成图像时的大量输入。我准备先用原始 Dev 的 AR 阶段跑一遍文生图，把 Prompt 和生成出来的视觉 Token 都存下来。在 vLLM-Omni 的 [ar2diffusion](https://github.com/vllm-project/vllm-omni/blob/86b1d74d1aaec5622601a58d1ba744e417467dbd/vllm_omni/model_executor/stage_input_processors/mammoth_moda2.py#L52-L85) 里面，正好有这段逻辑。

```python
generated_token_ids = list(completion.cumulative_token_ids[:-1])
prompt_token_ids = list(ar_output.prompt_token_ids)
full_token_ids = prompt_token_ids + generated_token_ids
```

拿到这个序列就可以停下来了，后面的 DiT 不需要跑。校准时保留生成词表和对应的 Embedding，按模型的图像网格、位置编码和 mask 要求构造输入，再用 teacher forcing 回放这段序列。这样每张图片的视觉 Token 只需要提前生成一次。后面换量化配方，还可以复用同一份数据，做对比也方便。

### 5.2 校准了多少条数据，和每一层看到了多少条数据

以后我会在校准之前，先给几个关键模块挂一个 forward pre-hook。比如这个模型，我想知道同一层的两个专家，到底各自收到了多少行输入。

```python
from collections import Counter

rows = Counter()

def count_rows(name):
    def hook(module, args):
        x = args[0]
        rows[name] += x.numel() // x.shape[-1]
    return hook

handles = []
for name, module in model.named_modules():
    if name.endswith((".mlp.gate_proj", ".gen_mlp.gate_proj")):
        rows[name] = 0
        handles.append(module.register_forward_pre_hook(count_rows(name)))

# 在这里用原生模型跑几条实际的校准样本

for handle in handles:
    handle.remove()

for name, count in rows.items():
    if ".layers.18." in name:
        print(name, count)
```

这里统计的是传给 Linear 的输入行数。原生模型按 mask 分流时，这样可以很快发现某个专家一次都没吃到数据。碰到为了 CUDA Graph 同时计算两个专家、再用 mask 选输出的实现，还得去统计真正选中的 Token 数。

我会先各取十几条 I2T、T2I 样本，分别跑一遍，再把它们混在一起。先看生成专家有没有输入，再看两边的通道峰值、输入分布和实际推理差多少。测试用的 Prompt 要提前留出来。

以前我选校准集，首先想的是用哪个数据集，取 128 条还是 512 条。现在我觉得还有一个问题应该放在前面。

**我希望量化的这个 Linear，在用户实际使用模型的时候，会收到什么样的输入？我准备的这些数据，能不能让它做一遍同样的计算？**

## 6.相关代码与实验记录

这次在单卡 H800 PCIe、vLLM 0.34.0 上跑完整个 INT8 测试文件，结果为 `22 passed, 23 warnings`。Preview 和 Dev 的 LPIPS 分别为 0.119011 和 0.019109。这里用的是固定 Prompt、256 × 256 分辨率和 2 步扩散，适合回归测试。实际出图质量还需要用更多 Prompt 和分辨率评估。

- [GPTQ 论文](https://arxiv.org/abs/2210.17323)
- [SmoothQuant 论文](https://arxiv.org/abs/2211.10438)
