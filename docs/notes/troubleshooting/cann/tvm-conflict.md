---
title: TileLang 与 CANN TVM 冲突问题踩坑
author: wenj-yan
---

# TileLang 与 CANN TVM 冲突问题踩坑

作者 wenj-yan

## 一、问题背景

我们在 Qwen4-35B-A3B W4A8 推理过程中，引入 TileLang Ascend 实现 GDN 的 BA 后处理融合算子：

g = −exp(A<sub>log</sub>) · softplus(a + dt<sub>bias</sub>)，β = sigmoid(b)

原本希望通过算子融合减少小算子下发次数，并配合双流执行隐藏 BA 分支的计算开销。但是在接入 TileLang 后，出现了底层编译框架冲突。

### 实验环境

| 组件            | 版本           |
| --------------- | -------------- |
| NPU             | Ascend 910B3   |
| CPU             | aarch64        |
| CANN            | 9.0.0          |
| PyTorch         | 2.10.0         |
| torch_npu       | 2.10.0         |
| TileLang Ascend | 源码编译       |
| 模型            | Qwen4-35B-A3B  |
| 量化方式        | W4A8 ModelSlim |

------

## 二、问题根源

### 2.1 为什么会存在两套 TVM？

TVM 是一个深度学习编译器基础设施。当前环境中，CANN 和 TileLang 都依赖 TVM，但使用的是各自维护的版本。

```mermaid
graph TD
    A["Python Process"] --> B["torch_npu"]
    A --> C["TileLang"]
    
    B --> D["CANN"]
    C --> E["TileLang DSL"]
    
    D --> F["GE / TBE"]
    E --> G["TVM IR"]
    
    F --> H["CANN 自带 TVM"]
    G --> I["TileLang 自带 TVM"]
    
    H --> J["libtvm.so"]
    I --> K["libtvm.so"]
    
    J --> L["符号及注册冲突"]
    K --> L
    
    style A fill:#f9f,stroke:#333,stroke-width:2px
    style L fill:#f96,stroke:#333,stroke-width:2px
```

两套 TVM 存在多个层面的兼容性问题：

- Python 模块名称相同，均使用 `tvm`。
- 底层 C++ 动态库存在同名符号。
- TVM 内部接口及 ABI 存在差异。
- TVM 全局函数注册表中的函数集合不同。

当它们进入同一个进程，就可能发生冲突。

### 2.2 为什么 W4A8 会触发这个问题？

在代码中，量化权重需要转换为硬件所需的 NZ 格式。

```
self.weight = torch_npu.npu_format_cast(
    packed, FRACTAL_NZ
).view(torch.int32)
```

在当前环境下，这个操作触发了传统 ACL OP 的延迟初始化。

```mermaid
graph TD
    A["npu_format_cast"] --> B["LazyInitAclops"]
    B --> C["GE Initialize"]
    C --> D["TBE Initialize"]
    D --> E["加载 CANN TVM"]
    
    style A fill:#f9f,stroke:#333,stroke-width:2px
    style E fill:#f96,stroke:#333,stroke-width:2px
```

这也是为什么独立测试 TileLang 算子和实际加载 W4A8 模型会表现出不同结果。

### 2.3 两种导入顺序都存在问题

我尝试调整两者的导入顺序尝试解决：

| 导入顺序        | 报错                                           | 原因                             |
| --------------- | ---------------------------------------------- | -------------------------------- |
| CANN → TileLang | `undefined symbol: IRBuilderFrameNode`         | TileLang 所需的 TVM 符号无法解析 |
| TileLang → CANN | `Cannot find global function cce.product_init` | CANN 所需的 TVM 注册函数无法找到 |

TileLang Ascend 仓库也有类似的兼容性报告（完全相同）：[Issue #1268 – Incompatibility with SGLang / CANN 9.0.0](https://github.com/tile-ai/tilelang-ascend/issues/1268)。

------

## 三、我尝试过的解决方案

| 解决方案               | 效果                           | 局限性                        |
| ---------------------- | ------------------------------ | ----------------------------- |
| 重新编译 TileLang 源码 | 解决 GLIBC 兼容问题            | TVM 冲突仍然存在              |
| 虚拟环境隔离           | 解决 Python 包管理问题         | 同一推理进程仍然需要两套依赖  |
| 提前导入 TileLang      | TileLang 可以初始化            | CANN 初始化失败               |
| 延迟导入 TileLang      | CANN 可以初始化                | TileLang 初始化失败           |
| `ACL_OP_INIT_MODE=1`   | 延迟 ACL OP 初始化             | 实际调用相关算子时仍会触发    |
| 指定 TVM 库路径        | 可以改变加载优先级             | 难以保证两套 TVM 同时正常工作 |
| **独立进程编译**       | **已实现并观察到 Kernel 下发** | 需要维护独立的运行时接口      |

这里需要区分两个独立问题：

- GLIBC 问题属于二进制构建环境兼容性问题，已经通过源码编译解决。
- TVM 问题属于同一进程内的运行时依赖冲突，需要处理依赖隔离。

------

## 四、最终采用的解决方案

对应仓库提交：

```
隔离两种TVM
```

核心思想是**将算子编译和算子执行解耦**。

### 4.1 原来的架构

```mermaid
graph TB
    subgraph P["推理进程"]
        A["torch_npu"] --> B["CANN TVM"]
        C["TileLang JIT"] --> D["TileLang TVM"]
        B -.-> E["冲突"]
        D -.-> E
    end
    
    style P fill:#eef,stroke:#333,stroke-width:2px
    style E fill:#f96,stroke:#333,stroke-width:2px
    style A fill:#f9f,stroke:#333
    style C fill:#9ff,stroke:#333
```

### 4.2 当前架构

![download](./assets/download.png)

### 4.3 代码实现

#### 第一步：独立进程编译

```
for blocks in (1, 24):
    kernel = build_gate(heads, blocks)

    check_launch_signature(kernel.get_kernel_source())

    shutil.copyfile(
        kernel.adapter.libpath,
        directory / f"gate_{blocks}.so",
    )
```

生成两种 Kernel：

| 编译产物     | 用途          |
| ------------ | ------------- |
| `gate_1.so`  | 单 Token 场景 |
| `gate_24.so` | 多 Token 场景 |

#### 第二步：推理进程加载共享库

```
call = ctypes.CDLL(str(path)).call

call.argtypes = (
    [ctypes.c_void_p] * 5
    + [ctypes.c_int64, ctypes.c_void_p]
)

call.restype = None
```

通过 `lru_cache` 缓存已经加载的 Kernel。

#### 第三步：直接下发 Kernel

```
stream = torch.npu.current_stream(ba.device)

launch(
    ba.data_ptr(),
    a_log.data_ptr(),
    dt_bias.data_ptr(),
    decay.data_ptr(),
    beta.data_ptr(),
    tokens,
    stream.npu_stream,
)
```

整个过程中，编译子进程只负责生成共享库。实际推理仍然在原来的 Worker 中完成。

------

## 五、这个问题能否在环境维度彻底解决？

**可以，但需要区分短期可行方案和长期根治方案。**

### 方案一：升级 CANN 和 torch_npu

这是最值得优先验证的环境方案。

之前核对 torch_npu 源码时发现，[FormatCastKernelNpu.cpp](https://github.com/Ascend/pytorch/blob/aac743d702ab4aa5db4603b5b2dc38bc3ac47f6f/torch_npu/csrc/aten/common/FormatCastKernelNpu.cpp#L37) 对 910B、910C 的 aclnn FormatCast 路径存在以下版本判断：

```
IsGteCANNVersion("9.1.0", "CANN")
```

如果后续使用的所有算子都可以通过 aclnn 接口执行，就有机会避免传统 TBE TVM 的初始化。

```mermaid
graph TD
    A["torch_npu"] --> B["aclnn"]
    B --> C["CANN Runtime"]
    C --> D["NPU"]
    
    style A fill:#f9f,stroke:#333,stroke-width:2px
    style D fill:#9f9,stroke:#333,stroke-width:2px
```

可以在兼容环境中测试：

```
export ACL_OP_INIT_MODE=2
```

彻底禁用传统 ACL OP。但前提是模型涉及的全部算子都支持对应路径。**仅升级 CANN 到 9.1.0 并不能保证彻底解决问题。**

### 方案二：TileLang 从底层隔离 TVM 命名空间

这是更彻底的上游解决方向。例如：

| 组件                 | 当前         | 理想状态                   |
| -------------------- | ------------ | -------------------------- |
| CANN Python 模块     | `tvm`        | `tvm`                      |
| TileLang Python 模块 | `tvm`        | `tilelang_tvm`             |
| CANN 动态库          | `libtvm.so`  | `libtvm.so`                |
| TileLang 动态库      | `libtvm.so`  | 独立命名且符号隔离的动态库 |
| C++ 符号及注册表     | 存在冲突风险 | 完整隔离                   |

这需要同时处理 Python 模块、C++ 符号可见性、动态链接和全局注册机制。单纯修改动态库文件名无法完成隔离。适合由 TileLang Ascend 上游统一解决。

### 方案三：编译环境和运行环境完全分离

这是我目前采用的方法。

```mermaid
graph TB
    subgraph C["编译镜像"]
        C1["TileLang"]
        C2["TVM"]
        C3["AscendC"]
        C4["Bisheng"]
        C5["编译生成算子库"]
    end
    
    C5 -->|"产出"| R5
    
    subgraph R["推理镜像"]
        R1["torch"]
        R2["torch_npu"]
        R3["CANN Runtime"]
        R4["mini_vllm"]
        R5["预编译算子库"]
    end
    
    style C fill:#eef,stroke:#333,stroke-width:2px
    style R fill:#efe,stroke:#333,stroke-width:2px
    style C5 fill:#ff9,stroke:#333,stroke-width:2px
    style R5 fill:#9f9,stroke:#333,stroke-width:2px
```

将当前的启动时编译进一步改为部署前的离线编译，即 AOT（Ahead-of-Time Compilation）。推理环境可以不安装 TileLang 编译器及其 TVM，前提是已经验证生成的共享库具有独立运行能力，并且与目标硬件、运行时兼容。

### 方案对比

| 方案                  | 解决程度 | 实现难度 | 推荐场景     |
| --------------------- | -------- | -------- | ------------ |
| 调整导入顺序          | 低       | 低       | 临时排查     |
| 修改环境变量          | 有条件   | 低       | 兼容性验证   |
| 升级 CANN             | 有条件   | 中       | 新环境探索   |
| 当前独立编译进程      | 高       | 中       | 当前开发环境 |
| AOT 离线编译          | 高       | 中       | 生产部署     |
| 上游 TVM 命名空间隔离 | 根治方向 | 高       | 编译器框架   |

------

## 六、兼容性代码是否影响整体性能？

### 6.1 对模型启动的影响

当前模型启动过程增加了：

```mermaid
graph TD
    A["模型权重加载"] --> B["启动 Python 编译子进程"]
    B --> C["导入 TileLang"]
    C --> D["编译或读取 Kernel 缓存"]
    D --> E["加载共享库"]
    E --> F["模型就绪"]
    
    style A fill:#f9f,stroke:#333,stroke-width:2px
    style F fill:#9f9,stroke:#333,stroke-width:2px
```

| 开销                | 是否增加 |
| ------------------- | -------- |
| Python 子进程启动   | 是       |
| TileLang 模块初始化 | 是       |
| 首次 Kernel 编译    | 是       |
| 共享库加载          | 是       |
| 启动阶段 CPU 内存   | 是       |
| 模型权重大小        | 否       |

当前每个 Worker 按头数缓存 Kernel，编译子进程完成后退出。因此，主要影响的是**模型冷启动时间**。

### 6.2 对推理性能的影响

推理阶段没有编译进程参与。

| 操作                | 原生 TileLang JIT | 当前隔离方案     |
| ------------------- | ----------------- | ---------------- |
| Kernel 编译         | JIT               | 独立进程 JIT     |
| Kernel 执行         | NPU               | NPU              |
| Tensor 跨进程复制   | 无                | 无               |
| 每次推理进程间通信  | 无                | 无               |
| Tensor 额外数据拷贝 | 无需              | 无需             |
| Kernel Launch       | TileLang Adapter  | ctypes           |
| Stream              | 当前流            | 当前流           |
| 输出内存分配        | Adapter 或调用方  | PyTorch 显式分配 |

理论上，在生成相同设备代码的情况下，两种方案的 Kernel 本体执行时间应该接近。而且我之前核对过 TileLang Ascend 的 [Cython Adapter](https://github.com/tile-ai/tilelang-ascend/blob/72a7aa206631fe36978ce3469022996ae55ff783/tilelang/jit/adapter/cython/cython_wrapper.pyx)，其内部同样涉及 Tensor 地址提取、ctypes 参数构造及共享库调用。所以我当前的实现并没有额外增加一整层跨进程运行时调用。

### 6.3 对数值精度的影响

进程隔离本身不会改变计算公式。需要验证的是融合算子的数值实现：

- FP32 中间计算。
- BF16 舍入。
- Softplus 数值稳定性。
- Sigmoid 和倒数计算误差。
- GDN 递推状态下的误差累积。

目前 Profiling 已经观察到了 TileLang Kernel 下发，可以说明流程跑通了。

### 6.4 对工程维护的影响

这是当前方案最明显的长期成本。

| 风险         | 说明                                 |
| ------------ | ------------------------------------ |
| ABI 兼容性   | 依赖 TileLang 生成的 `call()` 接口   |
| 版本升级     | 编译器升级后需要重新核对参数约定     |
| 动态 Shape   | 需要正确传递动态维度                 |
| Stream 安全  | 需要保证设备流和 Tensor 生命周期正确 |
| Graph 兼容性 | 自定义 ctypes 调用需要验证图捕获     |
| 多卡部署     | 每个 Worker 可能重复准备编译产物     |
| 新算子开发   | 当前编译和加载逻辑尚未通用化         |

尤其是 ABI 依赖。当前代码已经增加了基础的调用签名检查，可以拦截部分不兼容的编译产物，但仍然需要固定编译器版本。

------

## 八、最终结论

| 问题                         | 结论                                                     |
| ---------------------------- | -------------------------------------------------------- |
| TVM 冲突是什么问题？         | CANN TBE 和 TileLang 依赖的两套 TVM 存在运行时兼容性冲突 |
| 源码重新编译是否足够？       | 不够，只解决了部分二进制兼容问题                         |
| 当前是如何解决的？           | 独立进程编译，主进程直接调用共享库                       |
| 是否能在环境层面解决？       | 可以探索新版 CANN、纯 aclnn 或独立编译镜像               |
| 是否影响模型启动？           | 有额外启动开销                                           |
| 是否增加每次推理的进程通信？ | 不增加                                                   |
| 是否影响 Kernel 本身性能？   | 隔离机制本身预计影响较小，尚需实测                       |
| 是否增加工程维护成本？       | 会，主要是 ABI 和运行时适配                              |
| 是否值得继续保留？           | 值得，当前已经观察到融合 Kernel 成功下发                 |

**我认为当前的解决方案是合理的。** 编译与执行分离本身也是一种值得保留的工程设计。即使未来 TVM 冲突被上游彻底解决，独立编译、编译产物缓存和 AOT 部署仍然具有实际价值。
