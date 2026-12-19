---
title: "MorphArc 芯片架构与功能仿真：从工作负载到 ISA"
date: 2026-12-19 21:00:00 +0800
categories:
  - 芯片架构
tags: [chip-architecture, isa, functional-simulator, roofline, systolic-array, dataflow, kv-cache, morpharc, research]
layout: post
mathjax: true
---

> **系列导航**
>
> chip-for-ai-compiler 系列 · 延伸篇
>
> 承接「给 AI 编译器工程师的芯片课」十讲的结构原理，把工作负载、存储层次、互联、计算阵列与 ISA
> 收拢成一套具体的 MorphArc 架构方案与功能仿真路线。

> **TL;DR**
>
> * **核心问题与结论**：面向大模型推理设计芯片架构与 ISA、功能仿真器时，起点是工作负载的计算强度与数据复用，而不是指令集或计算单元；沿 Roofline、存储与数据流、Compute Cluster、Attention 与 KV Cache 逐层推到 ISA 语义。
> * **关键证据**：分层 Roofline 与 Arithmetic Intensity 给出计算/带宽平衡判据，Weight/Output/Input Stationary 三种数据流与阵列规模的利用率推导说明 Decode 对大阵列不友好（§8），因此共享计算基础设施但要支持不同执行粒度。
> * **适用边界与代价**：结论适用于芯片架构方案与功能级仿真，不含周期精确仿真与物理实现；代价是前期要冻结架构规范与 ADR、先建立可验证的执行模型，且第一版地址与事件语义就要为 Chip ID 留位。
> * **系列定位**：把芯片课十讲的原理落到工程方案，下一步进入 ISA Core、Memory Model 与最小 GEMM 执行闭环。

## 1 技术尽调与架构评审框架

### 一、接手时，先不要急着开发

建议第一件事是做一次完整的技术尽调（Technical Due Diligence）。

重点搞清楚六件事：

| 维度   | 需要搞清楚的问题                      |
| ---- | ----------------------------- |
| 芯片定位 | MorphArc 要解决什么问题？目标场景是什么？     |
| ISA  | 是否已经定义指令集？指令编码、数据类型、执行语义是否明确？ |
| 微架构  | 有哪些计算单元？数据通路、流水线、存储层次如何设计？    |
| 编译器  | 是否有 IR、优化 Pass、指令选择、寄存器分配？    |
| 仿真器  | 是功能仿真、周期精确仿真，还是性能仿真？          |
| 验证体系 | 有没有测试集、参考模型、自动化回归和性能基准？       |

这里尤其需要强调：

**不要把芯片设计、编译器和仿真器割裂开来。**

三者必须形成闭环。

### 二、最值得重点审查的五个方面

#### 1. 架构设计是否真正闭环

首先检查：

- ISA 是否能够完整表达目标计算任务？
- 指令是否与硬件执行单元匹配？
- 数据类型是否考虑 FP32、FP16、BF16、INT8 等？
- 是否支持向量化、矩阵计算？
- 存储层次是否考虑带宽和访问延迟？
- 是否存在明显的结构性性能瓶颈？

建议画出完整的数据通路图。

例如：

![图 1：架构设计是否真正闭环](/assets/img/morpharc/flow-01.svg)

*图：自绘，图 1：架构设计是否真正闭环。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这只是一个示意架构，不能直接当成 MorphArc 的实际设计。

#### 2. 仿真器是否可信

这是最重要的部分之一。

建议区分三层：

| 仿真层次                     | 目标          | 主要用途     |
| ------------------------ | ----------- | -------- |
| Functional Simulator     | 指令执行结果正确    | ISA 验证   |
| Cycle-Accurate Simulator | 精确模拟时钟周期    | 流水线与性能分析 |
| Performance Simulator    | 评估吞吐量、延迟、带宽 | 架构优化     |

尤其需要关注：

- 仿真结果与 Reference Model 是否一致。
- 指令延迟是否建模准确。
- Pipeline stall 是否正确模拟。
- Memory contention 是否考虑。
- Cache hit/miss 是否建模。
- 并行执行是否考虑资源冲突。

**不要让仿真器只是一个能够运行 Demo 的程序，而要让它成为架构决策的依据。**

#### 3. 编译器是否与芯片架构协同设计

采用分层编译器架构：

![图 2：编译器是否与芯片架构协同设计](/assets/img/morpharc/flow-02.svg)

*图：自绘，图 2：编译器是否与芯片架构协同设计。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

重点检查：

1. IR 是否具有足够的表达能力？
2. 优化 Pass 是否与硬件特性绑定？
3. 指令选择是否考虑执行单元利用率？
4. 是否有自动化的性能反馈机制？
5. 是否能通过仿真结果反向指导编译优化？

这部分尤其值得投入，因为编译器决定了硬件能力能否真正转化为应用性能。

#### 4. 可观测性是否完善

建议从第一天就建立可观测性体系。

至少包括：

| 指标                  | 目的      |
| ------------------- | ------- |
| IPC                 | 指令执行效率  |
| FLOPS               | 浮点计算吞吐  |
| ALU Utilization     | 计算单元利用率 |
| Memory Bandwidth    | 内存带宽利用率 |
| Cache Hit Rate      | 缓存效率    |
| Pipeline Stall      | 流水线停顿   |
| Instruction Latency | 指令延迟    |
| Energy Estimation   | 能耗估算    |

最好有一个 Web Dashboard，可以观察：

- 每个执行单元的利用率。
- 每条指令的执行周期。
- Pipeline 时间线。
- Memory 访问情况。
- 不同 Kernel 的性能对比。

#### 5. 建立严格的验证体系

建议至少包含：

- ISA 单元测试。
- 指令随机测试。
- Differential Testing（差分测试）。
- 编译器正确性测试。
- 仿真器一致性测试。
- Benchmark 回归测试。
- 性能回归测试。

尤其推荐 Differential Testing：

同一段程序分别运行在 Reference Model 和 Cycle Simulator 上，比较最终结果。

这样能够尽早发现架构实现错误。

---

### 三、接手后，采用 AI-Driven Development

这个项目非常适合采用文档驱动、AI 驱动的开发方式。

建议建立这样的项目结构：

```text
MorphArc/
├── AGENTS.md
├── README.md
│
├── docs/
│   ├── vision.md
│   ├── requirements.md
│   ├── architecture/
│   │   ├── isa.md
│   │   ├── microarchitecture.md
│   │   ├── memory-system.md
│   │   └── compiler.md
│   ├── simulator/
│   ├── verification/
│   └── decisions/
│
├── isa/
├── compiler/
├── simulator/
├── runtime/
├── benchmarks/
├── tests/
├── tools/
└── dashboards/
```

建议建立三个机制：

**1. Architecture Decision Records（ADR）**

每次架构决策都记录：

- 为什么这么设计？
- 有哪些备选方案？
- 为什么选择当前方案？
- 有什么代价？
- 未来可能如何演进？

**2. Agent Skills**

建立专门的 Skill：

- ISA Design Skill
- Microarchitecture Review Skill
- Compiler Optimization Skill
- Simulator Development Skill
- Verification Skill
- Performance Analysis Skill

**3. 自动化验收**

每个开发任务都需要经过：

需求分析 → 设计文档 → 实现 → 自动化测试 → Code Review → 性能评估 → 验收报告。

---

### 四、接手后的首要工作

不要马上重构，也不要马上增加功能。

建议先完成一个完整的 **MorphArc Architecture Review**。

最终形成四份关键交付物：

| 交付物                        | 内容             |
| -------------------------- | -------------- |
| 1. Architecture Assessment | 当前架构的完整分析与问题清单 |
| 2. Technical Debt Report   | 已有技术债务和潜在风险    |
| 3. Performance Assessment  | 当前仿真性能及硬件性能评估  |
| 4. Development Roadmap     | 后续开发路线图和优先级    |

#### 另一个关键问题

接手该项目，最重要的不是把现有代码维护好，而是要判断：

**MorphArc 目前的架构设计，是否具备继续演进为一套完整、可信、高性能的芯片设计与仿真平台的基础。**

这是两个完全不同的目标。

---

## 2 关键设计问题：架构起点与仿真器可信度

### 值得关注的技术方向

| 方向     | 核心问题        | 关注点                                          |
| ------ | ----------- | ---------------------------------------------- |
| ISA 设计 | 指令集应该如何定义？  | 指令语义、数据类型、寻址模式、扩展性                             |
| 微架构设计  | 如何组织计算单元？   | Pipeline、Scheduler、执行单元、并行度                    |
| 存储系统   | 数据如何高效流动？   | Register、Cache、SRAM、Memory Hierarchy           |
| 编译器    | 如何将计算映射到芯片？ | IR、指令选择、算子融合、指令调度                              |
| 仿真系统   | 如何证明架构设计有效？ | Functional、Cycle-accurate、Performance          |
| 性能建模   | 如何判断瓶颈？     | Roofline、IPC、FLOPS、Bandwidth、Latency           |
| 验证体系   | 如何保证设计正确？   | Differential Testing、Random Testing、Regression |

### 三个关键设计问题

#### 架构起点：工作负载还是指令集

这是一个非常重要的架构问题。

传统处理器设计通常会先考虑 ISA 的稳定性和通用性，再逐步形成微架构。

但如果 MorphArc 是面向 AI 计算的专用芯片，更合理的取向是：

![图 3：架构起点：从工作负载出发还是从指令集出发](/assets/img/morpharc/flow-03.svg)

*图：自绘，图 3：架构起点：从工作负载出发还是从指令集出发。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

原因很简单：

AI 芯片的核心竞争力不只是计算能力，而是计算、数据移动和编译器三者的协同。

例如：

- GEMM 的计算密度很高。
- Attention 涉及大量矩阵运算和数据复用。
- LayerNorm 属于相对典型的 Memory-bound 算子。
- Softmax 有 Reduction 和同步需求。
- MoE 涉及动态路由和不规则访存。

这些工作负载对硬件的要求完全不同。

如果 ISA 设计时没有充分考虑这些特点，后面可能会遇到很多架构限制。

#### 仿真器可信度：三层模型

仿真器应该是 MorphArc 的核心资产之一。

建议采用三层模型：

**第一层：Functional Model**

解决指令是否正确执行的问题。

例如：

```text
ADD R1, R2, R3
```

需要保证：

$$
R_1=R_2+R_3
$$

**第二层：Cycle Model**

模拟每条指令的执行周期。

例如：

```text
Cycle 1: Fetch
Cycle 2: Decode
Cycle 3: Issue
Cycle 4: Execute
Cycle 5: Writeback
```

这里需要处理数据依赖、结构冲突和流水线停顿。

**第三层：Performance Model**

统计：

$$
IPC=\frac{Instructions}{Cycles}
$$

$$
FLOPS=\frac{Floating\ Point\ Operations}{Time}
$$

$$
BW=\frac{Bytes\ Transferred}{Time}
$$

这三层最好能够共享同一套 ISA 定义，避免出现不同模型对指令语义理解不一致的问题。

#### 编译器与硬件协同优化

这是整个项目长期最值得投入的方向。

举个例子：

假设有一个 Attention：

$$
Attention(Q,K,V)=Softmax(\frac{QK^T}{\sqrt{d}})V
$$

如果简单地把它拆成：

1. GEMM
2. Softmax
3. GEMM

就可能产生大量中间数据读写。

如果硬件能够提供：

- Tile-based Matrix Compute
- 高效 Reduction
- 片上 SRAM
- 异步数据搬运
- 灵活的计算与访存重叠

编译器就有机会将整个 Attention 融合为一个高效 Kernel。

这与 FlashAttention 的设计思想有相通之处：通过改变计算组织和数据访问方式，减少 HBM 与片上存储之间的数据搬运。

---

### 讨论顺序

不建议一开始就陷入 ISA 指令细节。

更合理的顺序是：

| 阶段   | 讨论主题        | 最终目标     |
| ---- | ----------- | -------- |
| 第一阶段 | 芯片定位与目标工作负载 | 明确设计目标   |
| 第二阶段 | 计算架构与存储架构   | 建立微架构认知  |
| 第三阶段 | ISA 设计      | 评估指令集合理性 |
| 第四阶段 | 编译器设计       | 建立软硬件协同  |
| 第五阶段 | 仿真器设计       | 建立可信验证体系 |
| 第六阶段 | 性能分析        | 找到架构优化空间 |

**先要明确：MorphArc 究竟要解决什么计算问题，以及为什么需要设计这样一颗芯片。**

这会决定后续几乎所有架构设计选择。

采用的方式是：先提出技术问题、解释原理与设计取舍，然后结合 MorphArc 的方案讨论哪些设计值得保留、哪些需要优化。

## 3 芯片定位与工作负载分析

### 第一阶段：芯片定位与工作负载分析（Workload Characterization）

这一阶段非常重要。

先建立一个核心认知：

**芯片架构不是从设计计算单元开始的，而是从理解计算任务开始的。**

为什么这么说？

因为不同计算任务对芯片的要求差异很大。

例如：

- CPU：强调通用性、低延迟、复杂控制流。
- GPU：强调大规模并行计算和高吞吐。
- NPU：针对神经网络计算进行专门优化。
- DSP：强调特定信号处理任务的效率。

如果不知道芯片要解决什么问题，就无法判断应该设计多少计算单元、需要多大的 SRAM、采用什么样的指令集，以及应该如何组织流水线。

---

#### 1.1 首先理解：计算任务有哪些基本特征？

以 AI 计算为例。

假设目标是运行一个 Transformer。

它包含以下典型算子：

| 算子         | 计算特征                        | 主要瓶颈             |
| ---------- | --------------------------- | ---------------- |
| GEMM       | 矩阵乘法                        | 计算吞吐、数据复用        |
| Attention  | 矩阵乘法 + Softmax              | 计算、访存、数据复用       |
| LayerNorm  | Reduction + Elementwise     | Memory Bandwidth |
| Softmax    | Reduction + Exp + Normalize | 访存、计算            |
| Activation | Elementwise                 | Memory Bandwidth |
| MoE        | 动态路由 + GEMM                 | 不规则访存、负载均衡       |

可以看出，虽然这些算子都属于深度学习，但它们对硬件的要求并不一样。

这就引出了芯片架构设计中的第一个重要概念。

#### 1.2 Arithmetic Intensity：计算强度

计算强度（Arithmetic Intensity，AI）定义为：

$$
AI=\frac{\text{FLOPs}}{\text{Memory Traffic (Bytes)}}
$$

它表示：

**每从存储系统搬运一个 Byte 数据，能够完成多少次浮点运算。**

举个例子。

假设一个计算任务：

- 完成 1000 次 FLOPs。
- 从内存读取 100 Bytes。
- 向内存写入 100 Bytes。

那么：

$$
AI=\frac{1000}{100+100}=5
$$

即：

$$
AI=5\ FLOPs/Byte
$$

这个指标有什么用？

它可以帮助判断计算任务究竟受计算能力限制，还是受内存带宽限制。

#### 1.3 Roofline Model：芯片性能分析的基础

这是芯片架构设计中非常重要的模型。

理论性能上限：

$$
Performance =
\min(
PeakCompute,
Bandwidth \times AI
)
$$

其中：

- PeakCompute：芯片峰值计算能力。
- Bandwidth：内存带宽。
- AI：计算强度。

举个例子：

假设设计一颗 AI 芯片：

| 参数                   |            数值 |
| -------------------- | ------------: |
| 峰值计算能力               |    100 TFLOPS |
| 内存带宽                 |        1 TB/s |
| Arithmetic Intensity | 20 FLOPs/Byte |

那么内存系统能够支撑的计算能力是：

$$
1TB/s \times 20FLOPs/Byte
=20TFLOPS
$$

所以：

$$
Performance=\min(100,20)=20TFLOPS
$$

尽管芯片拥有 100 TFLOPS 的计算能力，实际理论性能上限却只有 20 TFLOPS。

这说明：

**增加计算单元并不一定能提高芯片性能。**

如果数据供给跟不上，增加计算单元只会让更多计算资源处于空闲状态。

这也是为什么现代 AI 芯片设计非常重视 Memory Hierarchy 和 Dataflow。

---

#### 1.4 数据复用：为什么需要片上 SRAM？

再看一个 GEMM：

$$
C\_{M\times N}=A\_{M\times K}B\_{K\times N}
$$

最朴素的实现方式是：

1. 从外部内存读取 A。
2. 从外部内存读取 B。
3. 完成矩阵乘法。
4. 将 C 写回外部内存。

但这里存在一个问题：

矩阵 A、B 中的数据会被反复使用。

例如：

$$
C\_{ij}=\sum\_{k=0}^{K-1}A\_{ik}B\_{kj}
$$

同一个 (A\_{ik}) 会参与多个输出元素的计算。

如果每次计算都重新访问外部内存，访存成本会非常高。

因此，现代 AI 加速器通常会引入：

- Register File
- Local SRAM
- Shared Memory
- Cache
- External Memory（HBM/DRAM）

形成多级存储结构。

其核心思想是：

**尽可能让数据在离计算单元更近的地方被重复利用，减少昂贵的数据搬运。**

这也是后面讨论 MorphArc 微架构时必须重点关注的内容。

---

### 1.5 现在进入 MorphArc 的架构分析

应先建立一张工作负载画像。

将重点关注六个方面：

| 维度          | 需要回答的问题                        |
| ----------- | ------------------------------ |
| Compute     | 主要是矩阵计算、向量计算还是标量计算？            |
| Precision   | 支持 FP32、FP16、BF16、INT8 还是更低精度？ |
| Parallelism | 采用 SIMD、SIMT 还是专用矩阵计算单元？       |
| Memory      | 需要多大的片上 SRAM？外部带宽要求是多少？        |
| Dataflow    | 数据如何在计算单元之间流动？                 |
| Programming | 软件如何描述计算任务并映射到硬件？              |

这六个维度会逐渐决定芯片的微架构。

#### 1.6 一个关键架构决策

这里有一个非常重要的架构决策：

**MorphArc 究竟想成为一颗什么类型的芯片？**

可能的方向分为三类：

**A. 通用 AI Accelerator**

目标是支持广泛的 AI 工作负载。

包括：

- Transformer
- CNN
- Diffusion
- 多模态模型
- 各类矩阵和向量计算

设计重点：通用性、计算吞吐、编译器能力。

**B. 专用 AI Accelerator**

主要针对特定模型或算子优化。

例如：

- Transformer 专用加速器。
- Attention 专用加速器。
- 大规模矩阵计算加速器。

设计重点：极致性能、能效、硬件利用率。

**C. 通用可编程计算架构**

不仅支持 AI，还希望支持更广泛的计算任务。

设计重点：

- 灵活 ISA。
- 可编程执行单元。
- 编译器抽象能力。
- 架构扩展性。

---

**初步倾向是先研究 A 和 C 之间的平衡。**

因为一个好的芯片架构项目，不应该只是实现几个矩阵乘法单元，而应该探索一套完整的、可编程的计算架构。

但此处不预设结论。

**A、B、C 三种定位需要在架构规范中明确选定。**

这个选择会直接影响接下来讨论的 ISA、计算单元、存储系统和编译器架构。

## 4 设计目标重定义与核心工作负载

#### 设计约束：优先级 B > A > C

1. **B：专用 AI Accelerator 是核心目标。** 优先针对特定 AI 工作负载实现极致性能和能效。
2. **A：通用 AI Accelerator 是扩展目标。** 在核心架构稳定后，逐步扩大算子和模型覆盖范围。
3. **C：通用可编程计算架构是长期目标。** 保留一定的可编程性和扩展能力，但不为了通用性牺牲核心性能。

进一步明确一个重要的设计原则：

**专用化不等于把芯片做成固定功能电路，而是针对目标工作负载设计一套高度可编程的专用计算架构。**

这两者差别很大。

### 第一阶段：重新定义 MorphArc 的设计目标

#### 1.1 采用 Workload-driven Architecture

不应该先决定有多少个 Matrix Core、多少个 Vector Core，而应该先研究目标模型。

建议优先覆盖以下工作负载：

| 优先级 | 工作负载                | 核心计算                         |
| --- | ------------------- | ---------------------------- |
| P0  | Transformer Prefill | 大规模 GEMM、Attention           |
| P0  | Transformer Decode  | GEMV、低 Batch GEMM、KV Cache   |
| P0  | Attention           | QKᵀ、Softmax、PV               |
| P1  | MoE                 | Routing、GEMM、数据重排            |
| P1  | Diffusion / DiT     | GEMM、Attention、Normalization |
| P2  | CNN / Vision        | Convolution、GEMM             |
| P2  | 其他 AI 算子            | Reduction、Elementwise        |

这里有一个值得特别注意的地方。

##### Prefill 和 Decode 对硬件的要求非常不同

这是 AI 芯片架构设计中非常重要的一个问题。

**Prefill 阶段**

输入一段较长的 Prompt，需要并行处理大量 Token。

典型特点：

- 大规模矩阵乘法。
- 并行度高。
- 计算密度较高。
- 容易发挥 Matrix Core 的吞吐能力。

**Decode 阶段**

每次生成一个或少量 Token。

典型特点：

- Batch 可能较小。
- 需要读取大量历史 KV Cache。
- 权重读取可能成为瓶颈。
- 对访存带宽和延迟敏感。

这意味着：

如果 MorphArc 只针对 GEMM 优化，可能在 Prefill 表现很好，却在 Decode 阶段表现不佳。

这是架构设计必须提前考虑的问题。

---

#### 1.2 建议重点研究四类计算单元

这里先提出一个候选架构，而不是直接定案。

![图 4：建议重点研究四类计算单元](/assets/img/morpharc/flow-04.svg)

*图：自绘，图 4：建议重点研究四类计算单元。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

##### Matrix Engine

核心任务：

- GEMM
- Batched GEMM
- Attention 中的矩阵计算
- Tensor Contraction

重点关注：

- Tile Size
- MAC Array
- Dataflow
- Accumulator
- FP16/BF16/FP8/INT8

##### Vector Engine

核心任务：

- Softmax
- LayerNorm
- RMSNorm
- RoPE
- Activation
- Reduction

它不能只是 Matrix Engine 的附属品。

很多 AI 芯片的实际性能瓶颈，并不是矩阵计算本身，而是矩阵计算之间的各种向量操作。

##### Scalar / Control Engine

核心任务：

- 分支控制
- 循环
- 地址计算
- 索引
- Kernel 调度
- 动态控制流

特别是 MoE，需要考虑动态路由与不规则执行。

##### Data Movement Engine

这是非常值得重视的模块。

负责：

- DMA
- Memory Copy
- Tensor Layout Transformation
- Asynchronous Data Transfer
- Double Buffering

目标是让数据搬运和计算尽可能重叠。

---

### 1.3 一个重要的架构取舍：统一还是分离？

这里引入一个真正值得深入讨论的问题。

假设 MorphArc 有 Matrix Engine 和 Vector Engine。

有两种选择：

**方案一：统一计算架构**

所有计算都由统一的 SIMD/SIMT 计算单元完成。

优点：

- 架构简单。
- 编程模型统一。
- 资源调度灵活。

缺点：

- 矩阵乘法效率可能不够高。
- 不同计算模式之间可能存在资源竞争。
- 难以实现极致的能效。

**方案二：异构计算架构**

Matrix Engine、Vector Engine、Scalar Engine 独立设计。

优点：

- 可以针对不同计算模式进行专门优化。
- 计算单元效率更高。
- 更容易实现专用数据通路。

缺点：

- 编译器更复杂。
- 资源调度更复杂。

- 不同计算单元之间的数据交换成本需要重点考虑。

倾向方案二。

但要注意：异构并不意味着完全割裂。需要统一的编程抽象、统一的内存模型，以及合理的异步执行机制。

---

### 1.4 引入一个更重要的概念：Dataflow Architecture

接下来真正要研究的不是 Matrix Engine 有多少个 MAC，而是：

**数据如何流经计算单元？**

例如 GEMM：

$$
C\_{M\times N}=A\_{M\times K}B\_{K\times N}
$$

常见的数据流设计有：

- Weight Stationary
- Output Stationary
- Input Stationary
- Row Stationary

不同策略决定：

- 哪些数据驻留在寄存器。
- 哪些数据驻留在 SRAM。
- 哪些数据需要在 PE 之间传输。
- 如何减少重复访存。
- 如何提高计算阵列利用率。

这会直接影响芯片的实际性能和能效。

后面会专门推导这些架构，而不是只介绍概念。

---

### 1.5 下一步：明确 MorphArc 的核心工作负载

此处不再继续堆砌概念，而是先确定一个关键前提。

对于 MorphArc，选择一个核心模型作为架构设计的 Benchmark。

推荐：

**Transformer Decoder-only 模型。**

原因：

1. 同时包含 Prefill 和 Decode。
2. 包含 GEMM、GEMV、Attention、Softmax、RMSNorm、RoPE。
3. 涉及 KV Cache。
4. 可以进一步扩展 MoE。
5. 能够覆盖 Matrix、Vector、Memory、Control 等多个硬件模块。

它是一个很好的综合性架构验证对象。

确认一个问题：

**MorphArc 的主要目标更偏向哪一种？**

- **① 大模型训练加速**：重点优化大规模 GEMM、通信和数据并行。
- **② 大模型推理加速**：重点优化 Prefill、Decode、KV Cache 和低延迟。
- **③ 训练与推理兼顾**：希望形成相对完整的 AI 计算平台。

初步建议是优先考虑 ②，因为它能更聚焦地设计架构，同时保留未来扩展训练能力的空间。

现在 MorphArc 的战略定位已经逐渐清晰了。

目前确定了两个重要的优先级：

- 芯片类型：**B > A > C**（专用 AI Accelerator > 通用 AI Accelerator > 通用可编程架构）
- 应用场景：**2 > 3 > 1**（大模型推理 > 训练与推理兼顾 > 大模型训练）

这两个选择结合起来， MorphArc 应该定位为：

> 一款以大模型推理为核心、兼顾训练能力、采用高度可编程异构计算架构的 AI 加速器。优先优化 Transformer 推理中的计算效率、内存效率和端到端延迟，同时保留向更广泛 AI 工作负载扩展的能力。

接下来要从战略定位进入真正的架构设计。

### 一、先理解大模型推理的计算特征

大模型推理分为两个阶段：

#### 1. Prefill：处理输入 Prompt

假设输入长度为 (S)，隐藏维度为 (D)。

Transformer 中的 Linear 层主要执行：

$$
Y\_{S\times D}=X\_{S\times D}W\_{D\times 4D}
$$

这是典型的矩阵乘法。

特点：

- 多个 Token 可以并行计算。
- Matrix Engine 利用率容易做高。
- 计算量大。
- 对片上数据复用要求高。

因此 Prefill 更偏向 Compute-bound。

#### 2. Decode：逐 Token 生成

Decode 每次生成一个 Token。

例如：

$$
Y\_{1\times D}=X\_{1\times D}W\_{D\times 4D}
$$

此时矩阵的 M 维很小。

虽然计算量仍然不小，但权重需要不断从存储系统读取，计算单元未必能充分利用。

Attention 还需要访问历史 KV Cache：

$$
Attention(Q,K,V)=Softmax(\frac{QK^T}{\sqrt{d}})V
$$

随着上下文长度增加，KV Cache 的读取成本也会增加。

因此 Decode 通常更容易受到 Memory Bandwidth 限制。

这里有一个重要结论：

**Prefill 和 Decode 对硬件的需求不同，不能仅仅通过增加 Matrix Core 数量来同时解决。**

---

### 二、建议 MorphArc 优先研究四个核心技术方向

| 优先级 | 技术方向                | 核心目标                      |
| --- | ------------------- | ------------------------- |
| P0  | Matrix Compute      | 提高 Prefill 吞吐             |
| P0  | Memory Architecture | 提高 Decode 性能              |
| P0  | Attention Engine    | 优化 KV Cache 访问            |
| P1  | Vector Engine       | 优化 RMSNorm、Softmax、RoPE 等 |

其中， Memory Architecture 甚至应该与 Matrix Compute 放在同等重要的位置。

原因是：

Decode 的性能很大程度上取决于能否快速读取模型权重和 KV Cache。

---

### 三、一个值得研究的 MorphArc 候选架构

先不定具体参数，建立一个逻辑架构：

![图 5：一个值得研究的 MorphArc 候选架构](/assets/img/morpharc/flow-05.svg)

*图：自绘，图 5：一个值得研究的 MorphArc 候选架构。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这里有几个需要进一步研究的设计决策：

1. Matrix Engine 和 Vector Engine 是否共享 SRAM？
2. 是否需要独立的 KV Cache 管理单元？
3. DMA 是否支持异步执行？
4. Scheduler 是否能够同时管理多个 Compute Cluster？
5. 是否需要专门针对 Decode 设计低延迟执行路径？

这些问题都会影响后续的 ISA 和微架构。

---

### 四、特别讨论一个容易被忽视的问题：Decode 的优化

举个例子。

假设一个模型有 70B 参数，采用 BF16 存储。

仅权重就需要：

$$
70B\times 2Bytes=140GB
$$

假设内存带宽为 8TB/s，理论上完整读取一次权重需要：

$$
T=\frac{140GB}{8TB/s}=17.5ms
$$

这是非常粗略的理想估算，实际还受到并行度、缓存、调度和其他开销影响。

但它揭示了一个重要问题：

**对于大模型 Decode，存储带宽可能比计算峰值更重要。**

所以 MorphArc 应该重点研究：

- Weight Streaming
- KV Cache Management
- Paged KV Cache
- Memory Coalescing
- Quantization
- Data Prefetching
- Compute-Memory Overlap

尤其是 Weight Streaming 和 KV Cache Management，应该作为早期架构研究重点。

---

### 五、下一步：确定 MorphArc 的硬件规模与部署形态

现在进入一个真正影响微架构的决策。

假设设计一颗芯片，它可能有三种部署形态：

| 方案 | 形态    | 特点           |
| -- | ----- | ------------ |
| A  | 单芯片   | 适合中小模型、低延迟推理 |
| B  | 多芯片互联 | 适合大模型推理、模型并行 |
| C  | 多芯片集群 | 面向大规模推理服务    |

建议是：

**架构上考虑 B，但第一阶段实现 A。**

也就是：

- 单芯片先完成完整功能闭环。
- 芯片内部预留多个 Compute Cluster。
- 设计统一的片内通信机制。
- 提前考虑多芯片扩展需要的通信抽象。
- 暂时不把复杂的跨芯片一致性和通信机制引入第一版。

这样既能控制工程复杂度，也不会过早锁死架构。

---

#### 六、硬件规模的三种取向

MorphArc 的目标硬件规模有三种取向。

**① 研究型加速器**

重点是架构探索、ISA、编译器和仿真器。硬件规模可以相对抽象，优先把技术闭环做完整。

**② 单卡级 AI 加速器**

模拟一张完整 AI 加速卡，包含计算单元、片上 SRAM、外部显存、DMA、互联等。

**③ 多芯片 AI 系统**

从一开始就考虑多芯片互联、模型并行、分布式 KV Cache 和集群调度。

**建议按 ① → ② → ③ 推进。**

先把架构设计和仿真做扎实，再逐步提高仿真规模。

这里还有一个原则：当前是在做架构探索和软件仿真，不应该过早把某个具体芯片厂商的实现当作标准答案。

应该以工作负载、性能模型和可验证的实验结果来决定架构。

## 5 多芯片并行与部署形态

**单芯片是第一阶段的实现目标，多芯片是从第一天就应该考虑的系统架构目标。**

模型大小与服务 QPS 这两个因素，决定的不只是需要多少芯片，还会影响模型如何切分、
芯片之间如何通信、KV Cache 如何管理，以及整个系统如何调度。

> 面向大模型推理的可扩展异构计算架构，支持从单芯片、单卡、多卡到多节点集群的渐进式扩展。

### 一、为什么需要多芯片？

首先区分三个不同的问题。

##### 1. 模型太大，单芯片放不下

例如一个 70B 参数模型，BF16 权重需要：

$$
70B \times 2Bytes = 140GB
$$

这还没有计算 KV Cache、运行时 Buffer 和其他开销。

如果单芯片只有 64GB 显存，那么就必须考虑模型切分。

##### 2. 模型能够放下，但是吞吐量不够

假设一个芯片可以支持 1000 tokens/s。

业务需要 5000 tokens/s。

那么可以考虑多个芯片并行处理请求。

这涉及数据并行和服务副本扩展。

##### 3. 模型放得下，吞吐也够，但延迟不够好

例如一个请求需要经过 80 层 Transformer。

即使每层计算量不大，整体延迟仍然可能较高。

这时候可以考虑 Tensor Parallel、Pipeline Parallel 等技术。

注意：增加芯片数量并不一定降低延迟。跨芯片通信也有成本。

---

### 二、必须理解三种多芯片并行模式

这是接下来最重要的知识。

#### 2.1 Data Parallelism（DP）

每个芯片都有一份完整的模型副本。

不同芯片处理不同请求。

![图 6：Data Parallelism（DP）](/assets/img/morpharc/flow-06.svg)

*图：自绘，图 6：Data Parallelism（DP）。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

适用场景：

- 模型能够放入单芯片。
- QPS 比较高。
- 请求之间相互独立。
- 希望提高总体吞吐量。

优点是芯片之间几乎不需要进行模型计算同步。

缺点是每颗芯片都要保存完整模型。

#### 2.2 Tensor Parallelism（TP）

把一个 Transformer 层内部的矩阵计算切分到多个芯片。

例如：

$$
Y=XW
$$

将权重切分：

$$
W=[W_1,W_2,W_3,W_4]
$$

每颗芯片计算：

$$
Y_i=XW_i
$$

最后组合结果。

![图 7：Tensor Parallelism（TP）](/assets/img/morpharc/flow-07.svg)

*图：自绘，图 7：Tensor Parallelism（TP）。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这里需要特别注意：

实际 Transformer 的 TP 通常不是简单地在所有矩阵计算后做 Gather。

例如 Column Parallel Linear 可以产生局部输出，Row Parallel Linear 通常需要 All-Reduce。

不同切分方式对应不同通信模式。

TP 的优点：

- 多芯片共同承载一个模型。
- 可以降低单芯片计算负担。
- 能够提高大模型推理能力。

缺点：

- 通信频繁。
- 对芯片互联带宽和延迟要求高。

#### 2.3 Pipeline Parallelism（PP）

将模型不同层放在不同芯片上。

例如一个 80 层 Transformer：

- Chip 0：Layer 0~19
- Chip 1：Layer 20~39
- Chip 2：Layer 40~59
- Chip 3：Layer 60~79

![图 8：Pipeline Parallelism（PP）](/assets/img/morpharc/flow-08.svg)

*图：自绘，图 8：Pipeline Parallelism（PP）。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

优点：

- 可以分散模型权重。
- 不需要每层都进行跨芯片 All-Reduce。
- 可以扩展到更大的模型。

缺点：

- 存在 Pipeline Bubble。
- 芯片间需要传输 Activation。
- Decode 阶段 Batch 较小时，流水线利用率可能不高。

---

### 三、MorphArc 应该如何设计多芯片架构？

采用分层设计。

![图 9：MorphArc 多芯片架构](/assets/img/morpharc/flow-09.svg)

*图：自绘，图 9：MorphArc 多芯片架构。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

建议将系统划分成四个层次：

| 层次      | 主要职责                  |
| ------- | --------------------- |
| Chip    | 计算、片上存储、DMA、执行调度      |
| Board   | 多芯片互联、内存资源组织          |
| Node    | 多卡管理、模型部署、KV Cache 管理 |
| Cluster | 请求路由、负载均衡、全局调度        |

这里有个重要原则：

**不要把多芯片能力全部交给上层 Runtime 实现，硬件本身必须提供合理的通信和同步原语。**

例如：

- Peer-to-Peer DMA
- Send / Receive
- Barrier
- Collective Communication
- Event Synchronization
- Remote Memory Access（视架构需要）

---

### 四、模型大小和 QPS 如何决定芯片数量？

这是部署形态的核心问题。

建议建立一个简单的资源估算模型。

首先考虑三个约束。

##### 1. 模型容量约束

$$
N\_{chips}\geq
\left\lceil
\frac{ModelMemory}{UsableMemoryPerChip}
\right\rceil
$$

例如：

- 模型权重：140GB。
- 单芯片可用于权重的内存：48GB。

那么：

$$
N\_{chips}\geq \lceil 140/48\rceil=3
$$

实际部署还需要考虑切分粒度、KV Cache 和运行时开销，因此可能需要更多芯片。

##### 2. 吞吐量约束

假设：

- 业务需要 10,000 output tokens/s。
- 单芯片在目标模型、目标 Batch 和目标 SLA 下能够提供 1,000 output tokens/s。

那么初步需要：

$$
N\_{chips}\geq \frac{10000}{1000}=10
$$

但这里必须注意：这个公式适用于能够独立扩展的服务副本或经过验证的并行配置，不能直接套用到 TP 的单请求吞吐量。

##### 3. 延迟约束

需要分别计算：

$$
T\_{request}=
T\_{queue}+T\_{prefill}+T\_{decode}+T\_{communication}
$$

对于在线推理，还需要关注：

- TTFT：Time To First Token。
- TPOT：Time Per Output Token。
- E2E Latency：端到端延迟。

不同业务对这些指标的要求不同。

---

### 五、 MorphArc 需要提前考虑一个关键问题：Prefill 和 Decode 分离

这是目前大模型推理系统中很值得研究的方向。

称为：

**Disaggregated Prefill and Decode（PD 分离）**

Prefill 和 Decode 对计算资源的要求不同：

| 阶段      | 主要瓶颈 | 硬件偏好           |
| ------- | ---- | -------------- |
| Prefill | 计算吞吐 | Matrix Compute |
| Decode  | 内存带宽 | Memory System  |

可以考虑将 Prefill 和 Decode 部署到不同的芯片池。

![图 10：MorphArc 需要提前考虑一个关键问题：Prefill 和 Decode 分离](/assets/img/morpharc/flow-10.svg)

*图：自绘，图 10：MorphArc 需要提前考虑一个关键问题：Prefill 和 Decode 分离。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这样可以分别扩展两种资源，减少资源错配。

但它也带来一个重要问题：KV Cache 需要在 Prefill Pool 和 Decode Pool 之间传输。

所以通信网络和 KV Cache 管理会变得非常重要。

MorphArc 应该把 PD 分离作为重要的系统级设计目标，但不一定要在第一版实现。

---

### 六、建议现在增加一个新的设计原则

之前的设计目标主要关注：

- Compute
- Memory
- ISA
- Compiler
- Simulator

现在应该增加：

**Scalability & Interconnect。**

完整架构应该是：

![图 11：建议现在增加一个新的设计原则](/assets/img/morpharc/flow-11.svg)

*图：自绘，图 11：建议现在增加一个新的设计原则（宽图，建议点开图片查看原尺寸）。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

而且仿真器应该支持从单芯片到多芯片的性能建模，否则无法验证扩展效率。

---

### 七、接下来应讨论一个更底层的问题

在正式讨论 ISA 之前，有必要先明确 MorphArc 的**内存架构与计算架构之间的关系**。

因为这是 AI 加速器设计中最核心的矛盾之一：

计算单元的速度越来越快，但数据搬运往往成为瓶颈。

建议下一节深入讨论：

1. HBM、SRAM、Cache、Register File 各自解决什么问题？
2. 为什么 AI 芯片需要大量片上 SRAM？
3. Weight Stationary、Output Stationary、Input Stationary 的区别。
4. GEMM 如何映射到 Systolic Array？
5. 如何针对 Prefill 和 Decode 设计不同的数据流？
6. 多芯片情况下，Memory Hierarchy 应该如何扩展？

**建议是先把 Memory Architecture 讲透，再讨论具体的 Matrix Engine。** 这是避免 MorphArc 最终出现计算能力很强、实际利用率却很低的问题的关键。

## 6 Memory Architecture：存储层次与数据复用

**如何设计一套存储架构，让计算单元始终有足够的数据可用，同时尽可能减少数据搬运的成本？**

这涉及存储层次、数据复用、计算数据流，以及多芯片内存组织。

---

### 一、先建立完整的 Memory Hierarchy

首先看一颗 AI 加速芯片可能具备的存储层次。

从距离计算单元由近到远：

| 存储层次             | 主要作用             | 典型特点        |
| ---------------- | ---------------- | ----------- |
| Register File    | 保存当前计算操作数        | 容量小、延迟低、带宽高 |
| Local SRAM       | 保存 Tile 和中间数据    | 片上高速存储      |
| Shared SRAM / L2 | 多计算单元共享数据        | 容量较大        |
| HBM              | 保存模型权重和 KV Cache | 大容量、高带宽     |
| Host Memory      | 保存数据、模型及其他资源     | 容量大，但访问延迟较高 |

这里先纠正一个容易混淆的概念：

**Register、SRAM、Cache 并不完全是同一层级的替代关系。**

- Register File 通常由硬件显式管理。
- SRAM 是一种存储介质，可以实现 Scratchpad 或 Cache。
- Cache 通常具有自动管理的缓存策略。

对于 AI 加速器，Scratchpad SRAM 非常值得重视。

因为它可以让编译器明确控制数据何时加载、何时使用、何时释放。

#### 1.1 为什么不能全部使用 SRAM？

因为 SRAM 面积成本很高。

如果希望存储一个 70B 模型的 BF16 权重：

$$
70B \times 2 = 140GB
$$

如果全部放进片上 SRAM，芯片面积和制造成本都不可接受。

所以需要分层：

- 大容量数据放 HBM。
- 当前计算需要的数据放 SRAM。
- 正在执行的操作数放 Register。

这其实就是一个数据搬运问题。

---

### 二、理解 AI 芯片最重要的概念：Data Reuse

用 GEMM 来推导。

$$
C\_{M\times N}=A\_{M\times K}B\_{K\times N}
$$

其中：

$$
C\_{ij}=\sum\_{k=0}^{K-1}A\_{ik}B\_{kj}
$$

假设：

- A 有 (M\times K) 个元素。
- B 有 (K\times N) 个元素。
- C 有 (M\times N) 个元素。

朴素计算方式：

```text
for i:
for j:
for k:
C[i,j] += A[i,k] * B[k,j]
```

观察：

一个 (A\_{ik}) 会被不同的 (j) 重复使用。

一个 (B\_{kj}) 会被不同的 (i) 重复使用。

这意味着：

如果每次乘法都从 HBM 读取数据，访存开销会非常大。

希望：

**一个数据从 HBM 搬到 SRAM 后，尽可能多次参与计算。**

这就是 Data Reuse。

---

### 三、Tiling：为什么需要分块计算？

这是现代矩阵计算架构的基础。

假设完整矩阵太大，无法放入 SRAM。

可以把矩阵切成小块：

$$
C\_{tile}=A\_{tile}B\_{tile}
$$

例如：

$$
A: M\times K
$$

$$
B: K\times N
$$

将其分为：

- (A)：(B_M\times B_K)
- (B)：(B_K\times B_N)
- (C)：(B_M\times B_N)

执行过程：

![图 12：Tiling：为什么需要分块计算？](/assets/img/morpharc/flow-12.svg)

*图：自绘，图 12：Tiling：为什么需要分块计算？。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

每次只需要加载局部数据。

通过循环处理不同 Tile，完成整个 GEMM。

#### 3.1 Tiling 如何减少数据搬运？

考虑一个 (B_M\times B_K) 的 A Tile 和一个 (B_K\times B_N) 的 B Tile。

计算量：

$$
FLOPs=2B_MB_NB_K
$$

读取数据量（假设每个元素占 (b) Bytes）：

$$
Bytes=b(B_MB_K+B_KB_N)
$$

暂时不考虑输出写回。

那么：

$$
AI=
\frac{2B_MB_NB_K}
{b(B_MB_K+B_KB_N)}
$$

整理：

$$
AI=
\frac{2B_MB_N}
{b(B_M+B_N)}
$$

可以看到：

增大 Tile 的 M、N 维度，可以提高数据复用效率。

但是 Tile 不能无限增大，因为 SRAM 容量有限。

这就产生了一个非常重要的架构优化问题：

**如何在 SRAM 容量、计算并行度和数据复用之间找到最优平衡？**

这也是后面讨论 Matrix Engine 时必须考虑的事情。

---

### 四、Dataflow：数据应该驻留在哪里？

接下来进入更底层的硬件设计。

同一个 GEMM，可以采用不同的数据流策略。

主要有三种：

#### 4.1 Weight Stationary

权重尽可能驻留在计算单元附近。

计算过程：

- 将 B 加载到 PE。
- A 不断流入。
- PE 使用驻留的 B 完成乘累加。
- 结果逐步累积。

适合权重复用价值高的场景。

#### 4.2 Output Stationary

输出结果尽可能驻留在 PE 的累加寄存器中。

例如：

$$
C\_{ij}=\sum_k A\_{ik}B\_{kj}
$$

PE 持续累加：

$$
C\_{ij}^{(t+1)}
===============

C\_{ij}^{(t)}
+
A\_{ik}B\_{kj}
$$

直到完成 K 维度的计算。

优点是减少中间输出的读写。

#### 4.3 Input Stationary

输入数据尽可能驻留在计算单元附近。

通过复用输入数据，减少重复加载。

三者没有绝对的优劣，取决于具体工作负载和存储层次。

对于 MorphArc，不建议一开始就把整个 Matrix Engine 固定成某一种 Dataflow。

更值得研究的是：

**采用可配置的 Tile-based 数据流架构，通过编译器选择适合当前工作负载的执行方式。**

---

### 五、Systolic Array：为什么矩阵计算喜欢脉动阵列？

这是 AI 芯片设计中非常经典的架构。

Systolic Array 由大量 PE（Processing Element）组成。

每个 PE 执行：

$$
acc \leftarrow acc + a\times b
$$

数据在 PE 之间按照固定方向流动。

例如：

```text
A0 ---> PE00 ---> PE01 ---> PE02
|         |         |
v         v         v
A1 ---> PE10 ---> PE11 ---> PE12
|         |         |
v         v         v
A2 ---> PE20 ---> PE21 ---> PE22
```

它的优势：

1. 数据在计算单元之间直接传递。
2. 减少对共享存储的访问。
3. 数据流规律，容易进行流水线优化。
4. 适合高吞吐矩阵计算。

但它也有缺点：

- 对矩阵尺寸和数据布局有一定要求。
- 小矩阵可能无法充分利用阵列。
- 不同形状的计算任务可能导致 PE 利用率下降。

这对 MorphArc 很重要。

因为 LLM Decode 阶段经常出现 M 很小的 GEMM/GEMV。

如果只设计一个非常大的 Systolic Array，可能出现严重的资源浪费。

因此，建议研究：

- 大规模 Systolic Array。
- 小规模矩阵计算路径。
- Vector Engine。
- 多种 Tile Size。
- 动态资源分配。

---

### 六、最重要的部分：Prefill 和 Decode 的存储架构差异

这是 MorphArc 的核心设计方向之一。

| 特征 | Prefill | Decode |
|---|---|---|
| Token 数量 | 多 | 少 |
| GEMM | 大规模 | 小规模或 GEMV |
| 计算强度 | 通常较高 | 通常较低 |
| 权重访问 | 多 Token 复用 | 每步需要访问权重 |
| KV Cache | 生成并写入 | 历史 KV 持续读取 |
| 主要瓶颈 | 计算吞吐 | 内存带宽、访存效率 |

因此，建议 MorphArc 不要只采用一种固定的数据流。

可以研究两个优化路径：

**Prefill Path**
- 大 Tile。
- 大规模 Matrix Engine。
- 高数据复用。
- 高吞吐。

**Decode Path**
- 小 Batch、高并发。
- 高效 Weight Streaming。
- KV Cache 高带宽访问。
- 低延迟调度。
- 小矩阵计算优化。

这不一定意味着物理上需要两套完全独立的矩阵单元，但需要在架构和调度层面支持不同的执行模式。

---

### 七、多芯片情况下，Memory Architecture 如何扩展？

现在把视角从单芯片提升到多芯片。

这里有三种不同的内存组织方式。

##### 方式一：Local Memory

每颗芯片拥有独立的 HBM。

```text
Chip 0 -> HBM 0
Chip 1 -> HBM 1
Chip 2 -> HBM 2
Chip 3 -> HBM 3
```

优点：
- 本地访存延迟低。
- 带宽容易扩展。
- 架构相对简单。

缺点：
- 需要处理数据切分。
- 远程数据访问成本高。

##### 方式二：Distributed Memory

模型和 KV Cache 分散在多颗芯片上。

每颗芯片管理自己的数据，通过互联网络进行通信。

这适合 TP、PP 等并行策略。

##### 方式三：统一地址空间

对上层软件提供统一的地址空间。

编译器和 Runtime 可以通过统一抽象管理不同芯片的内存。

但需要注意：

**统一地址空间不等于统一访问延迟。**

本地 HBM 和远程 HBM 的访问成本可能差异很大。

因此，倾向于：

物理上采用 Distributed Memory，逻辑上提供统一的内存管理抽象，同时显式暴露数据所在位置、访问成本和通信开销。

这样既能保持扩展性，也不会掩盖硬件实际的性能差异。

---

### 八、对 MorphArc Memory Architecture 的初步建议

综合以上内容，建议先形成以下候选架构：

![图 13：MorphArc Memory Architecture 初步方案](/assets/img/morpharc/flow-13.svg)

*图：自绘，图 13：MorphArc Memory Architecture 初步方案。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

注意，这是一张逻辑架构图，还不是最终微架构。

应后续重点验证：

1. Cluster 是否应该拥有独立 Local SRAM？
2. Shared L2 是否真的有必要？
3. DMA 应该是每个 Cluster 独立，还是全局共享？
4. HBM 带宽如何在不同 Cluster 之间分配？
5. 多芯片通信是否需要独立的通信引擎？

这些问题不能靠经验直接定案，需要结合性能模型。

---

### 九、本阶段最重要的三个结论

1. **Memory Bandwidth 决定数据供给能力，SRAM 和 Register 决定数据复用效率。**
2. **Prefill 和 Decode 的工作负载差异，要求 MorphArc 具备灵活的数据流与调度能力。**
3. **多芯片应该采用分布式物理内存，同时建立统一但具备位置感知能力的内存管理抽象。**

---

### 十、进入下一个问题：MorphArc 应该采用什么样的 Memory Architecture？

先讨论一个架构选择。

假设 MorphArc 有 8 个 Compute Cluster。

每个 Cluster 都需要频繁访问自己的数据，同时也可能访问其他 Cluster 的数据。

有三种设计：

| 方案 | 架构 | 特点 |
|---|---|---|
| A | 每个 Cluster 独立 SRAM | 简单、局部带宽高，但数据共享困难 |
| B | 所有 Cluster 共享 SRAM | 共享方便，但容易产生带宽竞争 |
| C | Local SRAM + Shared SRAM | 兼顾局部数据复用和跨 Cluster 共享 |

**倾向 C。**

还需要进一步讨论一个问题：Shared SRAM 究竟应该做成真正的共享存储，还是采用多个 Bank，通过 NoC 访问？

这会自然引出片上互联（Network-on-Chip，NoC）的设计，也是进入多芯片架构前必须理解的知识。

下一节就可以深入研究：

- SRAM Banking
- Bank Conflict
- Crossbar
- Mesh NoC
- Ring NoC
- Chip-to-Chip Interconnect
- 带宽、延迟与拓扑之间的权衡

这部分对 MorphArc 尤其重要。

## 7 Interconnect Architecture：NoC 与多芯片互联

### 第三阶段：片上互联与多芯片互联（Interconnect Architecture）

这是 MorphArc 从单芯片仿真器走向真正可扩展 AI 加速器的关键。

前面讨论了 Memory Architecture，确定了一个初步方向：

- 每个 Compute Cluster 拥有 Local SRAM。
- 多个 Cluster 可以共享更高层级的 SRAM。
- 芯片拥有本地 HBM。
- 多颗芯片通过高速互联进行通信。
- 软件层提供统一的内存管理抽象，但保留数据位置和访问成本信息。

现在需要回答一个问题：

**当多个计算单元同时访问多个存储单元时，数据究竟通过什么路径传输？**

这就是 Interconnect Architecture 要解决的问题。

---

### 一、为什么需要 NoC？

先从一个简单的架构开始。

假设 MorphArc 有 8 个 Compute Cluster：

![图 14：为什么需要 NoC？](/assets/img/morpharc/flow-14.svg)

*图：自绘，图 14：为什么需要 NoC？。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这里存在一个问题：

8 个 Cluster 都需要访问 Shared SRAM。

假设每个 Cluster 每周期需要传输 32 Bytes：

$$
BW_{total}=8\times32=256 Bytes/Cycle
$$

如果 Shared SRAM 每周期只能提供 128 Bytes：

$$
BW_{required}=256
$$

$$
BW_{available}=128
$$

那么就会产生带宽竞争。

即使计算单元拥有很强的计算能力，也可能因为数据无法及时送达而停顿。

这就是 Interconnect 的第一个任务：

**让多个计算单元能够高效地访问多个存储资源。**

#### 1.1 为什么不能直接用一条总线？

最简单的方法是所有 Cluster 共享一条 Bus。

![图 15：为什么不能直接用一条总线？](/assets/img/morpharc/flow-15.svg)

*图：自绘，图 15：为什么不能直接用一条总线？。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

优点：
- 结构简单。
- 实现成本低。
- 仲裁容易。

缺点：
- 多个请求竞争同一条总线。
- 总带宽受限。
- 扩展性差。

当 Cluster 数量增加时，总线很容易成为瓶颈。

因此，现代多核处理器和 AI 加速器通常会使用更复杂的互联结构。

这就是 Network-on-Chip（NoC）。

---

### 二、NoC 的核心思想

NoC 可以理解为：

**把芯片内部的通信网络设计成一个专门的数据传输系统。**

它不是简单的一条总线，而是由多个 Router、Link 和 Endpoint 构成的网络。

一个典型结构：

![图 16：NoC 的核心思想](/assets/img/morpharc/flow-16.svg)

*图：自绘，图 16：NoC 的核心思想。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这里有几个核心概念。

| 组件 | 作用 |
|---|---|
| Router | 决定数据包下一跳往哪里走 |
| Link | 连接两个 Router |
| Endpoint | 连接计算单元、SRAM 或其他模块 |
| Packet | 网络传输的数据单位 |
| Flow Control | 控制数据发送速度，避免缓冲区溢出 |
| Arbitration | 多个请求竞争资源时决定谁先发送 |

注意：NoC 不一定传输完整的 Tensor。

实际可以将数据组织成 Packet 或 Flit（Flow Control Unit），通过网络分段传输。

#### 2.1 Router 到底做什么？

假设 Cluster 0 想访问 SRAM Bank 3。

请求可能经过：

```text
Cluster 0
|
Router 0
|
Router 1
|
Router 2
|
SRAM Bank 3
```

每个 Router 需要完成：

1. 接收 Packet。
2. 解析目标地址。
3. 查询路由方向。
4. 进行端口仲裁。
5. 将 Packet 转发到下一个 Router。

因此，NoC 的性能不仅取决于 Link 带宽，还取决于 Router 延迟、仲裁机制、拥塞和路由策略。

---

### 三、SRAM Banking：为什么共享 SRAM 需要分 Bank？

这是一个非常值得深入的知识点。

假设有一个 16MB Shared SRAM。

一种实现是：

整个 SRAM 作为一个大的逻辑存储单元。

另一种实现是：

把 SRAM 划分成 16 个 Bank。

每个 Bank：

$$
Capacity=\frac{16MB}{16}=1MB
$$

结构如下：

![图 17：SRAM Banking：为什么共享 SRAM 需要分 Bank？](/assets/img/morpharc/flow-17.svg)

*图：自绘，图 17：SRAM Banking：为什么共享 SRAM 需要分 Bank？。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

为什么要这么做？

因为不同 Bank 可以在一定条件下并行处理不同的访问请求。

例如：

- Cluster 0 访问 Bank 0。
- Cluster 1 访问 Bank 1。
- Cluster 2 访问 Bank 2。
- Cluster 3 访问 Bank 3。

这些请求可以并行执行。

但如果四个 Cluster 都访问 Bank 0，就可能产生 Bank Conflict。

#### 3.1 Bank Conflict

假设：

- SRAM 有 4 个 Bank。
- 每个 Bank 每周期只能接受一个请求。
- 4 个 Cluster 同时访问 Bank 0。

那么：

```text
Cycle 1: Cluster 0 -> Bank 0
Cycle 2: Cluster 1 -> Bank 0
Cycle 3: Cluster 2 -> Bank 0
Cycle 4: Cluster 3 -> Bank 0
```

虽然 SRAM 总共有 4 个 Bank，但实际上只有一个 Bank 在工作。

这说明：

**Bank 数量并不直接决定有效带宽，访问分布也非常重要。**

因此，MorphArc 需要考虑：

- Address-to-Bank Mapping。
- Bank Interleaving。
- Bank Conflict Detection。
- Multi-port SRAM 或多 Bank 并行访问。
- DMA 与 Compute 的访问仲裁。

#### 3.2 Bank Mapping 如何设计？

一个简单的方法是使用地址低位决定 Bank：

$$
BankIndex=Address \bmod N_{banks}
$$

例如有 4 个 Bank：

| Address | Bank |
|---|---|
| 0 | 0 |
| 1 | 1 |
| 2 | 2 |
| 3 | 3 |
| 4 | 0 |
| 5 | 1 |
| 6 | 2 |
| 7 | 3 |

这叫 Interleaving。

但需要注意，真实地址映射通常还要考虑 Cache Line、Burst、访问粒度和 Tensor Layout。

例如，如果连续访问的数据刚好映射到同一个 Bank，就可能产生严重冲突。

所以地址映射是硬件和编译器需要协同优化的地方。

---

### 四、NoC 的几种典型拓扑

这是 MorphArc 最重要的架构选择之一。

介绍四种常见拓扑。

#### 4.1 Crossbar

Crossbar 可以理解为一个多输入、多输出的交换网络。

例如 4×4 Crossbar：

![图 18：Crossbar](/assets/img/morpharc/flow-18.svg)

*图：自绘，图 18：Crossbar。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

特点：

- 任意输入可以连接任意输出。
- 多个不冲突的传输可以并行进行。
- 通信路径短。
- 交换结构复杂度随端口数量增长较快。

对于 N×N Crossbar，交叉连接规模大致为：

$$
O(N^2)
$$

适合：
- 小规模 Cluster。
- 对低延迟要求很高的局部互联。
- 资源规模有限的交换结构。

不太适合直接构建非常大规模的全芯片互联。

#### 4.2 Ring

Ring 是环形网络。

![图 19：Ring](/assets/img/morpharc/flow-19.svg)

*图：自绘，图 19：Ring。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

特点：

- 结构简单。
- 布线相对容易。
- Router 数量增加时，平均通信跳数也会增加。
- 高并发通信可能出现拥塞。

适合：
- 中小规模互联。
- 通信模式相对简单的系统。

#### 4.3 Mesh

Mesh 是二维网格结构。

例如 4×4 Mesh：

![图 20：Mesh](/assets/img/morpharc/flow-20.svg)

*图：自绘，图 20：Mesh。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

优点：

- 结构规则。
- 容易扩展。
- 布线具有较好的局部性。
- 路由相对简单。

缺点：

- 节点间距离不同。
- 边缘和角落节点的通信路径可能较长。
- 需要处理网络拥塞。
- 最短路径不一定意味着全局负载最优。

Mesh 是非常值得 MorphArc 研究的候选方案。

#### 4.4 Torus

Torus 可以理解为 Mesh 在边界增加了环绕连接。

例如：

- 最左边的 Router 与最右边连接。
- 最上边的 Router 与最下边连接。

优点是能够减少部分最远距离通信的跳数。

缺点是布线复杂度增加，特别是物理实现时跨越芯片边缘的连接成本较高。

---

### 五、Crossbar、Ring、Mesh 应该怎么选？

做一个对比：

| 维度 | Crossbar | Ring | Mesh |
|---|---|---|---|
| 结构复杂度 | 高 | 低 | 中 |
| 低延迟能力 | 强 | 取决于距离 | 取决于距离 |
| 扩展能力 | 较弱 | 中等 | 强 |
| 并行通信 | 高 | 受链路限制 | 较高 |
| 布线复杂度 | 高 | 较低 | 中等 |
| 适用规模 | 小规模 | 小中规模 | 中大规模 |

这里有个重要的架构原则：

**NoC 不应该只追求理论峰值带宽，还应该关注真实工作负载下的通信模式。**

例如：

- GEMM：大量规则的局部数据传输。
- All-Reduce：多节点之间的集体通信。
- Attention：KV Cache 读取和数据归约。
- MoE：动态、非均匀的数据交换。

不同任务对 NoC 的要求不同。

---

### 六、MorphArc 应该如何设计片上互联？

现在结合之前确定的架构。

假设 MorphArc 有 8 个 Compute Cluster。

倾向于采用分层互联：

**第一层：Cluster 内部**

Matrix Engine、Vector Engine、Local SRAM 之间使用专用高速通路。

这些路径尽量避免经过全局 NoC。

**第二层：Cluster 之间**

采用 Mesh 或分层 Mesh NoC。

用于：
- Shared SRAM 访问。
- Cluster 间数据交换。
- 计算任务协作。
- DMA 数据传输。

**第三层：Memory Subsystem**

HBM Controller 作为 NoC Endpoint。

多个 Memory Controller 分布在芯片不同位置，减少远距离访问。

一个候选结构：

![图 21：MorphArc 片上互联设计](/assets/img/morpharc/flow-21.svg)

*图：自绘，图 21：MorphArc 片上互联设计（宽图，建议点开图片查看原尺寸）。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这是逻辑拓扑，不代表最终物理布局。

这种设计比所有 Cluster 直接连接一个全局 Crossbar 更值得研究。

---

### 七、进一步深入：NoC 最重要的三个性能指标

现在进入性能建模。

#### 7.1 Bandwidth

链路带宽：

$$
BW=Width\times Frequency
$$

例如：

- Link Width：256 bit。
- Frequency：1GHz。

那么：

$$
BW=256\times10^9 bit/s
$$

换算：

$$
BW=32GB/s
$$

这是单向理论带宽。

如果采用全双工链路，发送和接收可以同时进行，但不能把双向带宽直接当成单方向可用带宽。

#### 7.2 Latency

网络延迟可以粗略分解：

$$
T_{total}=
T_{serialization}
+
T_{router}
+
T_{propagation}
+
T_{queue}
$$

其中：

- Serialization：数据在链路上传输所需时间。
- Router：经过 Router 的处理时间。
- Propagation：物理链路传播延迟。
- Queue：等待网络资源的时间。

例如：

一个 256B Packet，通过 32GB/s 的链路：

$$
T_{serialization}=
\frac{256B}{32GB/s}=8ns
$$

假设经过 4 个 Router，每个 Router 延迟 2ns：

$$
T_{router}=4\times2=8ns
$$

忽略其他开销：

$$
T_{total}=16ns
$$

实际还要考虑链路延迟、流控、排队和协议开销。

#### 7.3 Bisection Bandwidth

这是一个特别重要、但容易被忽视的指标。

它表示：

**将网络划分为两个相等部分时，连接这两部分的链路总带宽。**

例如 4×4 Mesh：

中间可以将网络分成左右两个 4×2 区域。

两部分之间有 4 条横向链路。

假设每条链路单向带宽为 32GB/s：

$$
BW_{bisection}=4\times32=128GB/s
$$

这对于多 Cluster 并行计算非常重要。

因为即使每个 Cluster 的本地带宽很高，如果跨区域通信能力不足，仍然可能成为瓶颈。

---

### 八、从片上 NoC 到多芯片 Interconnect

现在进入 MorphArc 最重要的扩展问题。

片上 NoC 和 Chip-to-Chip Interconnect 不是完全相同的问题。

片上互联通常具有：

- 更短的物理距离。
- 更低的传输延迟。
- 更高的集成度。
- 更容易实现统一时钟或同步机制。

多芯片互联则需要考虑：

- SerDes。
- PHY。
- 信号完整性。
- 链路训练。
- CRC 和错误检测。
- Retry。
- 流控。
- 拓扑和路由。
- 跨芯片同步。

可以把它理解成两个层次：

![图 22：从片上 NoC 到多芯片 Interconnect](/assets/img/morpharc/flow-22.svg)

*图：自绘，图 22：从片上 NoC 到多芯片 Interconnect。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这里需要特别区分：

**Chip-to-Chip 互联不等于远程内存访问。**

它可以传输：

1. Tensor 数据。
2. Activation。
3. All-Reduce 中间结果。
4. KV Cache。
5. 控制消息。
6. DMA 请求。

至于是否支持远程内存 Load/Store，需要单独设计协议和内存语义。

建议 MorphArc 第一阶段优先支持显式通信和 Peer-to-Peer DMA，而不是一开始就引入复杂的硬件缓存一致性。

原因是 AI 加速器的数据流通常可以由编译器和 Runtime 显式管理。

---

### 九、对 MorphArc 的具体架构建议

综合目前的讨论，建议形成以下候选方案：

| 层次 | 推荐设计 | 原因 |
|---|---|---|
| Cluster 内部 | 专用高速数据通路 | 减少全局 NoC 压力 |
| Cluster Local Memory | 独立 SRAM | 提高局部带宽 |
| Shared Memory | 多 Bank SRAM | 支持并行访问 |
| 片上互联 | Mesh NoC | 便于扩展 |
| Memory Controller | 多控制器分布式接入 | 降低集中访问瓶颈 |
| 芯片间互联 | 高速双向 Link | 支持 TP、PP、KV Cache 迁移 |
| 通信机制 | P2P DMA + Collective | 兼顾显式数据搬运和并行计算 |

这只是初步架构建议，还需要性能模型验证。

---

### 十、一个非常重要的设计问题：NoC 应该让编译器感知多少？

这里涉及一个很有意思的软硬件协同问题。

假设编译器准备执行一个 GEMM。

它知道：
- 输入 A 在 Cluster 0。
- 输入 B 在 Cluster 1。
- 输出 C 需要写到 Cluster 2。

如果编译器不了解 NoC，就可能生成大量低效率的数据搬运。

但如果编译器了解：

- SRAM Bank 分布。
- Cluster 拓扑。
- Link 带宽。
- Router 延迟。
- Bank Conflict。
- 网络拥塞情况。

它就可以更合理地决定：

- Tile 放在哪里。
- 哪些数据需要复制。
- 哪些计算应该靠近数据执行。
- 是否需要跨 Cluster 通信。
- 是否值得进行数据重排。

倾向于让 MorphArc 采用：

**Hardware-aware Compiler + Topology-aware Runtime。**

编译器负责静态规划，Runtime 负责动态调度。

这会成为 MorphArc 很有价值的一个技术方向。

---

### 十一、本阶段总结与下一步

目前已经建立了三个层次的架构认知：

| 层次 | 核心技术 | 主要解决的问题 |
|---|---|---|
| Memory Hierarchy | Register、SRAM、HBM | 数据存在哪里 |
| On-chip Interconnect | Bank、Crossbar、Mesh、NoC | 芯片内部数据怎么流动 |
| Chip-to-Chip Interconnect | Link、P2P DMA、Collective | 多芯片之间如何通信 |

核心思想是：

**AI 芯片的性能不仅取决于计算单元有多快，还取决于数据能否以足够低的成本到达计算单元。**

对于 MorphArc，计算、存储和互联必须联合设计。

#### 下一阶段：Matrix Engine 与 Systolic Array 深入设计

建议下一节进入计算架构本身，重点讨论：

1. MAC、FMA、PE 分别是什么？
2. Systolic Array 的数学原理与数据流。
3. 传统 Systolic Array 如何执行 GEMM？
4. Weight Stationary、Output Stationary 的具体实现。
5. Tile Size 如何影响计算阵列利用率？
6. FP16、BF16、FP8、INT8 如何映射到计算单元？
7. 如何针对 Prefill 和 Decode 设计不同的 Matrix Engine？
8. 多个 Matrix Engine 如何组织成 Compute Cluster？

最后会尝试设计一版 MorphArc Matrix Engine，并建立数学性能模型。

**建议下一步重点研究 Systolic Array，不只是了解它是什么，而是从 PE 的内部结构开始，一步一步推导整个矩阵计算阵列。**

## 8 计算架构：Matrix Engine、Dataflow 与 Transformer 映射

目标是最终回答：

**MorphArc 应该采用什么样的 PE、多少个 MAC、什么样的阵列规模、数据流和计算精度，才能同时兼顾 LLM Prefill 与 Decode？**

### 第四阶段：Matrix Engine 与 Systolic Array

#### 4.1 首先理解三个基本概念：MAC、FMA、PE

这三个概念是矩阵计算硬件的基础。

##### MAC：Multiply-Accumulate

MAC 表示乘累加：

$$
acc \leftarrow acc + a\times b
$$

例如：

$$
acc=2+3\times4=14
$$

在矩阵乘法中：

$$
C_{ij}=\sum_{k=0}^{K-1}A_{ik}B_{kj}
$$

本质上就是反复执行 MAC。

如果一个计算单元每周期完成一次 MAC，那么：

- 乘法：1 FLOP
- 加法：1 FLOP
- 合计：2 FLOPs

因此，一个 MAC Unit 在每周期完成一次乘累加时，理论吞吐量是 2 FLOPs/Cycle。

##### FMA：Fused Multiply-Add

FMA 是融合乘加：

$$
result=a\times b+c
$$

它与普通乘加的区别在于浮点舍入。

普通操作：

$$
t=round(a\times b)
$$

$$
result=round(t+c)
$$

FMA：

$$
result=round(a\times b+c)
$$

FMA 只进行一次最终舍入，通常数值精度更

##### PE：Processing Element

PE 是计算阵列中的基本计算单元。

一个典型 PE 可以包含：

![图 23：PE：Processing Element](/assets/img/morpharc/flow-23.svg)

*图：自绘，图 23：PE：Processing Element。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

它通常包含：

- Multiplier
- Adder
- Accumulator Register
- 数据输入与输出接口
- 控制逻辑

注意：PE 不一定只包含一个 MAC，也可能包含多个 MAC，具体取决于架构设计。

---

### 4.2 为什么需要 Systolic Array？

先看普通 GEMM：

$$
C=AB
$$

其中：

$$
A\in R^{M\times K}
$$

$$
B\in R^{K\times N}
$$

$$
C\in R^{M\times N}
$$

直接计算需要反复访问 A 和 B。

如果每个 MAC 都从共享 SRAM 读取数据：

- 需要大量存储端口。
- 需要复杂的互联。
- 访存带宽需求非常高。
- 数据重复搬运严重。

Systolic Array 的核心思想是：

**让数据在计算单元之间按照预定路径流动，计算单元接收到数据后立即计算，再将数据传递给相邻计算单元。**

这样可以充分利用局部通信，减少对共享存储的访问。

#### 4.3 从一个 2×2 Systolic Array 开始推导

假设：

$$
A=
\begin{bmatrix}
a_{00}&a_{01}\\
a_{10}&a_{11}
\end{bmatrix}
$$

$$
B=
\begin{bmatrix}
b_{00}&b_{01}\\
b_{10}&b_{11}
\end{bmatrix}
$$

那么：

$$
C=AB
$$

展开：

$$
C_{00}=a_{00}b_{00}+a_{01}b_{10}
$$

$$
C_{01}=a_{00}b_{01}+a_{01}b_{11}
$$

$$
C_{10}=a_{10}b_{00}+a_{11}b_{10}
$$

$$
C_{11}=a_{10}b_{01}+a_{11}b_{11}
$$

建立一个 2×2 PE 阵列：

```text
B0        B1
|         |
v         v
A0 --> PE00 ---> PE01
|         |
v         v
A1 --> PE10 ---> PE11
```

更准确地说，使用：

- A 从左向右传播。
- B 从上向下传播。
- 每个 PE 执行 MAC。
- 部分和保存在 PE 内部的 Accumulator。

PE 的计算：

$$
PE_{ij}:
acc_{ij}\leftarrow acc_{ij}+A_{ik}B_{kj}
$$

这里最重要的是：A 和 B 必须在正确的周期到达对应的 PE。

因此需要对输入数据进行时间错位（Skewing）。

#### 4.4 为什么需要 Skewing？

假设希望：

- PE00 在 Cycle 1 使用 $a_{00},b_{00}$。
- PE01 在 Cycle 2 使用 $a_{00},b_{01}$。
- PE10 在 Cycle 2 使用 $a_{10},b_{00}$。
- PE11 在 Cycle 3 使用 $a_{10},b_{01}$。

因此：

A 的输入需要按行错位。

B 的输入需要按列错位。

例如：

| Cycle | A 输入 | B 输入 |
|---|---|---|
| 1 | A 第 0 行第 0 项 | B 第 0 列第 0 项 |
| 2 | A 第 0 行第 1 项 | B 第 0 列第 1 项 |
| 3 | A 第 1 行第 0 项 | B 第 1 列第 0 项 |

这张表是输入数据的概念性示意，不是完整的 2×2 阵列时序表。实际还需要考虑每个 PE 的传播延迟和 K 维度迭代。

这里先记住一个核心思想：

**Systolic Array 不是简单地把很多 MAC 摆在一起，而是通过数据的空间传播和时间调度，实现高效的矩阵计算。**

---

### 4.5 进一步理解 Output Stationary

先研究 Output Stationary，因为它比较容易理解。

每个 PE 负责一个输出元素：

$$
C_{ij}
$$

在整个 K 维度计算期间，部分和一直保存在 PE 的本地 Accumulator 中。

例如：

$$
C_{00}=a_{00}b_{00}+a_{01}b_{10}+a_{02}b_{20}
$$

计算过程：

```text
Cycle 1:
acc00 = a00 * b00

Cycle 2:
acc00 = acc00 + a01 * b10

Cycle 3:
acc00 = acc00 + a02 * b20
```

这样就不需要每次计算都将中间结果写回 SRAM。

对于 MorphArc，这有一个直接意义：

**Accumulator 的数量、精度和容量，会直接影响 Matrix Engine 的架构。**

尤其是低精度输入、高精度累加：

例如：

$$
FP16\times FP16 \rightarrow FP32\ Accumulate
$$

这是值得优先支持的计算模式。

---

### 4.6 Systolic Array 的性能如何计算？

假设：

- 阵列大小为 $N\times N$。
- 每个 PE 每周期完成一次 MAC。
- 时钟频率为 $f$。

那么：

MAC 数量：

$$
N_{MAC}=N^2
$$

峰值计算吞吐：

$$
PeakFLOPS=2N^2f
$$

例如：

一个 32×32 阵列，频率 1GHz。

$$
PeakFLOPS=2\times32^2\times1GHz
$$

$$
=2.048TFLOPS
$$

注意，这是假设每个 PE 每周期完成一次 MAC 的理论峰值。

如果 MorphArc 使用多精度、多 MAC PE 或更复杂的阵列结构，公式需要相应调整。

---

### 4.7 为什么大阵列不一定更好？

假设设计两个阵列：

| 参数 | 方案 A | 方案 B |
|---|---:|---:|
| 阵列规模 | 32×32 | 128×128 |
| MAC 数量 | 1,024 | 16,384 |
| 相对峰值算力 | 1× | 16× |

看起来 B 非常强。

但如果执行一个只有 16×16 的矩阵计算：

方案 A 可以相对充分地利用资源。

方案 B 可能只有一小部分 PE 工作。

这就是阵列利用率问题。

可以定义：

$$
Utilization=
\frac{ActualOperations}
{PeakOperations}
$$

对于 MorphArc，不能只追求峰值算力。

应该同时研究：

- 大规模矩阵的利用率。
- 小 Batch GEMM 的利用率。
- GEMV 的执行效率。
- 不规则矩阵的执行效率。
- 不同数据精度的利用率。

这也是为什么倾向于采用多个可独立调度的 Matrix Engine，而不是一个无限扩大的单体阵列。

---

### 4.8 Prefill 和 Decode 应该采用不同的 Matrix Engine 吗？

这是 MorphArc 非常重要的架构决策。

的初步建议：

| 维度 | Prefill | Decode |
|---|---|---|
| 主要计算 | 大规模 GEMM | 小规模 GEMM / GEMV |
| 阵列需求 | 大阵列 | 小粒度、高并发 |
| 数据复用 | 高 | 权重流式读取 |
| 主要瓶颈 | 计算吞吐 | 内存带宽 |
| 优化方向 | 大 Tile | 小 Batch、高效访存 |

倾向于：

采用共享 Matrix Compute 基础设施，但支持不同粒度的执行模式。

例如：

- 多个 PE 子阵列可以独立执行小矩阵任务。
- 多个子阵列可以组合执行大矩阵任务。
- 支持不同 Tile Size。
- 支持不同的数据精度。
- 支持与 DMA 异步协作。

这样可以避免完全独立建设 Prefill 和 Decode 两套计算硬件。

---

### 4.9 MorphArc Matrix Engine 候选设计

结合前面的讨论，建议先建立以下逻辑结构：

![图 24：MorphArc Matrix Engine 候选设计](/assets/img/morpharc/flow-24.svg)

*图：自绘，图 24：MorphArc Matrix Engine 候选设计。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这里有几个值得深入研究的设计：

1. PE Array 是固定大小还是可组合？
2. Accumulator 是每个 PE 独立，还是共享？
3. Matrix Scheduler 如何分配 Tile？
4. DMA 是否支持 Double Buffering？
5. FP16、BF16、FP8、INT8 是否共享同一套 MAC？
6. 不同精度是否会影响阵列吞吐量？

这些问题都需要进入下一层微架构设计。

---

### 十、这一阶段的核心结论

目前已经建立了 Matrix Engine 的基础认知：

| 概念 | 核心意义 |
|---|---|
| MAC | 矩阵计算的基本操作 |
| FMA | 高效融合乘加 |
| PE | 基本计算单元 |
| Systolic Array | 利用数据流动实现高效矩阵计算 |
| Output Stationary | 将部分和保存在 PE 内 |
| Tiling | 通过分块提高数据复用 |
| Utilization | 衡量计算资源实际利用率 |

对于 MorphArc，目前倾向于：

- 采用可扩展的 Systolic Array。
- 支持多种数据精度。
- 采用 Output Stationary 作为重要候选数据流。
- 支持多个子阵列独立执行。
- 与 Local SRAM、DMA 紧密协同。
- 针对 Prefill 和 Decode 提供不同执行策略。

这些是待验证的设计方向，不是已经定型的架构。

---

### 十一、下一步：需要深入两个关键设计问题

建议下一节先不急着讨论具体的 128×128 或 256×256 阵列。

先把两个问题讲透：

**问题一：Systolic Array 的三种 Dataflow 到底有什么本质区别？**

需要从 PE 的数据寄存器、数据传播方向、Accumulator 位置和 SRAM 访问量出发，真正理解：

- Weight Stationary
- Output Stationary
- Input Stationary

**问题二：一个 PE 内部究竟应该包含什么？**

深入研究：
- Multiplier。
- Accumulator。
- Pipeline Register。
- Operand Buffer。
- 数据精度转换。
- FP16/BF16/FP8/INT8 计算路径。

应先解决 Dataflow 的本质差异，再讨论 PE 内部结构。

因为**Dataflow 决定数据如何流动，PE 决定数据如何计算**。两者结合起来，才构成真正的 Matrix Engine。

这一节直接影响 MorphArc 的 Matrix Engine 如何设计。

今天重点解决两个问题：

1. Weight Stationary、Output Stationary、Input Stationary 的本质区别。
2. 如何从 Dataflow 推导 PE 的内部结构。

最终应建立一个认识：**Systolic Array 的核心竞争力不是 MAC 数量，而是如何组织数据在空间和时间上的流动。**

### 第四阶段（二）：Systolic Array 的 Dataflow 深入解析

#### 一、先建立统一的数学模型

仍然从 GEMM 开始：

$$
C=AB
$$

其中：

$$
A\in \mathbb{R}^{M\times K}
$$

$$
B\in \mathbb{R}^{K\times N}
$$

$$
C\in \mathbb{R}^{M\times N}
$$

每个输出元素：

$$
C_{ij}=\sum_{k=0}^{K-1}A_{ik}B_{kj}
$$

展开：

$$
C_{ij}=A_{i0}B_{0j}+A_{i1}B_{1j}+\cdots+A_{i,K-1}B_{K-1,j}
$$

这里有三种数据：

- A：左矩阵。
- B：右矩阵。
- C：输出矩阵。

每个 MAC 执行：

$$
acc \leftarrow acc+A_{ik}B_{kj}
$$

问题是：

**A、B、C 三种数据，应该让谁驻留在 PE 内部？谁在 PE 之间流动？谁需要频繁访问 SRAM？**

这就是 Dataflow 的核心。

---

### 二、Output Stationary：输出驻留

这是最容易理解的一种。

#### 2.1 核心思想

每个 PE 负责计算一个输出元素：

$$
PE_{ij}\rightarrow C_{ij}
$$

计算过程中，部分和一直保存在 PE 内部。

例如：

$$
C_{00}=A_{00}B_{00}+A_{01}B_{10}+A_{02}B_{20}
$$

执行过程：

```text
Cycle 1:
acc00 = A00 * B00

Cycle 2:
acc00 = acc00 + A01 * B10

Cycle 3:
acc00 = acc00 + A02 * B20
```

注意：

Accumulator 始终在 PE 内部，不需要每次 MAC 后写回 SRAM。

#### 2.2 架构图

假设有一个 2×2 PE 阵列：

逻辑上：

```text
B0           B1
|            |
v            v
A0 -------> PE00 --------> PE01
|            |
A1 -------> PE10 --------> PE11
|            |
v            v
```

每个 PE 内部保存自己的 Accumulator。

数据通过 PE 之间传递。

#### 2.3 优点

1. 中间结果不需要反复写回 SRAM。
2. 适合矩阵乘法。
3. PE 的控制逻辑比较简单。
4. 容易实现规则的 MAC 流水线。

#### 2.4 缺点

输出矩阵的大小决定需要多少个 Accumulator。

例如：

$$
C\in\mathbb{R}^{128\times128}
$$

如果每个 PE 负责一个输出元素，就需要 16,384 个 Accumulator。

这可能带来较大的寄存器面积和资源压力。

另外，当矩阵尺寸不匹配阵列规模时，仍然会产生 PE 利用率问题。

---

### 三、Weight Stationary：权重驻留

#### 3.1 核心思想

让权重矩阵 B 尽可能驻留在 PE 内部。

考虑：

$$
C=AB
$$

对于一个固定权重：

$$
B_{kj}
$$

它需要与不同的：

$$
A_{ik}
$$

相乘。

因此，权重可以被多个输入数据重复使用。

例如：

$$
C_{0j}=A_{00}B_{0j}+A_{01}B_{1j}
$$

$$
C_{1j}=A_{10}B_{0j}+A_{11}B_{1j}
$$

同一个 $B_{0j}$ 会参与多个输出的计算。

如果把它保存在 PE 内部，就可以减少重复加载。

#### 3.2 架构思路

![图 25：架构思路](/assets/img/morpharc/flow-25.svg)

*图：自绘，图 25：架构思路。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

每个 PE 保存一部分权重。

Activation 不断输入，与驻留的权重执行 MAC。

#### 3.3 优点

- 权重可以被重复使用。
- 减少权重加载次数。
- 对权重复用率高的工作负载有利。

#### 3.4 缺点

- 权重需要占用 PE 内部存储资源。
- 权重更新或切换时需要重新加载。
- 如果权重复用率低，收益有限。

##### 对 MorphArc 的意义

LLM Decode 阶段有一个非常重要的特征：

每生成一个 Token，都需要执行模型各层的权重计算。

同一批请求、多个 Token 或多个请求之间，权重可以被重复使用。

因此，Weight Stationary 对 MorphArc 的 Decode 优化值得重点研究。

但需要注意：如果模型权重远大于片上 SRAM，权重驻留只能在 Tile 或局部工作集范围内实现，不可能把整个模型都放在 PE 内部。

---

### 四、Input Stationary：输入驻留

#### 4.1 核心思想

让输入矩阵 A 尽可能驻留在 PE 附近。

考虑：

$$
C=AB
$$

固定一个输入：

$$
A_{ik}
$$

它会与多个：

$$
B_{kj}
$$

相乘，生成不同的输出元素。

因此，可以让 A 在 PE 内部重复使用。

#### 4.2 架构思路

![图 26：架构思路](/assets/img/morpharc/flow-26.svg)

*图：自绘，图 26：架构思路。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

输入驻留，权重流动，计算结果被输出或累积。

#### 4.3 优点

- 可以减少输入数据的重复加载。
- 适合输入数据具有较高复用率的任务。

#### 4.4 缺点

- 需要考虑输入数据的分发和保存。
- 数据流组织可能比较复杂。
- 不同矩阵尺寸下可能需要重新规划。

---

### 五、三种 Dataflow 的本质区别

现在把它们放在一起。

| 对比 | Weight Stationary | Output Stationary | Input Stationary |
|---|---|---|---|
| 驻留对象 | 权重 B | 输出累加值 C | 输入 A |
| 流动对象 | A、部分输出 | A、B | B、部分输出 |
| 主要优化目标 | 减少权重搬运 | 减少部分和搬运 | 减少输入搬运 |
| 典型优势 | 权重复用 | 输出累加效率高 | 输入复用 |
| 主要代价 | 权重加载与存储 | Accumulator 资源 | 输入分发与存储 |

但这里要强调一个更深层的观点：

**Dataflow 不是简单决定哪种数据放进寄存器，而是决定整个计算过程中，数据在 PE、SRAM 和外部内存之间如何流动。**

真实架构可能混合多种 Dataflow。

例如：

- PE 内部采用 Output Stationary。
- SRAM 层采用 Weight Stationary。
- DMA 采用 Double Buffering。
- 不同 Tile 使用不同数据布局。

这比简单地给整个芯片贴一个 Dataflow 标签更准确。

---

### 六、一个更重要的问题：数据搬运成本如何计算？

假设计算一个 GEMM：

$$
C_{M\times N}=A_{M\times K}B_{K\times N}
$$

每个元素占用 $b$ Bytes。

理论上：

A 需要读取：

$$
MKb
$$

B 需要读取：

$$
KNb
$$

C 需要写入：

$$
MNb
$$

如果不考虑缓存复用，总数据搬运量：

$$
Bytes=b(MK+KN+MN)
$$

但实际不同 Dataflow 会改变数据在不同存储层级之间的搬运量。

例如：

Output Stationary 能减少部分和在 PE 与 SRAM 之间的反复传输。

Weight Stationary 能减少权重在计算期间的重复加载。

因此，应该比较的不只是 HBM Traffic，还包括：

- HBM ↔ SRAM。
- SRAM ↔ PE。
- PE ↔ PE。
- Accumulator ↔ SRAM。

对于 MorphArc，建议未来建立一个分层 Traffic Model，而不是只计算总访存量。

---

### 七、从 Dataflow 进入 PE 内部设计

现在来回答第二个问题。

一个真正的 PE 应该包含哪些硬件？

建议先采用下面这个候选结构：

![图 27：从 Dataflow 进入 PE 内部设计](/assets/img/morpharc/flow-27.svg)

*图：自绘，图 27：从 Dataflow 进入 PE 内部设计。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

具体模块：

| 组件 | 作用 |
|---|---|
| Input Register | 暂存输入操作数 |
| Weight Register | 暂存权重 |
| Multiplier | 执行乘法 |
| Accumulator Adder | 执行累加 |
| Accumulator Register | 保存部分和 |
| Forwarding Register | 将数据传给相邻 PE |
| Control Logic | 控制计算与数据流 |

这里有一个很重要的设计问题：

**Accumulator 应该使用什么精度？**

例如：

$$
FP16\times FP16\rightarrow FP32
$$

输入是 FP16，乘法结果和累加使用 FP32 精度。

这样可以减少累加过程中的数值误差。

同样：

$$
BF16\times BF16\rightarrow FP32
$$

也是常见方案。

对于 FP8：

$$
FP8\times FP8\rightarrow FP32
$$

通常也会使用更高精度的累加。

对于 INT8：

$$
INT8\times INT8\rightarrow INT32
$$

使用 INT32 累加。

这意味着 PE 内部不能只设计一个简单的乘法器，还要考虑多精度计算路径。

---

### 八、对 MorphArc 的初步 Dataflow 设计建议

结合确定的优先级：

- 专用 AI Accelerator。
- 大模型推理优先。
- Prefill > Decode 的重要性需要结合具体业务评估，但两者都必须支持。
- 未来支持多芯片。

采用以下设计方向：

| 层次 | 建议 |
|---|---|
| PE 内部 | 支持本地 Accumulator |
| Matrix Array | 以 Output Stationary 为基础候选 |
| SRAM 层 | 支持权重和输入 Tile 复用 |
| DMA | 支持异步搬运和 Double Buffering |
| Scheduler | 支持不同 Tile 与数据流配置 |
| Decode | 支持小粒度计算和高效权重流式读取 |
| Prefill | 支持大规模阵列和高吞吐执行 |

暂时不建议 MorphArc 在第一版实现完全动态的任意 Dataflow。

因为控制逻辑和验证复杂度可能很高。

更合理的方式是：

先实现一种经过验证的高效 Dataflow，再逐步扩展。

---

### 九、接下来要解决一个真正影响芯片性能的问题

至此已理解数据流。

但还没有回答：

**为什么有些 Systolic Array 的计算利用率很低？**

这就涉及三个重要问题：

1. PE 阵列规模和 Tile Size 的关系。
2. K 维度流水线填充与排空（Pipeline Fill/Drain）。
3. 小矩阵、非对齐矩阵和 Decode GEMV 的计算效率。

建议下一节专门做一个数学推导：

以 16×16、32×32、64×64 Systolic Array 为例，计算不同 GEMM 尺寸下的：

- 理论峰值算力。
- 实际 MAC 数量。
- Pipeline Fill/Drain 开销。
- PE Utilization。
- Padding 浪费。
- 不同 Tile Size 的性能差异。

最终要得到一个结论：

**MorphArc 应该选择一个大阵列，还是多个可组合的小阵列？**

这会直接影响 Matrix Engine 的物理组织方式，也是从算法原理走向微架构设计的重要一步。

今天进入一个真正影响 MorphArc 微架构设计的问题：

### 第四阶段（三）：Systolic Array 的性能效率与阵列规模设计

前面已经理解了：
- MAC、FMA、PE。
- Systolic Array 的基本原理。
- Weight Stationary、Output Stationary、Input Stationary。
- PE 内部的基本组成。

现在要回答一个更实际的问题：

**为什么一个拥有大量 MAC 的 Matrix Engine，实际运行 GEMM 时可能只有很低的计算利用率？**

以及：

**MorphArc 应该采用一个大型 Systolic Array，还是多个小型、可组合的 Systolic Array？**

这次从数学模型出发，一步一步推导。

---

### 一、先理解 Systolic Array 的三个性能损耗

假设有一个 $N\times N$ 的 Systolic Array。

每个 PE 每周期完成一次 MAC。

理论峰值：

$$
PeakMAC=N^2
$$

$$
PeakFLOPS=2N^2f
$$

例如，64×64 阵列：

$$
N_{MAC}=64\times64=4096
$$

假设频率为 1GHz：

$$
PeakFLOPS=2\times4096\times10^9
$$

$$
=8.192TFLOPS
$$

但这是理想峰值。

真实执行时存在三个损耗。

##### 1. Spatial Underutilization

空间利用率不足。

例如，64×64 阵列执行一个 16×16 GEMM。

实际上只有：

$$
16\times16=256
$$

个 PE 有工作。

总 PE 数量：

$$
64\times64=4096
$$

空间利用率：

$$
U_{spatial}=\frac{256}{4096}=6.25\%
$$

这是第一个问题。

##### 2. Pipeline Fill / Drain

即使所有 PE 都参与计算，也不是所有 PE 从第一个周期开始就能同时工作。

数据需要逐步进入阵列。

以二维 Systolic Array 为例：

- 第一行需要等待数据进入。
- 第一列也需要等待数据进入。
- 数据经过相邻 PE 传播。
- 计算完成后还需要等待结果输出。

这就是 Pipeline Fill 和 Drain。

##### 3. Padding Waste

实际矩阵尺寸可能不能整除阵列大小。

例如：

$$
M=70,\quad N=70
$$

而阵列大小为：

$$
64\times64
$$

需要将矩阵切成：

- 一个完整的 64×64 Tile。
- 一个 6×64 Tile。
- 一个 64×6 Tile。
- 一个 6×6 Tile。

如果硬件不能有效屏蔽无效 PE，就会产生大量浪费。

---

### 二、推导 Systolic Array 的执行周期

这是本节最重要的数学部分。

考虑 Output Stationary 架构：

$$
C=AB
$$

其中：

$$
A\in R^{M\times K}
$$

$$
B\in R^{K\times N}
$$

$$
C\in R^{M\times N}
$$

使用一个 $M\times N$ 的 PE 阵列。

每个 PE 计算：

$$
C_{ij}=\sum_{k=0}^{K-1}A_{ik}B_{kj}
$$

假设：

- A 从左向右传播。
- B 从上向下传播。
- 每次传播需要一个周期。
- 每个 PE 每周期执行一次 MAC。
- 输入按照行、列进行适当的 Skewing。

那么：

第一个 PE 开始计算的时间：

$$
T_{start}=0
$$

第 $i$ 行、第 $j$ 列 PE 开始计算的时间：

$$
T_{ij}=i+j
$$

这里采用零基索引。

每个 PE 需要完成 K 次 MAC。

因此，最后一个 PE 完成计算的时间：

$$
T_{last}=(M-1)+(N-1)+(K-1)
$$

总执行周期：

$$
\boxed{T_{cycles}=K+M+N-2}
$$

这个公式假设输入和输出采用标准二维脉动传播方式，不考虑额外的 SRAM 加载、DMA 和输出回写开销。

#### 2.1 举个例子

假设：

$$
M=N=4,\quad K=4
$$

执行周期：

$$
T=4+4+4-2=10
$$

也就是说：

一个 4×4 的 PE 阵列完成 4×4×4 的 GEMM，需要 10 个周期。

理论 MAC 数量：

$$
MAC=4\times4\times4=64
$$

阵列每周期峰值：

$$
PeakMAC=16
$$

理论最少周期：

$$
T_{ideal}=\frac{64}{16}=4
$$

实际需要 10 个周期。

所以计算利用率：

$$
U=\frac{64}{16\times10}=40\%
$$

为什么只有 40%？

因为阵列需要时间填充、执行计算，再逐渐排空。

这就是 Systolic Array 的 Pipeline Overhead。

---

### 三、推导 PE Utilization 公式

现在推广到一般情况。

一个 $M\times N$ 的阵列：

总 PE 数量：

$$
N_{PE}=MN
$$

每个 PE 每周期最多完成一次 MAC。

因此，整个阵列每周期最多完成：

$$
PeakMAC=MN
$$

实际需要完成：

$$
ActualMAC=MNK
$$

执行周期：

$$
T=K+M+N-2
$$

因此：

$$
U=\frac{ActualMAC}{PeakMAC\times T}
$$

代入：

$$
U=\frac{MNK}{MN(K+M+N-2)}
$$

最终：

$$
\boxed{
U=\frac{K}{K+M+N-2}
}
$$

这个公式非常重要。

它告诉：

**对于完整填充的阵列，K 越大，Pipeline Fill/Drain 的相对开销越小，利用率越高。**

例如：

| 阵列规模 | K=16 | K=64 | K=256 |
|---|---:|---:|---:|
| 16×16 | 36.4% | 68.1% | 89.5% |
| 32×32 | 21.6% | 50.8% | 80.6% |
| 64×64 | 11.9% | 33.7% | 67.7% |

这里假设 M、N 与阵列尺寸相同。

可以看出：

对于相同的 K，阵列越大，Pipeline Fill/Drain 的相对开销越明显。

但这并不意味着大阵列没有价值。

对于大型 GEMM，大阵列可以带来更高的总吞吐量。

---

### 四、阵列尺寸与 Tile Size 的关系

现在考虑一个真实问题。

假设 MorphArc 有一个 64×64 Systolic Array。

但输入矩阵是：

$$
A_{128\times128}
$$

$$
B_{128\times128}
$$

可以把它切分成：

$$
4\times(64\times64)
$$

个输出 Tile？

准确来说，输出矩阵被划分为：

$$
\frac{128}{64}\times\frac{128}{64}=4
$$

个输出 Tile。

每个输出 Tile 需要遍历：

$$
\frac{K}{64}=2
$$

个 K Tile。

所以总共需要执行：

$$
4\times2=8
$$

次 Tile 计算。

对于每个 Tile：

$$
T=64+64+64-2=190
$$

理想情况下，总周期：

$$
T_{total}=8\times190=1520
$$

这里假设 Tile 顺序执行，不考虑双缓冲、DMA 重叠和多阵列并行。

这就引出了一个重要问题：

**Tile Size 不仅影响数据复用，还影响计算阵列的实际利用率。**

---

### 五、实际比较一下 16×16、32×32、64×64

假设 MorphArc 需要执行：

$$
C_{64\times64}=A_{64\times64}B_{64\times64}
$$

$$
K=64
$$

考虑三种架构。

##### 方案 A：16×16

需要：

$$
4\times4=16
$$

个输出 Tile。

每个 Tile 执行周期：

$$
T=64+16+16-2=94
$$

总周期：

$$
T_{total}=16\times94=1504
$$

##### 方案 B：32×32

需要：

$$
2\times2=4
$$

个输出 Tile。

每个 Tile：

$$
T=64+32+32-2=126
$$

总周期：

$$
T_{total}=4\times126=504
$$

##### 方案 C：64×64

只需要一个 Tile。

执行周期：

$$
T=64+64+64-2=190
$$

比较：

| 阵列规模 | PE 数量 | Tile 数量 | 总周期 |
|---|---:|---:|---:|
| 16×16 | 256 | 16 | 1504 |
| 32×32 | 1024 | 4 | 504 |
| 64×64 | 4096 | 1 | 190 |

从绝对执行时间看，64×64 最快。

但是注意：

64×64 的硬件资源是 16×16 的 16 倍。

所以还需要考虑：

- 芯片面积。
- 功耗。
- SRAM 带宽。
- 实际工作负载分布。
- 并发任务数量。

这就是为什么不能只根据单个 GEMM 的执行时间决定阵列大小。

---

### 六、Decode 为什么对大型 Systolic Array 不友好？

现在回到 MorphArc 最核心的目标：LLM 推理。

考虑 Decode 阶段：

$$
Y_{1\times D}=X_{1\times D}W_{D\times N}
$$

其中：

$$
M=1
$$

如果采用传统二维 Systolic Array：

M 方向只有一行数据。

假设阵列为：

$$
64\times64
$$

那么最多只有 64 个 PE 可以对应这一行输出，其他行方向的 PE 无法充分参与。

粗略空间利用率：

$$
U_{spatial}=\frac{1\times64}{64\times64}
$$

$$
=\frac{1}{64}
$$

也就是：

$$
1.5625\%
$$

这还没有考虑 Pipeline Overhead。

这说明传统二维 Systolic Array 并不天然适合单 Token、低 Batch 的 Decode。

当然，可以通过以下方式改善：

1. 多请求 Batch 化。
2. 多 Token 并行。
3. 将多个独立 GEMV 映射到不同子阵列。
4. 采用更灵活的向量计算路径。
5. 设计专门的小矩阵执行模式。

这里有一个非常重要的结论：

**Decode 的低利用率问题，不应该简单通过增加 Systolic Array 数量解决。**

更应该考虑计算组织方式和内存带宽。

---

### 七、MorphArc 应该采用一个大阵列还是多个小阵列？

现在终于可以讨论架构决策了。

有三种方案。

#### 方案 A：单一大型 Systolic Array

例如：

```text
MorphArc
|
+-- 128×128 Systolic Array
```

优点：

- 大型 GEMM 吞吐高。
- 数据流规则。
- 控制逻辑相对集中。

缺点：

- 小矩阵利用率低。
- Decode 适应性差。
- 资源难以灵活分配。

#### 方案 B：多个独立小阵列

例如：

```text
MorphArc
|
+-- 4 × (32×32 Systolic Array)
```

优点：

- 支持多个任务并行。
- 小矩阵利用率更容易提高。
- 资源调度灵活。
- 适合多请求推理。

缺点：

- 多个阵列需要更多调度逻辑。
- SRAM 和 DMA 可能成为共享瓶颈。
- 大矩阵需要考虑跨阵列数据分配。

#### 方案 C：可组合式阵列

这是最推荐 MorphArc 重点研究的方向。

![图 28：方案 C：可组合式阵列](/assets/img/morpharc/flow-28.svg)

*图：自绘，图 28：方案 C：可组合式阵列。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

它可以支持：

**模式一：独立执行**

四个 32×32 阵列分别执行不同的 GEMM。

适合多请求并发。

**模式二：组合执行**

四个阵列协同执行一个更大的 GEMM。

例如将它们组织成 64×64 的逻辑计算阵列。

**模式三：混合执行**

两个阵列执行一个大矩阵，另外两个阵列处理其他小任务。

这样可以提高资源利用率。

但需要注意，可组合阵列不一定意味着物理上直接拼接四个阵列。

也可以通过共享 SRAM、局部互联和统一调度实现逻辑组合。

---

### 八、还需要考虑一个关键问题：计算阵列与内存带宽匹配

假设有：

32×32 Systolic Array。

每个 PE 每周期执行一次 FP16 MAC。

峰值：

$$
PeakFLOPS=2\times32^2\times f
$$

当：

$$
f=1GHz
$$

得到：

$$
PeakFLOPS=2.048TFLOPS
$$

现在假设输入 A、B 都需要从 SRAM 持续供给。

如果每个周期需要：

- 读取 32 个 FP16 A。
- 读取 32 个 FP16 B。

那么输入带宽：

$$
BW=32\times2+32\times2
$$

$$
=128Bytes/Cycle
$$

在 1GHz 下：

$$
BW=128GB/s
$$

注意，这里计算的是阵列边界的输入供给带宽，不是 HBM 带宽。

通过 Systolic Data Reuse，数据在 PE 之间传播，避免每个 PE 都直接从 SRAM 读取。

这正是 Systolic Array 的价值。

但如果 SRAM 无法持续提供这些数据，阵列仍然会停顿。

所以：

**Matrix Engine 的峰值算力必须与 SRAM Bank 数量、Bank 带宽、NoC 带宽和 DMA 能力一起设计。**

---

### 九、MorphArc 的初步 Matrix Engine 设计方向

结合目前的分析，暂时形成以下设计假设：

| 设计维度 | 初步建议 |
|---|---|
| 基础阵列 | 32×32 PE 子阵列作为候选 |
| 阵列组织 | 多个独立、可组合子阵列 |
| Dataflow | Output Stationary 优先 |
| Accumulator | PE 本地累加 |
| 精度 | FP16/BF16、FP8、INT8 |
| 数据供给 | Local SRAM + DMA |
| 调度 | Tile-based Scheduler |
| Prefill | 多阵列协同执行大 GEMM |
| Decode | 小任务并行、低 Batch 优化 |
| 扩展 | Cluster 之间通过 NoC 协作 |

这里的 32×32 只是一个研究起点，不是最终参数。

最终需要根据目标模型、芯片面积预算、SRAM 带宽和功耗预算确定。

---

### 十、进一步引入一个非常重要的概念：Roofline 与 Compute/Memory Balance

到目前为止，讨论了：

- PE 数量。
- Systolic Array 大小。
- Tile Size。
- Pipeline Utilization。

但还没有回答：

**一个 Matrix Engine 的计算能力，究竟需要多少内存带宽才能喂饱？**

这就是 Compute/Memory Balance。

定义：

$$
Balance=\frac{PeakCompute}{MemoryBandwidth}
$$

单位：

$$
FLOPs/Byte
$$

例如：

- Peak Compute：100 TFLOPS。
- Memory Bandwidth：4 TB/s。

那么：

$$
Balance=\frac{100}{4}=25FLOPs/Byte
$$

这意味着：

只有计算强度达到 25 FLOPs/Byte，才能充分利用理论计算能力。

这会直接决定：

- HBM 带宽需要多大。
- SRAM 需要多大。
- Tile Size 应该多大。
- 数据复用率需要多高。
- 是否需要更复杂的 Dataflow。

建议下一节专门把 Roofline Model 与 MorphArc 的 Matrix Engine 结合起来，建立一个完整的性能模型。

---

### 十一、下一步：从计算阵列走向完整的 Compute Cluster

接下来建议研究：

1. Roofline Model 的完整推导。
2. Matrix Engine 与 SRAM 带宽匹配。
3. Double Buffering 如何实现计算与搬运重叠。
4. DMA 如何与 Systolic Array 协作。
5. Matrix、Vector、Scalar Engine 如何组成 Compute Cluster。
6. Cluster 内部如何进行任务调度。
7. 如何建立可运行的性能仿真模型。

最终会得到一张真正完整的 MorphArc Compute Cluster 架构图。

**特别希望下一步不仅讲理论，还开始引入具体数字，建立一个可以计算 FLOPS、Bandwidth、Latency、Utilization 的架构性能模型。**

这样就从单纯学习芯片架构，正式进入 MorphArc 的架构设计与工程验证。

接下来正式从理论学习进入 MorphArc 的架构性能建模。

这一阶段非常重要：前面讨论了 Memory、NoC、Systolic Array，现在需要把它们联系起来，回答一个核心问题：

**给定一定的计算资源、SRAM 容量和内存带宽，如何判断 MorphArc 的架构是否合理？**

将分成五部分：

1. Roofline Model：计算能力与内存带宽的关系。
2. Compute/Memory Balance：如何匹配计算和访存资源。
3. Double Buffering：如何实现计算与数据搬运重叠。
4. Compute Cluster：如何组织 Matrix、Vector、DMA 等硬件。
5. Performance Simulator：如何建立可运行的性能模型。

### 一、Roofline Model：理解芯片性能上限

这是计算机体系结构中非常重要的性能分析模型。

#### 1.1 为什么需要 Roofline？

假设设计了一颗芯片：

- 计算能力：100 TFLOPS。
- HBM 带宽：4 TB/s。

现在运行一个 GEMM。

很自然地会认为，既然芯片有 100 TFLOPS，那么运行 GEMM 就能达到 100 TFLOPS。

但实际未必如此。

因为计算单元需要持续从存储系统获取数据。

如果数据供给速度不足，计算单元就只能等待。

因此，芯片性能同时受到两个因素限制：

1. 计算能力。
2. 内存带宽。

这就是 Roofline Model 要解决的问题。

#### 1.2 Arithmetic Intensity

首先定义计算强度：

$$
AI=\frac{FLOPs}{Bytes}
$$

其中：

- FLOPs：完成的浮点运算数量。
- Bytes：从指定存储层级搬运的数据量。

例如：

一个计算任务：

- 执行 1000 次 FLOPs。
- 从 HBM 读取 100 Bytes。
- 向 HBM 写入 100 Bytes。

那么：

$$
AI=\frac{1000}{200}=5
$$

即：

$$
AI=5\ FLOPs/Byte
$$

这里有个重要细节：

Arithmetic Intensity 必须说明对应的存储层级。

例如：

- HBM Arithmetic Intensity。
- SRAM Arithmetic Intensity。
- L2 Arithmetic Intensity。

它们可能完全不同。

同一个 GEMM，由于数据在 SRAM 和 PE 之间反复复用，其 HBM 流量与 SRAM 流量并不相同。

#### 1.3 Roofline 公式

理论性能上限：

$$
\boxed{
P=\min(P_{peak},BW\times AI)
}
$$

其中：

- $P_{peak}$：峰值计算能力。
- $BW$：内存带宽。
- $AI$：计算强度。

来看一个例子。

假设 MorphArc：

| 参数 | 数值 |
|---|---:|
| Peak Compute | 100 TFLOPS |
| HBM Bandwidth | 4 TB/s |
| SRAM Bandwidth | 10 TB/s |

首先计算 HBM 对应的计算强度临界值：

$$
AI_{ridge}=\frac{P_{peak}}{BW}
$$

$$
=\frac{100}{4}=25
$$

即：

$$
AI_{ridge}=25\ FLOPs/Byte
$$

这意味着：

- 如果 AI < 25，理论上受到 HBM 带宽限制。
- 如果 AI > 25，理论上可以进入 Compute-bound 区域。

例如：

| AI | HBM 可支持的性能 | 最终理论性能 |
|---:|---:|---:|
| 1 | 4 TFLOPS | 4 TFLOPS |
| 5 | 20 TFLOPS | 20 TFLOPS |
| 10 | 40 TFLOPS | 40 TFLOPS |
| 25 | 100 TFLOPS | 100 TFLOPS |
| 50 | 200 TFLOPS | 100 TFLOPS |

这就是 Roofline 的基本思想。

#### 1.4 MorphArc 应该如何使用 Roofline？

建议不要只建立一条 Roofline。

而是建立分层 Roofline。

例如：

| 存储层级 | 带宽 | 对应计算强度 |
|---|---:|---|
| HBM | 4 TB/s | HBM AI |
| Shared SRAM | 10 TB/s | SRAM AI |
| Local SRAM | 20 TB/s | Local AI |
| Register / PE | 更高的局部带宽 | PE AI |

每一层都有自己的带宽上限。

一个算子可能：

- 对 HBM 是 Compute-bound。
- 对 SRAM 是 Memory-bound。
- 对 PE 输入通路又是另一种瓶颈。

因此，需要找到真正限制计算吞吐的那一级存储。

这是 MorphArc 性能分析的重要基础。

---

### 二、Compute/Memory Balance：计算单元需要多少带宽？

现在进一步讨论一个实际设计问题。

假设 MorphArc 有一个 32×32 Systolic Array。

每个 PE 每周期执行一次 FP16 MAC。

时钟频率：

$$
f=1GHz
$$

计算能力：

$$
P=2\times32\times32\times1GHz
$$

$$
P=2.048TFLOPS
$$

那么问题来了：

**需要多大的 SRAM 带宽，才能喂饱这个计算阵列？**

#### 2.1 计算阵列的数据需求

假设采用标准二维 Output Stationary 数据流：

- A 从左侧进入。
- B 从上侧进入。
- A 在水平方向传播。
- B 在垂直方向传播。

每周期：

A 需要提供 32 个 FP16 元素。

B 需要提供 32 个 FP16 元素。

FP16 每个元素 2 Bytes。

所以：

$$
BW_A=32\times2=64Bytes/Cycle
$$

$$
BW_B=32\times2=64Bytes/Cycle
$$

总计：

$$
BW=128Bytes/Cycle
$$

在 1GHz 下：

$$
\boxed{BW=128GB/s}
$$

这是阵列边界的输入数据需求。

注意，它不是每个 PE 都从 SRAM 读取一次数据。

Systolic Array 的价值就在于：数据进入阵列之后，可以在 PE 之间传播和复用。

#### 2.2 为什么不能直接用 HBM 喂计算阵列？

假设：

HBM 带宽只有 4TB/s。

虽然看起来很大，但如果每次 GEMM 都直接从 HBM 读取输入，可能产生大量不必要的重复访存。

正确的方式应该是：

![图 29：为什么不能直接用 HBM 喂计算阵列？](/assets/img/morpharc/flow-29.svg)

*图：自绘，图 29：为什么不能直接用 HBM 喂计算阵列？。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

HBM 负责提供较大容量的数据。

SRAM 负责高带宽的数据供给。

PE 内部负责计算和局部数据复用。

这就是 Memory Hierarchy 的意义。

#### 2.3 一个值得关注的设计指标

定义：

$$
Balance=\frac{PeakCompute}{MemoryBandwidth}
$$

例如：

$$
Balance=\frac{2.048TFLOPS}{128GB/s}
$$

$$
=16FLOPs/Byte
$$

这里的 128GB/s 是阵列输入接口带宽。

这个指标意味着：在对应的数据流和统计口径下，计算单元每消费一个 Byte 的输入，需要完成相应的计算工作。

它可以帮助检查：

- SRAM 是否足够快。
- PE 数量是否过多。
- DMA 是否能够持续供数。
- 是否需要增加 SRAM Bank。
- 是否需要更高的数据复用率。

---

### 三、Double Buffering：如何让计算和数据搬运同时进行？

这是 MorphArc 非常值得重视的设计。

先考虑一个简单问题。

假设要执行 100 个 GEMM Tile。

每个 Tile：

- 从 HBM 加载 A、B。
- 放入 SRAM。
- 执行矩阵计算。
- 将结果写回。

如果采用串行方式：

```text
Load Tile 0
Compute Tile 0
Store Tile 0

Load Tile 1
Compute Tile 1
Store Tile 1

Load Tile 2
Compute Tile 2
Store Tile 2
```

计算单元在 Load 时等待。

DMA 在 Compute 时可能处于空闲。

这显然不够高效。

#### 3.1 Double Buffering 的基本思想

使用两个 Buffer：

- Buffer A：当前计算。
- Buffer B：下一批数据加载。

执行过程：

![图 30：Double Buffering 的基本思想](/assets/img/morpharc/flow-30.svg)

*图：自绘，图 30：Double Buffering 的基本思想。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这样：

- DMA 负责加载下一批数据。
- Matrix Engine 负责计算当前数据。
- 两者并行工作。

#### 3.2 数学推导

定义：

$$
T_{load}=\frac{DataSize}{BW_{DMA}}
$$

$$
T_{compute}=\frac{FLOPs}{PeakCompute}
$$

串行执行：

$$
T_{serial}=T_{load}+T_{compute}
$$

理想双缓冲：

$$
T_{overlap}\approx\max(T_{load},T_{compute})
$$

例如：

$$
T_{load}=100ns
$$

$$
T_{compute}=300ns
$$

串行：

$$
T_{serial}=400ns
$$

双缓冲：

$$
T_{overlap}\approx300ns
$$

理论节省：

$$
25\%
$$

如果：

$$
T_{load}=300ns,\quad T_{compute}=100ns
$$

那么双缓冲只能将时间从 400ns 降低到约 300ns。

此时说明数据搬运已经成为瓶颈。

**Double Buffering 不能创造带宽，只能隐藏部分数据搬运延迟。**

#### 3.3 为什么需要 DMA？

DMA（Direct Memory Access）允许数据搬运独立于计算指令执行。

一个典型流程：

1. CPU 或 Runtime 提交 DMA Command。
2. DMA 从 HBM 读取数据。
3. 数据写入指定 SRAM Buffer。
4. DMA 完成后产生 Event。
5. Matrix Engine 等待 Event 或检查 Buffer 状态。
6. 开始计算。

这里有个非常重要的设计：

DMA 和 Matrix Engine 应该支持异步执行。

例如：

```text
DMA_LOAD  buffer_1, tile_1
WAIT       buffer_0

MATMUL     buffer_0

WAIT       buffer_1
MATMUL     buffer_1

DMA_LOAD   buffer_0, tile_2
```

这是概念性伪代码，具体指令形式需要由 MorphArc ISA 决定。

#### 3.4 Double Buffering 需要多少 SRAM？

假设：

$$
B_M=32,\quad B_N=32,\quad B_K=64
$$

A Tile：

$$
32\times64\times2=4096Bytes
$$

B Tile：

$$
64\times32\times2=4096Bytes
$$

因此，单个 Buffer 需要：

$$
S=4096+4096=8192Bytes
$$

双缓冲：

$$
S_{double}=2\times8192
$$

$$
=16KB
$$

这里没有包含 Accumulator、对齐和其他临时空间。

如果 Accumulator 使用 FP32：

$$
32\times32\times4=4096Bytes
$$

那么还需要额外考虑 4KB 的累加存储。

这就是为什么 SRAM 容量必须与 Tile Size、数据精度和并发任务共同设计。

---

### 四、Compute Cluster：如何组织完整的计算单元？

现在把前面讨论的模块组合起来。

MorphArc 不能只有 Matrix Engine。

完整的 AI 计算任务还包括：

- Matrix Compute。
- Vector Compute。
- Scalar / Control。
- Data Movement。
- Memory。
- Scheduling。

建议 MorphArc 的基础组织单元是 Compute Cluster。

#### 4.1 候选架构

![图 31：候选架构](/assets/img/morpharc/flow-31.svg)

*图：自绘，图 31：候选架构。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这里有几个重要的设计思想。

##### Matrix Engine

负责：

- GEMM。
- Batched GEMM。
- 矩阵乘法。
- Attention 中的 QKᵀ 和 PV。

##### Vector Engine

负责：

- RMSNorm。
- LayerNorm。
- Softmax。
- RoPE。
- Activation。
- Reduction。

为什么需要独立 Vector Engine？

因为这些算子通常不需要大量 MAC，但需要高效的向量处理、Reduction 和数据访问。

如果全部交给 Matrix Engine，会造成矩阵计算资源浪费。

##### Scalar Engine

负责：

- 地址计算。
- 循环控制。
- 分支。
- Index。
- 任务调度。
- 动态控制逻辑。

特别是 MoE，会涉及不规则数据访问和动态路由。

##### DMA Engine

负责：

- HBM 与 SRAM 数据搬运。
- SRAM 之间的数据交换。
- Tensor Layout Transformation。
- 异步数据传输。
- Double Buffering。

DMA 不应该只是一个简单的 memcpy 单元。

长期来看，它应该具备更丰富的 Tensor Data Movement 能力。

---

### 五、如何建立 MorphArc 的性能模型？

现在进入最有价值的部分。

不能只依靠架构图判断设计是否合理。

必须建立一个可以计算性能的模型。

建议第一版采用 Analytical Performance Model。

也就是先通过数学模型估算性能，而不是一开始就实现完整的周期精确仿真器。

#### 5.1 建立性能模型的输入参数

先定义一组参数：

| 参数 | 含义 |
|---|---|
| $N_{PE}$ | PE 数量 |
| $f$ | 时钟频率 |
| $P_{peak}$ | 峰值计算能力 |
| $S_{SRAM}$ | SRAM 容量 |
| $BW_{SRAM}$ | SRAM 带宽 |
| $BW_{HBM}$ | HBM 带宽 |
| $T_{DMA}$ | DMA 传输延迟 |
| $T_{NoC}$ | NoC 通信延迟 |
| $U_{array}$ | 阵列利用率 |

这些参数应该是可配置的，而不是写死在仿真代码中。

#### 5.2 GEMM 性能模型

对于：

$$
C_{M\times N}=A_{M\times K}B_{K\times N}
$$

计算量：

$$
FLOPs=2MNK
$$

理想计算时间：

$$
T_{compute}=\frac{2MNK}{P_{peak}}
$$

HBM 访存量（假设没有额外的数据复用）：

$$
Bytes=b(MK+KN+MN)
$$

内存访问时间：

$$
T_{memory}=\frac{Bytes}{BW_{HBM}}
$$

Roofline 模型：

$$
T_{roofline}=\max(T_{compute},T_{memory})
$$

进一步考虑阵列利用率：

$$
T_{compute,actual}
=
\frac{2MNK}{P_{peak}\times U_{array}}
$$

那么：

$$
T_{actual}\geq
\max(T_{compute,actual},T_{memory})
$$

这是一个简化模型。

真实执行还需要考虑：

- Tile 数量。
- Pipeline Fill/Drain。
- SRAM 带宽。
- DMA 开销。
- NoC 开销。
- 计算与搬运重叠。
- 调度开销。

#### 5.3 建立分层性能模型

建议最终将总延迟拆分成：

$$
T_{total}=
T_{HBM}
+
T_{SRAM}
+
T_{NoC}
+
T_{Compute}
+
T_{Sync}
$$

但这里不能简单地将所有时间直接相加。

因为 DMA、NoC 和计算可能并行执行。

更准确的方式是建立执行依赖图：

![图 32：建立分层性能模型](/assets/img/morpharc/flow-32.svg)

*图：自绘，图 32：建立分层性能模型（宽图，建议点开图片查看原尺寸）。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

最终通过关键路径计算实际执行时间。

这也为后续 Cycle-Accurate Simulator 奠定基础。

---

### 六、把模型应用到 MorphArc：一个具体实验

建立一个假想的 Compute Cluster。

注意，下面这些数字是为了演示性能建模，不代表 MorphArc 最终设计参数。

| 参数 | 数值 |
|---|---:|
| Matrix Array | 32×32 |
| Frequency | 1GHz |
| Precision | FP16 |
| Peak Compute | 2.048 TFLOPS |
| Local SRAM | 256KB |
| SRAM Bandwidth | 256GB/s |
| HBM Bandwidth | 1TB/s |
| DMA | Asynchronous |
| Buffering | Double Buffering |

假设执行：

$$
GEMM(32,32,64)
$$

即：

$$
A_{32\times64}B_{64\times32}
$$

##### 计算量

$$
FLOPs=2\times32\times32\times64
$$

$$
=131072
$$

##### 输入数据量

A：

$$
32\times64\times2=4096Bytes
$$

B：

$$
64\times32\times2=4096Bytes
$$

C 使用 FP32 存储：

$$
32\times32\times4=4096Bytes
$$

总计：

$$
Bytes=12288Bytes
$$

##### Arithmetic Intensity

$$
AI=\frac{131072}{12288}
$$

$$
AI\approx10.67FLOPs/Byte
$$

##### 计算时间

按照峰值计算能力：

$$
T_{compute}=
\frac{131072}{2.048\times10^{12}}
$$

$$
=64ns
$$

注意，这是峰值吞吐下的理想计算时间。

对于前面讨论的二维脉动阵列，若采用相应的输入错位和 Fill/Drain 模型：

$$
T_{cycles}=64+32+32-2=126
$$

在 1GHz 下：

$$
T_{array}=126ns
$$

两者的差异正是阵列流水线填充与排空带来的影响。

##### HBM 读取时间

如果 A、B 从 HBM 读取：

$$
T_{HBM}=\frac{8192}{1TB/s}
$$

$$
=8.192ns
$$

理论上，HBM 读取时间小于阵列计算时间。

因此这个例子中，HBM 并不是主要瓶颈。

但这还没有考虑 HBM 实际访问延迟、Burst、DMA 启动开销和其他并发流量。

##### SRAM 读取时间

如果 A、B 从 SRAM 提供：

$$
T_{SRAM}=\frac{8192}{256GB/s}
$$

$$
=32ns
$$

这里 SRAM 带宽也足以支持这次计算的理想执行。

不过，还要考虑阵列每周期的实际数据供给需求，以及其他引擎的 SRAM 访问竞争。

这就说明：

**一个完整的性能模型必须同时考虑吞吐、延迟、阵列利用率和资源竞争。**

---

### 七、建议 MorphArc 的 Simulator 分三个阶段开发

这是对整个项目开发方式的建议。

不要一开始就开发一个复杂的 Cycle-Accurate Simulator。

应该循序渐进。

| 阶段 | Simulator | 目标 |
|---|---|---|
| V1 | Analytical Simulator | 快速评估架构参数 |
| V2 | Trace-driven Simulator | 模拟真实算子的执行过程 |
| V3 | Cycle-Accurate Simulator | 模拟流水线、Bank Conflict、NoC 和资源竞争 |

##### V1：Analytical Simulator

输入：

```yaml
compute:
matrix_array_m: 32
matrix_array_n: 32
frequency_ghz: 1.0
precision: fp16

memory:
local_sram_kb: 256
sram_bandwidth_gbps: 256
hbm_bandwidth_gbps: 1000

execution:
double_buffering: true
```

输出：

```text
Peak Compute:       2.048 TFLOPS
GEMM FLOPs:         131072
Arithmetic Intensity: 10.67 FLOPs/Byte

Estimated Compute Time: ...
Estimated Memory Time:  ...
Estimated Total Time:   ...

Array Utilization: ...
Memory Utilization: ...
Bottleneck: ...
```

##### V2：Trace-driven Simulator

输入真实算子执行 Trace：

```text
DMA_LOAD
MATRIX_GEMM
VECTOR_REDUCE
DMA_STORE
```

分析：
- 指令执行顺序。
- 资源依赖。
- DMA 重叠。
- 计算单元空闲时间。
- 内存访问流量。

##### V3：Cycle-Accurate Simulator

进一步模拟：

- PE Pipeline。
- SRAM Bank Conflict。
- NoC Router。
- Link Contention。
- DMA Queue。
- Execution Scheduler。
- 多 Cluster 并发。

最终支持多芯片性能建模。

---

### 八、这里特别强调一个设计方向：不要把性能模型做成一次性工具

建议 MorphArc 的 Simulator 最终成为一个架构探索平台。

例如：

希望比较：

- 32×32 vs 64×64 Systolic Array。
- 4 个 Matrix Engine vs 8 个 Matrix Engine。
- 256KB vs 512KB SRAM。
- 4TB/s vs 8TB/s HBM。
- Ring NoC vs Mesh NoC。
- 单芯片 vs 4 芯片。

那么应该可以自动运行参数扫描：

![图 33：这里特别强调一个设计方向：不要把性能模型做成一次性工具](/assets/img/morpharc/flow-33.svg)

*图：自绘，图 33：这里特别强调一个设计方向：不要把性能模型做成一次性工具。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这才是真正有价值的架构仿真平台。

---

### 九、本阶段总结：已经具备设计 Compute Cluster 的基本知识

目前已经建立了完整的基础：

| 技术 | 解决的问题 |
|---|---|
| Roofline | 计算与内存带宽的性能上限 |
| Compute/Memory Balance | 计算资源与数据供给匹配 |
| Double Buffering | 隐藏数据搬运延迟 |
| DMA | 独立完成数据搬运 |
| Compute Cluster | 组织异构计算资源 |
| Analytical Simulator | 快速评估架构参数 |
| Trace-driven Simulator | 评估算子执行效率 |
| Cycle-Accurate Simulator | 精确分析资源竞争 |

---

### 十、下一阶段：从 Compute Cluster 进入完整的 Transformer 推理架构

现在有必要回到 MorphArc 最终的目标：大模型推理。

前面一直通过 GEMM 讨论硬件，但真实 Transformer 并不只有 GEMM。

下一阶段，以 Transformer Decoder 为对象，完整分析一次推理执行过程。

重点研究：

1. Transformer 一个 Block 的计算图。
2. QKV Projection 如何映射到 Matrix Engine。
3. Attention 如何映射到 Matrix + Vector Engine。
4. RMSNorm、RoPE、Softmax 如何映射。
5. FFN / SwiGLU 如何映射。
6. KV Cache 的存储与访问。
7. Prefill 和 Decode 的硬件执行差异。
8. 如何将 Transformer Graph 编译成 MorphArc 指令和执行任务。

最后要做一件非常有价值的事情：

**把一个完整的 Transformer Layer 映射到 MorphArc Compute Cluster，计算每个算子的 FLOPs、Memory Traffic、Latency、Engine Utilization，并找出真正的性能瓶颈。**

这一步完成后，就不再只是讨论抽象的芯片架构，而是开始验证 MorphArc 是否真的适合大模型推理。

现在进入一个非常重要的阶段：**将 MorphArc 的硬件架构与真实 Transformer 推理工作负载连接起来。**

前面已经学习了：
- Memory Hierarchy
- SRAM Banking
- NoC
- Systolic Array
- Dataflow
- Matrix Engine
- Roofline Model
- DMA 和 Double Buffering
- Compute Cluster

但这些目前还是相对独立的知识点。

今天要把它们串起来，回答一个核心问题：

**一层 Transformer 到底是如何在 MorphArc 上执行的？每个算子由哪个硬件单元负责？数据从哪里来、到哪里去？性能瓶颈在哪里？**

### 第五阶段：Transformer 推理与 MorphArc 硬件映射

#### 一、先建立 Transformer Decoder 的计算图

以 Decoder-only Transformer 为例。

一个 Transformer Block 通常包含两个主要部分：

1. Multi-Head Attention
2. Feed Forward Network（FFN）

采用 Pre-Norm 架构时：

$$
X'=X+Attention(RMSNorm(X))
$$

$$
Y=X'+FFN(RMSNorm(X'))
$$

其中 FFN 可以采用 SwiGLU：

$$
FFN(X)=
(SiLU(XW_{gate})\odot XW_{up})W_{down}
$$

整体计算图：

![图 34：先建立 Transformer Decoder 的计算图](/assets/img/morpharc/flow-34.svg)

*图：自绘，图 34：先建立 Transformer Decoder 的计算图。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

现在把这些算子逐个映射到 MorphArc。

但首先需要明确一个符号体系。

| 符号 | 含义 |
|---|---|
| $B$ | Batch Size |
| $S$ | Sequence Length |
| $D$ | Hidden Dimension |
| $H_q$ | Query Head 数量 |
| $H_{kv}$ | KV Head 数量 |
| $d_h$ | 每个 Head 的维度 |
| $D_{ff}$ | FFN 中间维度 |

通常：

$$
D=H_qd_h
$$

对于 GQA：

$$
H_{kv}<H_q
$$

这意味着多个 Query Head 共享 KV Head。

---

### 二、QKV Projection：Matrix Engine 的主要工作

输入：

$$
X\in \mathbb{R}^{B\times S\times D}
$$

三个投影：

$$
Q=XW_Q
$$

$$
K=XW_K
$$

$$
V=XW_V
$$

假设采用 MHA：

$$
W_Q,W_K,W_V\in\mathbb{R}^{D\times D}
$$

三个 GEMM 可以合并：

$$
W_{QKV}=[W_Q,W_K,W_V]
$$

$$
QKV=XW_{QKV}
$$

其中：

$$
W_{QKV}\in\mathbb{R}^{D\times3D}
$$

于是：

$$
QKV\in\mathbb{R}^{B\times S\times3D}
$$

#### 2.1 硬件映射

这基本上是一个标准 GEMM。

建议：

| 模块 | 工作 |
|---|---|
| DMA | 从 HBM 加载权重 |
| Local SRAM | 缓存权重 Tile 和 Activation Tile |
| Matrix Engine | 执行 GEMM |
| Accumulator | 保存 FP32 部分和 |
| DMA | 写回或传递 Projection 结果 |

数据流：

![图 35：硬件映射](/assets/img/morpharc/flow-35.svg)

*图：自绘，图 35：硬件映射。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这里有一个重要的架构机会：

Q、K、V 投影的输入都是 X。

因此可以在 SRAM 中复用 X，避免重复读取。

这也是为什么将三个 Projection 合并成一个大 GEMM 通常有利于硬件利用率。

---

### 三、RoPE：为什么需要 Vector Engine？

RoPE（Rotary Position Embedding）主要用于对 Q 和 K 进行位置相关的旋转变换。

对一对维度：

$$
(x_0,x_1)
$$

进行旋转：

$$
x'_0=x_0\cos\theta-x_1\sin\theta
$$

$$
x'_1=x_0\sin\theta+x_1\cos\theta
$$

其中：

$$
\theta=pos\cdot\omega
$$

从计算特征看：

- 没有大规模矩阵乘法。
- 大量 Elementwise 运算。
- 需要读取和写入向量。
- 需要 Sin/Cos 或预计算的位置频率。

所以它更适合 Vector Engine。

建议映射：

| 功能 | 硬件 |
|---|---|
| 读取 Q/K | Local SRAM |
| 计算 Sin/Cos | Vector Engine 或查表单元 |
| 旋转计算 | Vector ALU |
| 写回结果 | Local SRAM |

这里值得考虑一个优化：

RoPE 的频率可以预先计算，避免每个 Token 都重复计算三角函数。

---

### 四、Attention：最值得 MorphArc 专门优化的部分

现在进入核心。

Attention：

$$
Attention(Q,K,V)
=
Softmax\left(\frac{QK^T}{\sqrt{d_h}}\right)V
$$

分为两个矩阵乘法和一个 Softmax。

#### 4.1 第一个 GEMM：QKᵀ

假设：

$$
Q\in\mathbb{R}^{S\times d_h}
$$

$$
K\in\mathbb{R}^{S\times d_h}
$$

那么：

$$
Scores=QK^T
$$

输出：

$$
Scores\in\mathbb{R}^{S\times S}
$$

计算量：

$$
FLOPs=2S^2d_h
$$

这意味着 Prefill 阶段 Attention 的计算复杂度与序列长度平方相关。

如果：

$$
S=8192
$$

那么 Score Matrix 的大小为：

$$
8192\times8192
$$

假设 FP16：

$$
8192^2\times2=128MB
$$

这还只是一个 Head 的 Score Matrix。

如果直接将完整 Score Matrix 写入 HBM，会产生很大的内存流量。

#### 4.2 Softmax

$$
P=Softmax( Scores/\sqrt{d_h})
$$

Softmax：

$$
Softmax(x_i)=
\frac{e^{x_i}}{\sum_j e^{x_j}}
$$

它涉及：

1. Max Reduction。
2. Subtraction。
3. Exponential。
4. Sum Reduction。
5. Division。

这里不仅有 Vector 运算，还有跨元素 Reduction。

因此需要 Vector Engine 支持高效的：

- Max Reduction。
- Sum Reduction。
- Exp。
- Normalize。

#### 4.3 第二个 GEMM：PV

$$
O=PV
$$

其中：

$$
P\in\mathbb{R}^{S\times S}
$$

$$
V\in\mathbb{R}^{S\times d_h}
$$

输出：

$$
O\in\mathbb{R}^{S\times d_h}
$$

同样使用 Matrix Engine。

#### 4.4 为什么要研究 FlashAttention？

这里出现一个非常重要的问题：

传统 Attention：

```text
QKᵀ
↓
Scores 写入 HBM
↓
Softmax
↓
P 写入 HBM
↓
PV
↓
Output
```

存在大量中间数据读写。

FlashAttention 的核心思想是：

**通过 Tiling 和 Online Softmax，让 Attention 尽可能在片上 SRAM 中完成中间计算，避免物化完整的 S×S 矩阵。**

对于 MorphArc，这意味着需要研究：

- Matrix Engine 与 Vector Engine 的协同。
- SRAM Tile 的大小。
- Online Softmax。
- Q/K/V 的数据复用。
- Attention 内部的流水线。
- Reduction 与 GEMM 的重叠执行。

建议将 FlashAttention 类执行模式作为 MorphArc 的 P0 优化目标。

---

### 五、RMSNorm：一个典型的 Memory-bound 算子

RMSNorm：

$$
RMSNorm(x)=
\frac{x}{\sqrt{\frac{1}{D}\sum_{i=1}^{D}x_i^2+\epsilon}}
\odot\gamma
$$

计算过程：

1. 每个元素平方。
2. Reduction 求和。
3. 计算均方根。
4. 归一化。
5. 乘以可学习参数。

它的 FLOPs 相对较少，但是需要读取和写入大量数据。

所以通常具有较低的 Arithmetic Intensity。

硬件映射：

| 操作 | 硬件 |
|---|---|
| Square | Vector Engine |
| Sum Reduction | Vector Engine |
| Rsqrt | Special Function Unit |
| Elementwise Multiply | Vector Engine |
| Memory Access | Local SRAM |

这里建议 MorphArc 的 Vector Engine 不仅提供普通 SIMD ALU，还应该考虑专用 Reduction 单元。

因为 Reduction 在 AI 工作负载中非常普遍。

---

### 六、SwiGLU FFN：Matrix Engine + Vector Engine 协同

SwiGLU：

$$
FFN(X)=
(SiLU(XW_{gate})\odot XW_{up})W_{down}
$$

拆成三个阶段：

##### 第一阶段：Gate Projection

$$
G=XW_{gate}
$$

##### 第二阶段：Up Projection

$$
U=XW_{up}
$$

然后：

$$
Z=SiLU(G)\odot U
$$

##### 第三阶段：Down Projection

$$
Y=ZW_{down}
$$

硬件映射：

| 算子 | 硬件 |
|---|---|
| Gate Projection | Matrix Engine |
| Up Projection | Matrix Engine |
| SiLU | Vector Engine |
| Elementwise Multiply | Vector Engine |
| Down Projection | Matrix Engine |

这里有一个值得研究的优化：

Gate 和 Up Projection 的输入相同，可以合并成一个大 GEMM：

$$
[G,U]=X[W_{gate},W_{up}]
$$

这样可以提高 Activation 复用效率。

---

### 七、把完整 Transformer Block 映射到 MorphArc

现在把前面的内容整合起来。

| Transformer 算子 | 主要硬件 | 主要瓶颈 |
|---|---|---|
| RMSNorm | Vector Engine | Memory Bandwidth |
| QKV Projection | Matrix Engine | Compute / Weight Bandwidth |
| RoPE | Vector Engine | Memory Bandwidth |
| QKᵀ | Matrix Engine | Compute / SRAM |
| Softmax | Vector Engine | Reduction / Memory |
| PV | Matrix Engine | Compute / SRAM |
| Output Projection | Matrix Engine | Compute / Weight Bandwidth |
| Residual Add | Vector Engine | Memory Bandwidth |
| Gate / Up Projection | Matrix Engine | Compute |
| SiLU | Vector Engine | Memory Bandwidth |
| Elementwise Multiply | Vector Engine | Memory Bandwidth |
| Down Projection | Matrix Engine | Compute |

由此可以看出：

Transformer 并不是一个单纯的矩阵计算任务。

它是一个 Matrix、Vector、Memory、Control 密切协同的工作负载。

这也是 MorphArc 采用异构 Compute Cluster 的重要依据。

---

### 八、现在重点比较 Prefill 和 Decode

这是整个 MorphArc 架构设计中最重要的部分之一。

分别分析。

#### 8.1 Prefill

假设：

- Batch Size = 1
- Sequence Length = 4096
- Hidden Dimension = 4096
- FFN Dimension = 11008

QKV Projection：

$$
FLOPs=2\times4096\times4096\times3\times4096
$$

约为：

$$
412.3GFLOPs
$$

FFN 中 Gate、Up、Down 三个 Projection：

$$
FLOPs=2\times4096\times
(4096\times11008+
4096\times11008+
11008\times4096)
$$

约为：

$$
1.11TFLOPs
$$

这里还没有计算 Attention 的 QKᵀ 和 PV。

因此，Prefill 对 Matrix Engine 的吞吐要求很高。

架构优化重点：

- 大 Tile GEMM。
- 高效 Systolic Array。
- 高 SRAM 数据复用。
- FlashAttention。
- DMA Double Buffering。
- 高效算子融合。

#### 8.2 Decode

Decode 每次生成一个 Token。

假设：

$$
B=1,\quad S_{new}=1
$$

Projection 变成：

$$
Y_{1\times D}=X_{1\times D}W_{D\times N}
$$

此时矩阵 M 维度只有 1。

与 Prefill 相比，Matrix Engine 的空间利用率可能明显下降。

更重要的是权重读取。

假设模型有 70B 参数，BF16 权重：

$$
Memory=140GB
$$

如果每个 Token 都需要读取一遍权重，HBM 带宽为 8TB/s：

$$
T_{weight}=
\frac{140GB}{8TB/s}
=17.5ms
$$

这是理想下界估算，尚未考虑 KV Cache、通信和调度开销。

这揭示了 Decode 的核心问题：

**不是计算单元不够多，而是如何以足够高的带宽持续供给权重。**

因此 MorphArc 的 Decode 设计需要关注：

- Weight Streaming。
- Continuous Batching。
- 多请求并发。
- KV Cache 管理。
- INT8/FP8/低精度权重量化。
- 高效 GEMV。
- Memory Bandwidth。

这里还要强调一个区别：

增加 Batch Size 可以把多个 Token 的计算组织成更大的 GEMM，提高 Matrix Engine 利用率，但同时会增加等待时间、Activation 和 KV Cache 需求。

所以 Batch Size 是一个计算效率与服务延迟之间的权衡。

---

### 九、KV Cache：多芯片架构必须重点考虑的对象

再单独研究 KV Cache。

对于一个 Transformer：

每层都需要保存历史 K 和 V。

假设：

- $L$：Layer 数量。
- $T$：上下文长度。
- $H_{kv}$：KV Head 数量。
- $d_h$：Head Dimension。
- $b$：每个元素的字节数。

KV Cache 容量：

$$
\boxed{
Memory_{KV}=2LTH_{kv}d_hb
}
$$

如果还考虑 Batch：

$$
Memory_{KV}=2BLTH_{kv}d_hb
$$

举个例子：

- 80 层。
- 8192 Token。
- 8 个 KV Head。
- Head Dimension = 128。
- BF16，2 Bytes。

那么：

$$
Memory_{KV}
=
2\times80\times8192\times8\times128\times2
$$

$$
=2.68GB
$$

这是单个请求的 KV Cache 容量。

如果同时服务 100 个类似请求：

$$
Memory_{KV}\approx268GB
$$

这还没有计算 Block 管理、对齐和碎片开销。

所以 KV Cache 不只是一个普通 Buffer，而应该是 MorphArc Runtime 的重要资源管理对象。

建议后续专门设计：

- Paged KV Cache。
- KV Cache Block Manager。
- KV Cache Quantization。
- KV Cache Migration。
- KV Cache Placement。
- 多芯片 KV Cache 分布。

---

### 十、最终形成 MorphArc 的 Transformer Compute Architecture

综合上面的映射，采用如下逻辑架构：

![图 36：最终形成 MorphArc 的 Transformer Compute Architecture](/assets/img/morpharc/flow-36.svg)

*图：自绘，图 36：最终形成 MorphArc 的 Transformer Compute Architecture。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这张图表达了一个重要思想：

Matrix Engine 和 Vector Engine 是计算主体，DMA 和 Memory System 是数据供给主体，Scheduler 是资源协调主体。

三者需要协同工作。

---

### 十一、 MorphArc 接下来需要研究的三个核心问题

经过这一阶段，已经能够将 Transformer 的主要算子映射到硬件。

但还存在三个非常重要的设计问题。

| 问题 | 研究方向 | 重要性 |
|---|---|---|
| 1 | Attention 专用执行架构 | 极高 |
| 2 | KV Cache 存储与管理 | 极高 |
| 3 | 多芯片 Transformer 并行 | 极高 |

尤其建议接下来先研究 Attention。

原因是 Attention 同时涉及：
- Matrix Compute。
- Vector Reduction。
- SRAM 数据复用。
- Online Softmax。
- KV Cache。
- Prefill / Decode 两种执行模式。

它是检验 MorphArc 异构计算架构是否合理的绝佳工作负载。

#### 十二、下一节：深入 FlashAttention 与 Attention Engine 设计

建议按照以下顺序展开：

1. 传统 Attention 为什么产生大量 HBM 访问？
2. FlashAttention 的数学原理。
3. Tiling 如何减少中间矩阵存储？
4. Online Softmax 的递推公式如何推导？
5. FlashAttention 如何映射到 Matrix Engine 和 Vector Engine？
6. Attention Engine 是否需要专用硬件？
7. Prefill Attention 与 Decode Attention 的硬件差异。
8. GQA/MQA 对 KV Cache 和硬件的影响。
9. 多芯片 Attention 如何进行计算和通信切分。

**最终目标：设计一套 MorphArc Attention Engine 的候选方案，并用性能模型验证它相对于通用 Matrix + Vector Engine 的收益。**

这一步完成后，就可以开始真正讨论 MorphArc 的专用化程度：哪些功能应该做成专用硬件，哪些应该保留为可编程计算能力。

进入 MorphArc 架构设计中非常有代表性的一个专题。

这次应不仅讲清楚 FlashAttention，还要进一步回答一个架构问题：

**MorphArc 是否应该设计专门的 Attention Engine？如果需要，它应该包含哪些硬件单元？**

这实际上是一个很好的案例，可以把前面讨论的 Matrix Engine、Vector Engine、SRAM、DMA、NoC 和编译器全部串联起来。

### 第六阶段：FlashAttention 与专用 Attention Engine 设计

#### 一、为什么传统 Attention 效率不高？

先回到 Attention 的数学定义。

$$
Attention(Q,K,V)=Softmax\left(\frac{QK^T}{\sqrt{d}}\right)V
$$

假设：

$$
Q,K,V\in\mathbb{R}^{S\times d}
$$

那么计算分为三个步骤。

**第一步：计算 Attention Score**

$$
S=QK^T
$$

其中：

$$
S\in\mathbb{R}^{S\times S}
$$

**第二步：Softmax**

$$
P=Softmax(S/\sqrt d)
$$

**第三步：加权求和**

$$
O=PV
$$

最终：

$$
O\in\mathbb{R}^{S\times d}
$$

##### 1.1 问题出在哪里？

假设：

- Sequence Length = 8192。
- Head Dimension = 128。
- 数据类型 = FP16。

那么 Attention Score Matrix 大小为：

$$
8192\times8192
$$

占用：

$$
8192^2\times2=128MB
$$

这是单个 Attention Head 的 Score Matrix。

如果有 32 个 Query Heads：

$$
128MB\times32=4GB
$$

这还没有计算其他中间结果。

传统实现的执行流程：

![图 37：问题出在哪里？](/assets/img/morpharc/flow-37.svg)

*图：自绘，图 37：问题出在哪里？。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

问题是：

矩阵乘法本身可以在 GPU 或 AI Accelerator 上非常高效地完成，但中间结果需要大量写入和读取 HBM。

而 HBM 的带宽远低于片上 SRAM。

因此，可能花费大量时间搬运中间数据，而不是执行真正的计算。

这就是 FlashAttention 要解决的问题。

---

### 二、FlashAttention 的核心思想

FlashAttention 最重要的思想：

**不要生成完整的 Attention Score Matrix，而是通过分块计算和在线 Softmax，在片上完成 Attention。**

这里有两个关键技术：

1. Tiling。
2. Online Softmax。

先理解 Tiling。

#### 2.1 Tiling：将 Attention 拆成小块

假设：

$$
Q\in\mathbb{R}^{S\times d}
$$

$$
K,V\in\mathbb{R}^{S\times d}
$$

把 Q 按行切成多个 Block：

$$
Q_i\in\mathbb{R}^{B_M\times d}
$$

把 K、V 切成：

$$
K_j,V_j\in\mathbb{R}^{B_N\times d}
$$

每次只计算：

$$
S_{ij}=Q_iK_j^T
$$

其中：

$$
S_{ij}\in\mathbb{R}^{B_M\times B_N}
$$

接着计算：

$$
P_{ij}=Softmax(S_{ij})
$$

以及：

$$
O_{ij}=P_{ij}V_j
$$

但这里存在一个问题：

**Softmax 需要对整行进行归一化，而现在只计算了其中一个 K/V Block。**

不能直接对每个 Block 单独做 Softmax。

否则结果就不等价于原始 Attention。

这就引出了 FlashAttention 最重要的数学创新。

---

### 三、Online Softmax：最重要的数学推导

先把问题抽象一下。

假设有一行 Attention Score：

$$
x=[x_1,x_2,\ldots,x_N]
$$

Softmax：

$$
p_i=\frac{e^{x_i}}{\sum_j e^{x_j}}
$$

为了数值稳定，通常先减去最大值：

$$
m=\max_i x_i
$$

$$
l=\sum_i e^{x_i-m}
$$

于是：

$$
p_i=\frac{e^{x_i-m}}{l}
$$

现在的问题是：

如果只看到了前一部分数据，如何逐步更新 Softmax，而不需要保存完整的 Score？

#### 3.1 第一步：维护三个状态

维护：

$$
m=\max(x)
$$

$$
l=\sum_i e^{x_i-m}
$$

以及 Attention 的加权输出：

$$
o=\sum_i e^{x_i-m}v_i
$$

注意：

这里的 $o$ 还没有除以 $l$。

最终输出为：

$$
O=\frac{o}{l}
$$

把这三个量称为：

- $m$：Running Maximum。
- $l$：Running Normalizer。
- $o$：Running Output。

这三个状态足以逐步计算完整 Attention。

#### 3.2 第二步：处理新的 Block

假设已经处理完前面的数据，当前状态是：

$$
(m,l,o)
$$

现在又来了一个新的 Score Block：

$$
x^{new}
$$

以及对应的 Value Block：

$$
V^{new}
$$

首先计算新 Block 的最大值：

$$
m_b=\max(x^{new})
$$

新的全局最大值：

$$
m'=\max(m,m_b)
$$

为什么需要更新最大值？

因为新 Block 中可能出现比之前更大的 Score。

这时，之前计算的指数权重需要重新缩放。

定义：

$$
\alpha=e^{m-m'}
$$

以及：

$$
\beta=e^{m_b-m'}
$$

#### 3.3 第三步：更新 Normalizer

之前的：

$$
l=\sum_{old}e^{x_i-m}
$$

现在需要统一转换到新的最大值 $m'$。

因此：

$$
\sum_{old}e^{x_i-m'}
=
e^{m-m'}\sum_{old}e^{x_i-m}
$$

也就是：

$$
\alpha l
$$

新的 Block 对应：

$$
l_b=\sum_{new}e^{x_i^{new}-m_b}
$$

转换到新的最大值：

$$
\beta l_b
$$

因此：

$$
\boxed{l'=\alpha l+\beta l_b}
$$

#### 3.4 第四步：更新 Attention Output

之前的输出状态：

$$
o=\sum_{old}e^{x_i-m}v_i
$$

转换到新的最大值：

$$
\alpha o
$$

新 Block 的贡献：

$$
o_b=
\sum_{new}e^{x_i^{new}-m_b}v_i^{new}
$$

转换后：

$$
\beta o_b
$$

因此：

$$
\boxed{o'=\alpha o+\beta o_b}
$$

最终：

$$
\boxed{O'=\frac{o'}{l'}}
$$

这就是 Online Softmax 的核心递推。

##### 3.5 总结成三个更新公式

每次处理一个新的 K/V Block：

$$
\boxed{
m'=\max(m,m_b)
}
$$

$$
\boxed{
l'=e^{m-m'}l+e^{m_b-m'}l_b
}
$$

$$
\boxed{
o'=e^{m-m'}o+e^{m_b-m'}o_b
}
$$

最终：

$$
\boxed{O=o/l}
$$

这里的指数和求和均按 Query 行分别计算。

这意味着不同 Query 行具有各自的 Running Maximum 和 Normalizer。

---

### 四、把数学原理映射到硬件

现在进入 MorphArc 的架构设计。

假设正在处理：

$$
Q_i\in\mathbb{R}^{B_M\times d}
$$

$$
K_j,V_j\in\mathbb{R}^{B_N\times d}
$$

每次执行：

##### Step 1：计算 QKᵀ

$$
S_{ij}=Q_iK_j^T
$$

这是矩阵乘法。

由 Matrix Engine 执行。

##### Step 2：计算 Block Maximum

$$
m_b=\max(S_{ij})
$$

由 Vector Engine 的 Reduction 单元执行。

##### Step 3：计算 Exponential

$$
P_{ij}=e^{S_{ij}-m_b}
$$

由 Vector Engine 的特殊函数单元执行。

##### Step 4：计算 Block Normalizer

$$
l_b=\sum P_{ij}
$$

由 Reduction 单元执行。

##### Step 5：计算 Block Output

$$
o_b=P_{ij}V_j
$$

由 Matrix Engine 执行。

##### Step 6：更新 Running State

使用前面推导的递推公式：

$$
(m,l,o)\rightarrow(m',l',o')
$$

其中：
- Maximum 更新：Vector Engine。
- Exponential：Vector Engine。
- Normalizer 更新：Vector Engine。
- Output 更新：Vector Engine 与 Matrix Engine 协同。

最终得到 Attention Output。

---

### 五、MorphArc 是否需要专用 Attention Engine？

现在面对一个重要的架构决策。

有两种方案。

#### 方案 A：使用通用 Matrix + Vector Engine

架构：

![图 38：方案 A：使用通用 Matrix + Vector Engine](/assets/img/morpharc/flow-38.svg)

*图：自绘，图 38：方案 A：使用通用 Matrix + Vector Engine。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

优点：

- 架构通用。
- 硬件复用率高。
- 实现相对简单。
- 编译器容易扩展。

缺点：

- Matrix 与 Vector 之间需要调度。
- Online Softmax 状态需要频繁传递。
- 可能产生额外的中间数据读写。
- 专用融合优化不够充分。

#### 方案 B：专用 Attention Engine

将 Attention 设计成一个相对独立的硬件执行模块。

内部包括：

- QK Matrix Compute。
- Softmax Unit。
- PV Matrix Compute。
- Online Softmax State。
- Attention Scheduler。
- SRAM Buffer。

架构：

![图 39：方案 B：专用 Attention Engine](/assets/img/morpharc/flow-39.svg)

*图：自绘，图 39：方案 B：专用 Attention Engine。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

优点：

- 可以实现 QK、Softmax、PV 的深度融合。
- 减少中间结果写回。
- Online Softmax 状态可以保存在本地。
- 更容易进行流水线优化。

缺点：

- 硬件复杂度增加。
- 固定功能可能限制未来算法扩展。
- 需要更多专用 SRAM 和控制逻辑。
- 不同 Attention 变体可能需要不同的执行模式。

#### 的建议：采用 Hybrid Architecture

不建议 MorphArc 做一个完全固定功能的 Attention ASIC。

也不建议完全依赖通用 Matrix + Vector Engine。

更合理的取向是：

**通用 Matrix Engine + 通用 Vector Engine + Attention Fusion Controller。**

其中 Attention Fusion Controller 负责：

1. 管理 Q/K/V Tile。
2. 控制 QK 计算。
3. 管理 Online Softmax 状态。
4. 调度 PV 计算。
5. 管理 SRAM Buffer。
6. 控制计算与 DMA 重叠。

而真正的矩阵计算和向量计算仍然使用已有的 Matrix、Vector 执行资源。

这样既能获得 Attention 融合收益，又不会过度牺牲通用性。

---

### 六、MorphArc Attention Engine 候选架构

建议设计成下面这样：

![图 40：MorphArc Attention Engine 候选架构](/assets/img/morpharc/flow-40.svg)

*图：自绘，图 40：MorphArc Attention Engine 候选架构（宽图，建议点开图片查看原尺寸）。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这是一张逻辑架构图。

真正的实现还需要解决 Running State 更新、数据同步、数值精度和流水线依赖。

---

### 七、Prefill 和 Decode 的 Attention 硬件差异

这部分对 MorphArc 尤其重要。

虽然它们使用相同的 Attention 数学公式，但执行方式差异很大。

#### 7.1 Prefill Attention

Prefill：

$$
Q\in\mathbb{R}^{S\times d}
$$

$$
K,V\in\mathbb{R}^{S\times d}
$$

需要计算：

$$
O=Softmax(QK^T)V
$$

主要特点：

- Query 数量多。
- Key 数量多。
- QK 是大规模矩阵乘法。
- 可以充分利用 Systolic Array。
- 需要大量 SRAM 数据复用。

适合采用 FlashAttention 风格的 Tiled Attention。

#### 7.2 Decode Attention

Decode 每次只产生少量新的 Query。

假设：

$$
Q\in\mathbb{R}^{B\times d}
$$

$$
K,V\in\mathbb{R}^{B\times T\times d}
$$

其中 T 是历史上下文长度。

需要计算：

$$
O=Softmax(QK^T)V
$$

这里：

- Query 数量很少。
- Key/Value 长度可能很大。
- 大量时间用于读取历史 KV Cache。
- QK 更接近 GEMV 或小规模 GEMM。
- 对内存带宽要求很高。

因此 Decode Attention 更需要：

- KV Cache Streaming。
- 高效 Vector Reduction。
- 高带宽数据读取。
- Online Softmax。
- GQA/MQA 支持。
- 多请求并行。

MorphArc 的 Attention Engine 应该至少具备两种执行模式：

| 模式 | Prefill Mode | Decode Mode |
|---|---|---|
| Query Tile | 大 | 小 |
| KV Tile | 分块 | 流式读取 |
| Matrix Compute | 大 GEMM | 小 GEMM / GEMV |
| Softmax | Block Softmax | Streaming Softmax |
| 核心瓶颈 | 计算与 SRAM | KV Cache 带宽 |
| 优化目标 | 高吞吐 | 低延迟、高带宽 |

---

### 八、GQA 和 MQA：为什么对硬件设计很重要？

这里再进一步讨论一个与 KV Cache 密切相关的问题。

传统 MHA：

$$
H_q=H_{kv}
$$

每个 Query Head 都有独立的 K、V Head。

GQA：

$$
H_q>H_{kv}
$$

多个 Query Heads 共享一个 KV Head。

MQA：

$$
H_{kv}=1
$$

所有 Query Heads 共享一个 KV Head。

例如：

$$
H_q=32,\quad H_{kv}=8
$$

那么每 4 个 Query Head 共享一个 KV Head。

这意味着 KV Cache 的容量可以减少到 MHA 的：

$$
\frac{8}{32}=25\%
$$

在相同上下文长度和数据精度下，KV Cache 读取需求也可以显著下降。

但这里有一个重要的硬件问题：

**GQA 不只是减少 KV Cache 容量，还要求硬件能够高效地复用同一份 K/V 数据。**

假设：

- Query Head 0~3 共享 KV Head 0。
- Query Head 4~7 共享 KV Head 1。

那么硬件可以考虑：

1. 将 KV Tile 读取一次。
2. 在 SRAM 中暂存。
3. 分发给对应的 Query Head 计算。
4. 避免重复读取 HBM。

这非常适合 MorphArc 的 SRAM 和 NoC 架构。

建议将 GQA 作为 MorphArc Attention Engine 的基础支持能力，而不是后续再补充的优化。

---

### 九、多芯片 Attention 应该如何切分？

现在把视角提升到多芯片。

假设有 4 颗 MorphArc 芯片。

对于 Attention，主要有两种切分思路。

##### 方式一：Head Parallelism

不同芯片负责不同的 Attention Heads。

![图 41：方式一：Head Parallelism](/assets/img/morpharc/flow-41.svg)

*图：自绘，图 41：方式一：Head Parallelism。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

优点：

- Head 之间相对独立。
- 通信需求较少。
- 适合 Tensor Parallel。

缺点：

- Q/K/V 需要合理分发。
- GQA 下要考虑 KV Head 的复制或放置。
- 最终输出需要合并。

##### 方式二：Sequence Parallelism

不同芯片负责不同的 Sequence 分块。

例如：

- Chip 0：K/V 的第 0~2047 个 Token。
- Chip 1：K/V 的第 2048~4095 个 Token。
- Chip 2：K/V 的第 4096~6143 个 Token。
- Chip 3：K/V 的第 6144~8191 个 Token。

每个芯片计算局部 Attention。

但不能简单地将局部 Softmax 结果拼接。

需要使用 Online Softmax 的合并公式。

假设每个芯片得到：

$$
(m_i,l_i,o_i)
$$

那么全局最大值：

$$
m=\max_i m_i
$$

全局 Normalizer：

$$
l=\sum_i e^{m_i-m}l_i
$$

全局 Output：

$$
o=\sum_i e^{m_i-m}o_i
$$

最终：

$$
\boxed{O=o/l}
$$

这意味着多个芯片可以分别计算局部 Attention，再通过一次全局归约得到正确结果。

这非常值得研究。

它能够让 MorphArc 将 Attention 计算扩展到多芯片，同时避免直接传输完整的 Score Matrix。

不过，跨芯片 Reduction 的延迟和通信带宽需要仔细建模。

---

### 十、MorphArc Attention Engine 的初步设计决策

经过上面的分析，建议暂时形成以下架构假设：

| 模块 | 设计方向 | 优先级 |
|---|---|---|
| QK Compute | 复用 Matrix Engine | P0 |
| PV Compute | 复用 Matrix Engine | P0 |
| Online Softmax | 专用状态管理与计算逻辑 | P0 |
| Reduction | Vector Engine 专用单元 | P0 |
| Exponential | Vector Special Function Unit | P0 |
| Tile Buffer | Local SRAM | P0 |
| DMA | 异步 KV/Q/K/V 搬运 | P0 |
| GQA/MQA | 硬件数据复用支持 | P0 |
| Multi-chip Attention | 分布式 Softmax Reduction | P1 |
| Attention Fusion Controller | 专用控制模块 | P1 |

这里 P0/P1 是的研究优先级，不代表最终实现顺序。

---

### 十一、接下来需要讨论一个非常关键的问题：Attention Engine 到底要专用到什么程度？

现在面临一个重要选择。

有三个方向：

| 方案 | 设计 | 特点 |
|---|---|---|
| A | 纯通用 Matrix + Vector | 灵活，但融合优化有限 |
| B | Matrix + Vector + Attention Controller | 通用性与专用化平衡 |
| C | 完整专用 Attention ASIC | 性能潜力高，但灵活性差 |

**的明确建议是 B。**

理由：

1. MorphArc 的核心定位是专用 AI Accelerator，但不是单一算子 ASIC。
2. Transformer Attention 算法还在持续演进。
3. FlashAttention、GQA、MQA、不同 Attention Mask 都需要支持。
4. Online Softmax 的状态管理很适合专用硬件。
5. QK、PV 本身仍然可以复用通用 Matrix Engine。
6. 未来 Diffusion、VLM 等工作负载也可能复用相同硬件。

因此， MorphArc 应该采用：

**可编程矩阵计算 + 可编程向量计算 + 专用 Attention 数据流控制。**

这是一个比较好的专用化与可扩展性平衡。

---

### 十二、下一阶段：KV Cache Architecture 深入设计

建议接下来重点研究 KV Cache。

原因是已经讨论了 Prefill Attention，但 Decode 阶段的核心瓶颈往往是 KV Cache 访问。

下一阶段应深入：

1. KV Cache 的完整内存布局。
2. MHA、GQA、MQA 对 KV Cache 的影响。
3. PagedAttention 的原理。
4. KV Cache Block 如何分配和回收。
5. KV Cache 如何在 HBM、SRAM 中分层存储。
6. KV Cache Quantization。
7. Prefix Cache 与共享前缀。
8. 多芯片 KV Cache Placement。
9. KV Cache Migration。
10. Continuous Batching 如何影响硬件设计。

最终要设计一套 MorphArc KV Cache Manager，并分析它与 HBM、DMA、NoC、Attention Engine 的协同关系。

** KV Cache Architecture 将会成为 MorphArc 区别于普通矩阵计算加速器的核心竞争力之一。**

进入 MorphArc 非常重要的一个设计专题：**KV Cache Architecture（键值缓存架构）**。

这一部分值得比普通的存储模块投入更多精力。原因是：在大模型推理中，KV Cache 不仅决定显存容量，还会影响 Decode 吞吐、并发请求数、请求延迟，以及多芯片之间的数据分布。

这次不仅学习 PagedAttention，还要尝试设计 MorphArc 自己的 KV Cache Manager。

### 第七阶段：KV Cache Architecture 深入设计

#### 一、首先理解 KV Cache 为什么存在

从 Attention 开始。

对于自回归模型，生成第 $t$ 个 Token 时，需要计算：

$$
Attention(Q_t,K_{1:t},V_{1:t})
$$

其中：

- $Q_t$：当前 Token 的 Query。
- $K_{1:t}$：从第一个 Token 到当前 Token 的所有 Key。
- $V_{1:t}$：从第一个 Token 到当前 Token 的所有 Value。

问题来了。

假设已经生成了 1000 个 Token。

现在需要生成第 1001 个 Token。

是否需要重新计算前 1000 个 Token 的 K、V？

实际上不需要。

因为 Transformer 的因果注意力具有一个重要性质：

**历史 Token 的 K、V 不会因为后续 Token 的生成而发生变化。**

所以可以缓存历史计算结果。

这就是 KV Cache。

##### 1.1 没有 KV Cache 会怎样？

假设生成 4 个 Token。

没有 KV Cache：

```text
生成 Token 1:
计算 K1, V1

生成 Token 2:
重新计算 K1, V1
计算 K2, V2

生成 Token 3:
重新计算 K1, V1
重新计算 K2, V2
计算 K3, V3

生成 Token 4:
重新计算 K1, V1
重新计算 K2, V2
重新计算 K3, V3
计算 K4, V4
```

有 KV Cache：

```text
生成 Token 1:
计算 K1, V1
保存 KV1

生成 Token 2:
计算 K2, V2
读取 KV1
保存 KV2

生成 Token 3:
计算 K3, V3
读取 KV1, KV2
保存 KV3

生成 Token 4:
计算 K4, V4
读取 KV1, KV2, KV3
保存 KV4
```

两种方式的主要区别：

- 没有 KV Cache：历史 K、V 被反复计算。
- 有 KV Cache：历史 K、V 只计算一次，后续直接读取。

注意，KV Cache 并没有消除历史信息的访问。

生成新 Token 时，仍然需要读取历史 K、V 来完成 Attention。

它主要避免了历史 K、V 的重复计算。

---

### 二、KV Cache 的容量到底有多大？

这是 KV Cache 设计的第一个核心问题。

先推导容量公式。

假设 Transformer 有：

- $L$：Transformer Layer 数量。
- $B$：Batch Size。
- $T$：当前上下文长度。
- $H_{kv}$：KV Head 数量。
- $d_h$：每个 Head 的维度。
- $b$：每个元素占用的字节数。

每一层需要保存：

$$
K\in\mathbb{R}^{B\times T\times H_{kv}\times d_h}
$$

$$
V\in\mathbb{R}^{B\times T\times H_{kv}\times d_h}
$$

因此：

$$
Memory_K=BTH_{kv}d_hb
$$

$$
Memory_V=BTH_{kv}d_hb
$$

所有 Layer：

$$
\boxed{
Memory_{KV}=2BLTH_{kv}d_hb
}
$$

这个公式非常重要。

它直接决定了 MorphArc 需要多少 HBM。

#### 2.1 实际计算一个模型

假设：

| 参数 | 数值 |
|---|---:|
| Layer | 80 |
| Query Heads | 64 |
| KV Heads | 8 |
| Head Dimension | 128 |
| Context Length | 8192 |
| Batch | 1 |
| Precision | BF16 |

每个元素：

$$
b=2Bytes
$$

代入：

$$
Memory_{KV}
=
2\times1\times80\times8192\times8\times128\times2
$$

得到：

$$
Memory_{KV}=2,684,354,560Bytes
$$

约为：

$$
\boxed{2.5GiB}
$$

如果同时服务 100 个这样的请求：

$$
Memory_{KV}\approx250GiB
$$

这还没有考虑内存管理元数据、分配对齐和碎片。

可以看出：

**KV Cache 的容量需求与并发请求数、上下文长度直接相关。**

这也是为什么 AI Accelerator 不能只关注模型权重存储，还必须把 KV Cache 当作一级架构问题。

#### 2.2 MHA、GQA、MQA 对容量的影响

假设：

$$
H_q=64
$$

分别考虑：

| Attention 类型 | KV Heads | KV Cache 相对容量 |
|---|---:|---:|
| MHA | 64 | 100% |
| GQA | 8 | 12.5% |
| MQA | 1 | 1.56% |

在其他参数相同的情况下，GQA 可以将 KV Cache 容量降低到 MHA 的八分之一。

MQA 则可以降低到六十四分之一。

但这不仅是容量优化。

它还会影响：

- HBM 读取量。
- SRAM 缓存需求。
- NoC 通信量。
- 多芯片 KV 分布。
- Attention Engine 的数据复用方式。

因此，建议 MorphArc 从第一版就支持 GQA/MQA 的原生数据布局。

---

### 三、PagedAttention：为什么不能直接使用连续内存？

现在进入 KV Cache 最重要的管理技术。

先假设一个简单场景。

有三个推理请求：

| Request | Context Length |
|---|---:|
| A | 1000 |
| B | 3000 |
| C | 5000 |

如果为每个请求预先分配最大长度 8192 的连续 KV Cache：

```text
Request A: [----------------8192----------------]
Request B: [----------------8192----------------]
Request C: [----------------8192----------------]
```

那么大量空间会被浪费。

而且，随着请求动态进入和退出，连续内存分配会产生严重的外部碎片。

这与操作系统内存管理中的问题非常相似。

#### 3.1 PagedAttention 的核心思想

PagedAttention 的思路：

**不再要求每个请求拥有一整块连续 KV Cache，而是把 KV Cache 切分成固定大小的 Block，按需分配。**

假设：

$$
BlockSize=16Tokens
$$

那么：

Request A：

$$
1000/16\approx63Blocks
$$

Request B：

$$
3000/16=188Blocks
$$

Request C：

$$
5000/16=313Blocks
$$

物理内存可以这样组织：

![图 42：PagedAttention 的核心思想](/assets/img/morpharc/flow-42.svg)

*图：自绘，图 42：PagedAttention 的核心思想（宽图，建议点开图片查看原尺寸）。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

注意，这里的映射是逻辑示意。

每个请求维护自己的 Block Table。

逻辑上的连续 Token，可以映射到物理上不连续的 Block。

#### 3.2 Block Table 如何工作？

假设：

$$
BlockSize=16
$$

请求已经有 40 个 Token。

那么：

- Logical Block 0：Token 0~15。
- Logical Block 1：Token 16~31。
- Logical Block 2：Token 32~39。

Block Table：

```text
Request A:

Logical Block     Physical Block
0                  12
1                   5
2                  27
```

现在访问 Token 35。

首先：

$$
LogicalBlockIndex=\lfloor35/16\rfloor=2
$$

然后：

$$
Offset=35\bmod16=3
$$

通过 Block Table：

$$
PhysicalBlock=27
$$

最终定位：

$$
PhysicalAddress=BlockBase(27)+3\times TokenStride
$$

这里的 TokenStride 需要根据具体的 KV 内存布局确定。

因此，PagedAttention 本质上引入了一层地址转换：

$$
LogicalToken
\rightarrow LogicalBlock
\rightarrow PhysicalBlock
\rightarrow PhysicalAddress
$$

这与虚拟内存分页的思想非常相似。

但需要区分：

PagedAttention 是 KV Cache 的逻辑分页和访问机制，不意味着必须完整实现 CPU MMU 那样的硬件虚拟内存系统。

---

### 四、MorphArc 应该如何设计 KV Cache 的内存布局？

这是非常值得深入的硬件设计问题。

先看一个简单布局：

$$
KV\in\mathbb{R}^{L\times2\times B\times T\times H_{kv}\times d_h}
$$

其中第二个维度表示 K 和 V。

但这种逻辑布局不一定是最佳物理布局。

需要考虑实际访问模式。

#### 4.1 Decode 的访问模式

生成一个 Token 时：

对于每个 Layer：

1. 读取当前 Query。
2. 读取历史 K。
3. 计算 QKᵀ。
4. Softmax。
5. 读取历史 V。
6. 计算加权结果。

因此 KV Cache 的主要访问模式是：

**按 Layer、按 KV Head、按 Token 序列读取。**

需要让连续 Token 的数据尽量具有较好的物理局部性。

一个候选布局：

```text
Layer 0
KV Head 0
Block 0
K: Token 0 ~ 15
V: Token 0 ~ 15

Block 1
K: Token 16 ~ 31
V: Token 16 ~ 31

KV Head 1
...
```

也可以考虑 K/V 分离存储：

```text
K Cache Pool
Layer 0
Head 0
Block 0
Block 1

V Cache Pool
Layer 0
Head 0
Block 0
Block 1
```

两者各有优势：

| 布局 | 优点 | 缺点 |
|---|---|---|
| K/V 交错 | K/V 相关数据可以靠近 | 可能影响单独访问 |
| K/V 分离 | 便于独立调度和 DMA | 需要管理两套地址 |
| 按 Head 分组 | 适合 Head Parallelism | 跨 Head 访问可能不连续 |
| 按 Token Block 分组 | 适合序列分块 | 需要处理 Head 维度布局 |

##### 的建议

MorphArc 第一版采用：

**Layer-major + KV-Head-major + Block-based 的逻辑布局，K/V 分离的物理存储池。**

这样做有几个好处：

1. 方便按 Layer 管理生命周期。
2. 方便按 KV Head 进行并行分配。
3. 方便 DMA 批量搬运 Block。
4. 方便 GQA 共享 KV。
5. 方便未来做多芯片 Head Sharding。

至于 K/V 是否在物理 HBM 地址上完全分离，还需要通过真实访问 Trace 验证。

---

### 五、KV Cache 应该放在哪里？HBM、SRAM 还是其他存储？

现在回到 MorphArc 的 Memory Hierarchy。

之前讨论了：

- Register。
- Local SRAM。
- Shared SRAM。
- HBM。
- Chip-to-Chip Interconnect。

那么 KV Cache 应该放在哪里？

采用分层管理。

![图 43：KV Cache 的存放层级](/assets/img/morpharc/flow-43.svg)

*图：自绘，图 43：KV Cache 的存放层级。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

具体分工：

| 存储层级 | KV Cache 的作用 |
|---|---|
| Register | 当前计算所需的局部操作数 |
| Local SRAM | 当前 K/V Tile |
| Shared SRAM | 多 Cluster 数据复用与暂存 |
| HBM | 完整 KV Cache 主存储 |
| Remote HBM | 多芯片分布式 KV Cache |

这里需要强调：

**不要试图把完整 KV Cache 放进 SRAM。**

因为随着上下文长度和并发请求增长，KV Cache 容量很容易达到数百 GB。

更合理的方式是：

- HBM 保存完整 KV Cache。
- DMA 将当前需要的 Block 搬入 SRAM。
- Attention Engine 处理 Tile。
- 处理完成后释放 SRAM Buffer。

这与 FlashAttention 的数据流设计天然契合。

#### 5.1 KV Cache Streaming

假设：

$$
T=8192
$$

$$
BlockSize=128
$$

那么一个请求的历史 KV 被切成：

$$
8192/128=64Blocks
$$

Decode 时：

```text
Load KV Block 0
Compute Attention Partial 0

Load KV Block 1
Compute Attention Partial 1

Load KV Block 2
Compute Attention Partial 2

...

Merge Online Softmax States
```

这里可以使用 Double Buffering：

- Buffer 0：正在计算 Block 0。
- Buffer 1：DMA 加载 Block 1。
- Buffer 0 计算完成后切换。
- Buffer 0 再加载 Block 2。

这样可以尽可能隐藏 DMA 延迟。

---

### 六、KV Cache 的带宽需求：Decode 为什么经常受内存限制？

现在做一个具体的性能分析。

假设：

- 80 层。
- Context Length = 8192。
- KV Heads = 8。
- Head Dimension = 128。
- BF16。

每次生成一个 Token，需要读取历史 KV。

理想读取量：

$$
Bytes_{KV}
=
2LTH_{kv}d_hb
$$

代入：

$$
=2\times80\times8192\times8\times128\times2
$$

$$
\approx2.5GiB
$$

也就是说，单个请求每生成一个 Token，完整读取历史 KV 的数据量大约是 2.5GiB。

假设 HBM 带宽为：

$$
BW=8TB/s
$$

理想读取时间：

$$
T=\frac{2.684GB}{8TB/s}
$$

$$
\approx0.336ms
$$

这是纯数据传输的理论下界。

实际还要考虑：

- HBM 访问效率。
- Block 地址转换。
- DMA 调度。
- SRAM 带宽。
- Attention 计算。
- 多请求竞争。
- 多芯片通信。

这里有一个重要发现：

**KV Cache 的性能优化，本质上是减少不必要的数据搬运，并尽可能提高有效内存带宽。**

因此 MorphArc 需要重点关注：

1. GQA/MQA。
2. KV Cache Quantization。
3. KV Block Layout。
4. DMA Coalescing。
5. SRAM Prefetch。
6. 多请求 KV 数据复用。

另外，不要孤立看 KV Cache 带宽。

对于大模型 Decode，模型权重通常也需要从 HBM 读取。KV Cache 与模型权重会共同竞争 HBM 带宽。

因此，真正需要建立的是：

$$
BW_{total}
=
BW_{weights}
+
BW_{KV}
+
BW_{activations}
+
BW_{other}
$$

并结合请求 Batch、上下文长度和模型并行方式进行建模。

---

### 七、KV Cache Quantization：如何进一步减少容量和带宽？

这是 MorphArc 非常值得考虑的优化。

假设原本使用 BF16：

$$
b=2Bytes
$$

如果使用 INT8：

$$
b=1Byte
$$

KV Cache 容量理论上减少一半。

如果使用 INT4：

$$
b=0.5Byte
$$

理论上减少到四分之一。

但这里存在一个问题：

K 和 V 对量化误差的敏感性并不完全相同。

#### 7.1 K 的作用

Attention Score：

$$
S=QK^T
$$

如果 K 发生量化误差：

$$
\hat K=K+\Delta K
$$

那么：

$$
\hat S=Q(K+\Delta K)^T
$$

$$
=QK^T+Q\Delta K^T
$$

也就是说，K 的误差会直接影响 Attention Logits。

而 Softmax 对 Logits 的变化可能比较敏感。

#### 7.2 V 的作用

Attention Output：

$$
O=PV
$$

如果：

$$
\hat V=V+\Delta V
$$

那么：

$$
\hat O=P(V+\Delta V)
$$

$$
=PV+P\Delta V
$$

因此 V 的量化误差会直接影响最终输出。

这两种误差传播路径不同。

所以不能简单认为 K、V 应该使用完全相同的量化配置。

#### 7.3 MorphArc 可以支持什么？

建议设计可配置的 KV Cache Quantization：

| 格式 | 每元素位数 | 相对 BF16 容量 |
|---|---:|---:|
| FP16/BF16 | 16 | 100% |
| FP8 | 8 | 50% |
| INT8 | 8 | 50% |
| INT4 | 4 | 25% |

实际还需要考虑 Scale、Zero Point 和对齐开销。

硬件上需要：

- Quantization Unit。
- Dequantization Unit。
- Scale Metadata。
- Block-level Quantization Metadata。

建议第一版优先支持 BF16 和 FP8/INT8。

INT4 可以作为后续研究方向，尤其要关注长上下文下的精度损失。

还可以研究一种混合精度策略：

- 最近的 KV Block 使用高精度。
- 较早的 KV Block 使用低精度。
- 对不同 Layer 采用不同量化配置。

但这需要实际模型精度实验支持，不能直接假设一定有收益。

---

### 八、Prefix Cache：多个请求如何共享 KV Cache？

这是另一个非常有价值的优化。

假设两个用户发送：

```text
Request A:
请介绍一下 Transformer 的 Attention 原理...

Request B:
请介绍一下 Transformer 的 Attention 原理...
```

如果前缀完全一致，那么前缀对应的 KV Cache 理论上可以共享。

否则，需要分别计算和保存两份。

Prefix Cache 的核心思想：

**相同前缀对应的 KV Block 可以被多个请求引用。**

例如：

![图 44：Prefix Cache：多个请求如何共享 KV Cache？](/assets/img/morpharc/flow-44.svg)

*图：自绘，图 44：Prefix Cache：多个请求如何共享 KV Cache？。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这里需要两个机制。

##### 8.1 Reference Counting

每个物理 Block 维护引用计数：

```text
Block 100:
ref_count = 3
```

三个请求共享这个 Block。

当一个请求结束时：

$$
ref\_count=ref\_count-1
$$

只有：

$$
ref\_count=0
$$

才真正释放 Block。

##### 8.2 Copy-on-Write

如果请求需要修改共享 Block，就不能直接覆盖。

应该分配新的物理 Block，然后复制或重新计算需要修改的内容。

对于 KV Cache，历史前缀通常是不可变的，因此可以很好地利用这种共享机制。

##### 一个重要的工程细节

Prefix Cache 的 Key 不能只由 Token ID 决定。

还需要考虑：

- Model Version。
- LoRA / Adapter。
- Position Encoding 配置。
- Attention Mask。
- 多模态输入对应的上下文。
- 其他影响 KV 计算结果的模型配置。

另外，跨租户共享还必须考虑数据隔离和安全策略。

---

### 九、多芯片 KV Cache：这是 MorphArc 的长期核心设计

回到前述终极目标：

**MorphArc 必须支持多芯片，而且芯片数量可能与模型大小、服务 QPS 有关。**

这意味着不能只设计单芯片 KV Cache。

必须从一开始考虑分布式 KV Cache。

有两种主要方案。

#### 9.1 方案一：按 KV Head 切分

假设有 4 颗芯片：

- Chip 0：KV Head 0~1。
- Chip 1：KV Head 2~3。
- Chip 2：KV Head 4~5。
- Chip 3：KV Head 6~7。

每个芯片保存一部分 KV Cache。

![图 45：方案一：按 KV Head 切分](/assets/img/morpharc/flow-45.svg)

*图：自绘，图 45：方案一：按 KV Head 切分。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

优点：

- 不同 KV Head 可以独立计算。
- 不需要对同一个 Head 的 KV 进行跨芯片拆分。
- 适合 Head Parallelism。

缺点：

- GQA 下需要注意 Query Head 和 KV Head 的映射。
- Head 数量可能无法均匀分配。
- 需要在后续 Output Projection 阶段考虑结果合并。

#### 9.2 方案二：按 Sequence 切分

假设：

$$
T=8192
$$

分成 4 份：

| 芯片 | KV Token Range |
|---|---|
| Chip 0 | 0~2047 |
| Chip 1 | 2048~4095 |
| Chip 2 | 4096~6143 |
| Chip 3 | 6144~8191 |

每个芯片只保存一部分历史 KV。

每个芯片计算局部 Attention。

得到：

$$
(m_i,l_i,o_i)
$$

其中：

$$
m_i=\max_j S_{ij}
$$

$$
l_i=\sum_j e^{S_{ij}-m_i}
$$

$$
o_i=\sum_j e^{S_{ij}-m_i}V_j
$$

然后进行全局合并：

$$
m=\max_i m_i
$$

$$
l=\sum_i e^{m_i-m}l_i
$$

$$
o=\sum_i e^{m_i-m}o_i
$$

最终：

$$
\boxed{O=o/l}
$$

这意味着：

每个芯片不需要把完整的 Score Matrix 传给其他芯片。

只需要交换：

- 局部最大值 $m_i$。
- 局部 Normalizer $l_i$。
- 局部加权输出 $o_i$。

这是一个非常有价值的分布式 Attention 方案。

不过，它也有代价：

- Query 需要分发。
- 每个芯片需要读取自己的 KV。
- 最终需要跨芯片 Reduction。
- 每个 Decode Token 都可能触发跨芯片通信。

因此，Sequence Parallelism 不一定总是优于 Head Parallelism。

需要根据上下文长度、芯片间带宽和延迟进行选择。

---

### 十、KV Cache Migration：运行时如何在芯片间迁移？

这里引入一个更偏系统设计的问题。

假设：

- 一个请求当前在 Chip 0 上运行。
- Chip 0 的 HBM 已经比较紧张。
- Chip 1 还有充足容量。

能否把这个请求的 KV Cache 迁移到 Chip 1？

可以，但需要考虑成本。

假设 KV Cache 大小为：

$$
S_{KV}=2.5GiB
$$

芯片间有效带宽：

$$
BW=400GB/s
$$

理论迁移时间：

$$
T=\frac{2.684GB}{400GB/s}
$$

$$
\approx6.71ms
$$

这里还没有考虑协议、DMA、链路竞争和同步。

如果请求只剩下很短的生成阶段，迁移可能得不偿失。

所以 MorphArc Runtime 应该具备：

##### 迁移决策模型

$$
Benefit_{migration}
=
Cost_{current}
-
Cost_{remote}
-
Cost_{migration}
$$

只有迁移带来的未来收益足以覆盖迁移成本，才值得迁移。

建议：

- 默认保持 KV Cache Placement 稳定。
- 支持请求级别的迁移。
- 优先迁移较冷的 KV Block。
- 支持异步 P2P DMA。
- 使用版本号和状态同步保证迁移一致性。

对于正在执行的请求，还需要明确迁移期间的写入同步策略，避免丢失新生成 Token 对应的 KV。

---

### 十一、MorphArc KV Cache Manager：建议的完整架构

现在把前面的知识整合起来。

建议 KV Cache Manager 不只是一个内存分配器，而是一个独立的 Runtime 子系统。

![图 46：MorphArc KV Cache Manager：建议的完整架构](/assets/img/morpharc/flow-46.svg)

*图：自绘，图 46：MorphArc KV Cache Manager：建议的完整架构（宽图，建议点开图片查看原尺寸）。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

#### 11.1 核心模块职责

| 模块 | 职责 | 优先级 |
|---|---|---|
| Block Allocator | KV Block 分配和释放 | P0 |
| Block Table Manager | 逻辑到物理地址映射 | P0 |
| DMA Scheduler | KV 数据搬运 | P0 |
| Placement Manager | 决定 KV 存储位置 | P0 |
| Prefetch Engine | 提前加载 KV Block | P0 |
| Quantization Manager | KV 量化和反量化 | P1 |
| Prefix Cache | 前缀共享 | P1 |
| Reference Counter | 共享 Block 生命周期管理 | P1 |
| Migration Manager | 多芯片迁移 | P1 |
| Eviction Manager | 容量不足时回收 | P1 |

建议第一版先把 P0 做扎实。

不要一开始就引入复杂的跨芯片迁移和 KV 压缩策略。

---

### 十二、一个重要的架构问题：KV Cache 的管理应该放在硬件还是软件？

倾向于采用软硬件协同设计。

| 功能 | 建议归属 |
|---|---|
| Block 分配策略 | Runtime |
| Block Table 管理 | Runtime |
| Prefix Cache | Runtime |
| 请求生命周期 | Runtime |
| 物理地址映射 | 硬件辅助 |
| DMA 搬运 | 硬件 |
| KV Prefetch | 硬件 + Runtime |
| Quantization / Dequantization | 硬件 |
| SRAM Buffer 管理 | 硬件 |
| 跨芯片 DMA | 硬件 + Runtime |
| 迁移决策 | Runtime |

为什么不全部做成硬件？

因为推理服务具有很强的动态性：

- 请求随时进入。
- 请求随时结束。
- Context Length 不固定。
- Batch 不断变化。
- Prefix 共享关系动态变化。
- 不同模型的 KV 布局可能不同。

这些更适合由 Runtime 管理。

而硬件应该提供高性能的基础能力。

---

### 十三、对 MorphArc KV Cache 的初步架构决策

综合前面的分析，建议形成以下设计基线：

| 维度 | MorphArc 设计建议 |
|---|---|
| 主存储 | HBM |
| 高速缓存 | Local SRAM + Shared SRAM |
| 组织方式 | Block-based |
| 默认 Block | 可配置，先研究 16/32/64 Token |
| 地址管理 | Logical-to-Physical Block Table |
| 物理布局 | Layer-major + KV-Head-major |
| K/V 存储 | 逻辑统一管理，物理可分离 |
| 精度 | BF16/FP16，扩展 FP8/INT8 |
| Attention | Streaming + Online Softmax |
| GQA/MQA | 原生支持 |
| Prefix Cache | 支持共享与 Copy-on-Write |
| 多芯片 | Head Sharding 优先研究，Sequence Sharding 作为扩展 |
| 数据搬运 | Asynchronous P2P DMA |
| 调度 | Topology-aware Runtime |

其中 Block Size 不能直接拍板。

需要通过真实请求长度分布、DMA 粒度、内部碎片和 Block Table 开销进行实验。

---

### 十四、一个更重要的思考：MorphArc 的芯片数量应该如何决定？

前述设计约束：

> 设计约束：终极目标需支持多芯片，芯片数量与模型大小、服务 QPS 相关。

现在可以开始建立一个初步的多芯片容量模型。

假设：

- 模型参数量：$P$。
- 权重精度：$b_w$。
- 单芯片 HBM 容量：$C_{HBM}$。
- KV Cache 总需求：$C_{KV}$。
- 其他运行时内存：$C_{other}$。

那么最基本的容量约束：

$$
N_{chip}
\geq
\left\lceil
\frac{P b_w+C_{KV}+C_{other}}
{C_{HBM}}
\right\rceil
$$

这里的 $P b_w$ 表示模型权重总字节数，暂时忽略量化 Scale 和对齐开销。

但容量只是第一个约束。

还需要考虑带宽：

$$
N_{chip}
\geq
\left\lceil
\frac{BW_{required}}{BW_{chip}}
\right\rceil
$$

以及计算能力：

$$
N_{chip}
\geq
\left\lceil
\frac{FLOPS_{required}}{FLOPS_{chip}}
\right\rceil
$$

因此：

$$
\boxed{
N_{chip}
\geq
\max(N_{capacity},N_{bandwidth},N_{compute})
}
$$

这只是理想下界。

实际还需要考虑通信开销、负载不均衡、冗余容量和可用性。

更重要的是，QPS 与芯片数量之间并不是简单线性关系。

例如：

- 增加芯片可能增加 HBM 带宽。
- 增加芯片可能提高模型并行度。
- 增加芯片也可能增加通信开销。
- Continuous Batching 可以提高权重复用效率。
- 但更大的 Batch 会增加 KV Cache 占用。

所以 MorphArc 最终需要一个：

**Workload-aware Multi-chip Capacity & Performance Planner。**

它根据：

- 模型大小。
- 权重精度。
- 上下文长度分布。
- 输入 Token 数。
- 输出 Token 数。
- QPS。
- TTFT 要求。
- TPOT 要求。
- 并发请求数。

自动估算需要多少芯片，以及应该采用什么并行策略。

这会是 MorphArc 非常有价值的系统能力。

---

### 十五、下一阶段：Continuous Batching 与推理调度架构

到目前为止，已经学习了：

1. Transformer 推理计算图。
2. Attention Engine。
3. FlashAttention。
4. Online Softmax。
5. KV Cache。
6. PagedAttention。
7. Prefix Cache。
8. KV Quantization。
9. 多芯片 KV Cache Placement。

接下来，建议进入另一个核心问题：

**如何让 MorphArc 同时服务大量不同长度、不同生成速度的请求？**

这就涉及 Continuous Batching。

下一阶段重点研究：

- Static Batching 与 Continuous Batching 的区别。
- Prefill / Decode 解耦。
- Chunked Prefill。
- Iteration-level Scheduling。
- KV Cache Block 分配与调度的关系。
- 请求抢占与恢复。
- SLA 感知调度。
- Prefill/Decode Disaggregation。
- 多芯片负载均衡。
- QPS、TTFT、TPOT 与芯片数量之间的数学关系。

建议这部分不仅讨论推理 Runtime，还要开始设计 MorphArc 的 **Inference Scheduler**。

因为到这里，已经逐渐从单纯的芯片微架构设计，进入完整 AI Accelerator 系统设计。

而 MorphArc 最终真正的竞争力，应该来自：

**Compute Architecture + Memory Architecture + Interconnect + Compiler + Runtime 的联合优化。**

## 9 目标收敛：MorphArc ISA Architecture

**如果 MorphArc 的核心目标是设计一套可用于 AI 加速芯片的架构方案，并实现对应的 ISA 和功能仿真，那么下一阶段不应该继续深入 Inference Scheduler、Continuous Batching 等推理系统问题。**

这些内容有价值，但它们属于芯片之上的 Runtime 和服务系统，不是当前最需要解决的问题。

可将目标重新收敛。

### 一、重新明确 MorphArc 的最终目标

MorphArc 最终需要交付三个核心成果：

| 交付物 | 目标 | 重要性 |
|---|---|---|
| Chip Architecture | 完整的 AI Accelerator 芯片架构 | P0 |
| ISA | 与芯片架构匹配的指令集及执行语义 | P0 |
| Functional Simulator | 能够正确执行 ISA、验证功能的仿真器 | P0 |

未来再逐步扩展：

- Performance Simulator
- Cycle-Accurate Simulator
- Multi-chip Simulator
- Compiler Backend
- Runtime

这里要特别区分两件事：

**Functional Simulator 不等于 Performance Simulator。**

Functional Simulator 主要回答：

- 指令是否合法？
- 指令执行结果是否正确？
- 数据类型转换是否正确？
- 内存访问是否正确？
- 不同计算单元之间的协作是否正确？
- DMA 是否正确完成数据搬运？
- 多芯片之间的数据传输是否正确？

Performance Simulator 才回答：

- 执行需要多少周期？
- PE 利用率是多少？
- SRAM Bank Conflict 有多少？
- NoC 是否拥塞？
- DMA 与计算是否能够重叠？

应该先把前者做

---

### 二、之前讨论的哪些内容需要保留？

实际上，之前的讨论并没有浪费。

它们正好构成 ISA 设计的硬件基础。

| 已讨论内容 | 对 ISA 设计的价值 |
|---|---|
| Compute Cluster | 确定指令执行主体 |
| Matrix Engine | 定义矩阵计算指令 |
| Vector Engine | 定义向量计算指令 |
| Systolic Array | 决定 GEMM 执行语义 |
| SRAM Architecture | 定义地址空间和数据搬运 |
| DMA | 定义异步数据传输指令 |
| NoC | 定义跨 Cluster 通信 |
| Attention Engine | 决定是否需要专用指令 |
| KV Cache | 提供真实工作负载和内存访问需求 |
| Multi-chip Interconnect | 决定多芯片指令和通信抽象 |

但还缺少一个非常关键的环节：

**把这些硬件模块转化为一套完整的计算机执行模型。**

这就是下一阶段的工作。

---

### 三、建议下一阶段正式进入：MorphArc ISA Architecture

这是目前最值得投入精力的方向。

首先需要理解：AI Accelerator 的 ISA 不一定等于传统 CPU 的 ISA。

传统 CPU ISA：

```text
ADD R1, R2, R3
MUL R4, R5, R6
LOAD R1, [ADDR]
STORE [ADDR], R1
```

它通常围绕通用寄存器、标量运算和控制流设计。

但 MorphArc 是一个异构 AI Accelerator。

它需要描述：

- Matrix Compute
- Vector Compute
- Memory Movement
- Synchronization
- Tensor Operations
- Multi-chip Communication

因此，建议 MorphArc 采用：

**异构、分层、面向数据流的 Accelerator ISA。**

#### 3.1 首先设计 ISA 的整体分层

建议分成四层：

![图 47：首先设计 ISA 的整体分层](/assets/img/morpharc/flow-47.svg)

*图：自绘，图 47：首先设计 ISA 的整体分层（宽图，建议点开图片查看原尺寸）。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

这里最重要的是 Architectural ISA。

它定义软件可以观察到的硬件能力和行为。

例如：

一个 GEMM 指令不应该仅仅表示执行一次矩阵乘法，还需要明确：

- 输入矩阵地址。
- 输出矩阵地址。
- M、N、K。
- 数据类型。
- Tile 配置。
- 累加精度。
- 内存布局。
- 是否允许异步执行。
- 完成事件如何通知。

这些才是真正需要定义的 ISA 语义。

---

### 四、MorphArc ISA 应该包含哪些指令？

建议先划分为六大类。

#### 4.1 Matrix ISA

负责矩阵计算。

初步指令：

| 指令 | 功能 |
|---|---|
| MATMUL | 矩阵乘法 |
| MATMUL_ACC | 矩阵乘法并累加 |
| MATMUL_TRANS | 支持转置操作数 |
| MATMUL_CONFIG | 配置计算阵列 |
| MATMUL_WAIT | 等待矩阵计算完成 |

需要支持：

- FP16
- BF16
- FP8
- INT8
- INT32 Accumulation
- 不同 Tile Size
- 不同 Layout

例如：

```text
MATMUL {
A = 0x100000,
B = 0x200000,
C = 0x300000,

M = 128,
N = 128,
K = 64,

INPUT_TYPE = FP16,
ACC_TYPE = FP32
}
```

这是概念性指令表示，最终需要确定二进制编码和操作数规范。

#### 4.2 Vector ISA

负责向量计算。

| 指令 | 功能 |
|---|---|
| VADD | 向量加法 |
| VMUL | 向量乘法 |
| VDIV | 向量除法 |
| VEXP | 指数 |
| VRSQRT | 倒数平方根 |
| VREDUCE_SUM | 求和归约 |
| VREDUCE_MAX | 最大值归约 |
| VACT | 激活函数 |
| VNORM | 归一化 |

需要特别考虑 Reduction 的执行语义。

因为 Softmax、RMSNorm、LayerNorm 都依赖 Reduction。

#### 4.3 Memory ISA

负责数据搬运。

| 指令 | 功能 |
|---|---|
| LOAD | 加载数据 |
| STORE | 写入数据 |
| DMA_COPY | 异步数据复制 |
| DMA_GATHER | 非连续数据收集 |
| DMA_SCATTER | 非连续数据分发 |
| PREFETCH | 预取数据 |
| MEM_FENCE | 内存访问顺序约束 |

DMA ISA 是 MorphArc 非常重要的一部分。

因为之前已经确定采用：

Local SRAM + Shared SRAM + HBM 的分层存储结构。

#### 4.4 Control & Synchronization ISA

负责异构计算单元之间的协调。

| 指令 | 功能 |
|---|---|
| WAIT | 等待指定事件 |
| SIGNAL | 产生完成事件 |
| BARRIER | 同步 |
| FENCE | 内存顺序约束 |
| EVENT_CREATE | 创建事件 |
| EVENT_WAIT | 等待事件 |

这里需要仔细区分：

- 计算完成。
- DMA 完成。
- 内存写入对其他单元可见。
- 多 Cluster 同步。

不能把它们简单地混为一个 WAIT。

#### 4.5 Attention ISA

这里倾向于谨慎设计。

不建议一开始就设计大量 Attention 专用算术指令。

可以先提供一个融合执行指令：

```text
ATTENTION {
Q = ...,
K = ...,
V = ...,

HEAD_DIM = 128,
SEQ_LEN = 8192,

MODE = PREFILL,
MASK = CAUSAL,

PRECISION = FP16
}
```

由 Attention Controller 调度 Matrix Engine 和 Vector Engine。

但需要明确它的数值语义、内存访问范围、同步行为以及对 KV Cache 的支持方式。

这样未来 FlashAttention 算法变化时，不必频繁修改底层 ISA。

#### 4.6 Multi-chip Communication ISA

这是需要从一开始考虑的。

虽然第一版可以只在单芯片实现，但 ISA 必须预留多芯片扩展能力。

初步指令：

| 指令 | 功能 |
|---|---|
| P2P_SEND | 向其他芯片发送数据 |
| P2P_RECV | 接收其他芯片数据 |
| P2P_COPY | 芯片间 DMA |
| ALL_REDUCE | 集体归约 |
| BROADCAST | 广播 |
| COLLECTIVE_WAIT | 等待通信完成 |

需要注意，这些是候选架构级操作，不意味着都应该编码成单条硬件指令。部分操作可能由多个底层命令组合实现。

---

### 五、Functional Simulator 应该怎么设计？

这是第二个核心交付物。

建议不要把仿真器做成一个简单的 Python 函数集合。

而应该将它设计成一个真正的 ISA 执行环境。

架构：

![图 48：Functional Simulator 设计](/assets/img/morpharc/flow-48.svg)

*图：自绘，图 48：Functional Simulator 设计。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

#### 5.1 每个硬件模块都有自己的行为模型

例如 Matrix Engine：

输入：

$$
A\in R^{M\times K}
$$

$$
B\in R^{K\times N}
$$

输出：

$$
C=AB
$$

Functional Simulator 可以使用 PyTorch 或 NumPy 实现数学语义。

但它需要遵循 MorphArc 的数据类型、累加精度、舍入和溢出规则。

例如：

```python
def execute_matmul(A, B, config):
# Validate shapes
# Validate precision
# Execute according to ISA semantics
# Apply accumulation precision
# Apply output conversion
return C
```

这里的 Python 只是参考实现。

最终需要保证它与 ISA 规范一致。

#### 5.2 Memory Model

这是仿真器中最容易被低估的部分。

不能简单地使用 Python Dict 存储所有 Tensor。

应该建立明确的地址空间：

```text
MorphArc Address Space

0x0000_0000 - 0x0FFF_FFFF : Local SRAM
0x1000_0000 - 0x1FFF_FFFF : Shared SRAM
0x2000_0000 - 0xFFFF_FFFF : HBM
```

以上地址范围仅用于说明。

真正的地址映射需要由架构配置定义。

Memory Model 至少需要支持：

- Allocation。
- Load / Store。
- Address Validation。
- Alignment。
- Memory Bounds。
- Bank Mapping。
- Memory Copy。
- 多芯片地址空间。

这样才能验证 DMA、Matrix Engine 和 Vector Engine 是否正确协作。

#### 5.3 Execution Model

还有一个关键问题：

MorphArc 是同步执行还是异步执行？

建议是：

**采用异步 Command Queue + Event Synchronization 模型。**

例如：

```text
Queue 0:
DMA_LOAD A
SIGNAL E0

Queue 1:
WAIT E0
MATMUL A, B, C
SIGNAL E1

Queue 2:
WAIT E1
VECTOR_RELU C
```

这能让 Functional Simulator 验证真实硬件执行中的依赖关系。

即使第一版不模拟周期，也必须正确处理命令依赖和异步完成。

---

### 六、建议的开发路线

现在把整个项目的开发顺序重新确定下来。

| 阶段 | 工作内容 | 交付物 |
|---|---|---|
| Phase 1 | Architecture Specification | 完整芯片架构文档 |
| Phase 2 | ISA Specification | 指令集规范 |
| Phase 3 | ISA Assembler / Decoder | 指令编码和解码器 |
| Phase 4 | Functional Simulator | 可执行 ISA 的功能仿真器 |
| Phase 5 | Validation & Testing | 完整指令测试体系 |
| Phase 6 | Performance Simulator | 架构性能仿真 |
| Phase 7 | Multi-chip Simulation | 多芯片仿真 |
| Phase 8 | Compiler Integration | 编译器后端 |

其中 Phase 1~5 是当前的核心目标。

特别建议：**ISA Specification 必须先于 Simulator 实现。**

否则很容易出现 Simulator 实现了一套行为，后来 ISA 又定义了另一套行为的问题。

---

### 七、关于 MorphArc 的一个重要设计建议

应不要把 ISA 设计得过于接近某个具体模型。

例如，不要因为当前重点是 Transformer，就把：

- RMSNorm
- RoPE
- SwiGLU
- FlashAttention

全部做成固定功能指令。

更合理的是：

| 层次 | 设计 |
|---|---|
| 底层 ISA | Matrix、Vector、Memory、Control |
| 中层指令 | GEMM、Reduction、DMA、Sync |
| 高层融合操作 | Attention、Norm 等可选执行单元 |
| 软件层 | Transformer、Diffusion、VLM 等算子映射 |

这样 MorphArc 才能支持未来更多 AI 工作负载。

而且这也符合之前讨论的专用化与通用性的平衡。

---

### 八、接下来建议先做一件事：冻结 MorphArc Architecture Specification

在开始写 ISA 之前，必须先把芯片架构的边界明确下来。

需要正式定义：

1. Chip Topology：芯片包含多少 Compute Cluster。
2. Compute Cluster：Matrix、Vector、Scalar Engine 的组成。
3. Memory Hierarchy：Register、Local SRAM、Shared SRAM、HBM。
4. Interconnect：NoC 拓扑和通信机制。
5. Execution Model：Command Queue、异步执行和同步。
6. Precision Model：FP16、BF16、FP8、INT8 等。
7. Multi-chip Model：芯片间连接和地址空间。
8. ISA Boundary：哪些硬件能力必须暴露给软件。

这里有一个建议：

**第一版先采用参数化架构，而不是立即锁定具体芯片规格。**

例如：

```yaml
architecture:
chip:
num_clusters: configurable

cluster:
matrix_engines: configurable
vector_engines: configurable
local_sram_size: configurable

memory:
shared_sram_size: configurable
hbm_capacity: configurable

interconnect:
noc_topology: mesh
multi_chip: enabled

isa:
matrix: enabled
vector: enabled
dma: enabled
synchronization: enabled
multi_chip: enabled
```

这样可以在同一套 ISA 和仿真器下研究不同芯片配置。

---

#### 的建议：下一节正式开始设计 MorphArc Architecture Specification

应下一阶段不再只是讲知识，而是开始形成正式的工程设计文档。

建议依次完成：

1. MorphArc Overall Architecture。
2. Chip Topology。
3. Compute Cluster Microarchitecture。
4. Matrix Engine Specification。
5. Vector Engine Specification。
6. Memory Subsystem Specification。
7. DMA Architecture。
8. NoC Architecture。
9. Execution Model。
10. Multi-chip Architecture。
11. ISA Design Requirements。

最终形成一份能够直接指导 Codex 开发 ISA 和 Functional Simulator 的架构规范。

**现在应该从学习芯片架构，正式转向设计 MorphArc 芯片架构。**

## 10 工程交付：架构规范、ISA 与 Functional Simulator

> 目标不是做一个模拟 GPU 使用体验的软件，而是要构建一个可以描述、执行、验证 AI Accelerator 芯片架构的工程系统。

#### 一、确定 MorphArc 的最终交付目标

可将项目分成三个核心部分：

![图 49：确定 MorphArc 的最终交付目标](/assets/img/morpharc/flow-49.svg)

*图：自绘，图 49：确定 MorphArc 的最终交付目标（宽图，建议点开图片查看原尺寸）。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

##### P0：Chip Architecture

需要正式定义：

| 子系统 | 设计内容 |
|---|---|
| Chip Topology | 芯片整体结构 |
| Compute Cluster | 计算集群组织 |
| Matrix Engine | Systolic Array、MAC、Accumulator |
| Vector Engine | SIMD、Reduction、Special Functions |
| Memory Subsystem | Local SRAM、Shared SRAM、HBM |
| DMA Engine | 数据搬运 |
| NoC | 片上互联 |
| Execution Controller | 指令分发与执行协调 |
| Chip Interconnect | 多芯片互联接口 |

##### P0：ISA

需要定义：

- ISA 架构和版本。
- 指令分类。
- 操作数格式。
- 数据类型。
- 地址空间。
- 执行语义。
- 异步执行。
- Event / Barrier / Fence。
- 错误处理。
- 多芯片扩展接口。

##### P0：Functional Simulator

需要实现：

- Instruction Decoder。
- Instruction Dispatcher。
- Matrix Engine Functional Model。
- Vector Engine Functional Model。
- Memory Model。
- DMA Model。
- Event / Synchronization Model。
- Execution Trace。
- Correctness Checker。

第一版不追求周期精确，但必须保证指令语义和数据结果正确。

---

### 二、先确定几个关键架构决策

采用以下设计基线。

| 维度 | MorphArc V0.1 |
|---|---|
| 芯片类型 | 专用 AI Accelerator |
| 首要场景 | LLM Inference |
| 芯片数量 | 单芯片实现，多芯片架构预留 |
| Compute Organization | 多个 Compute Cluster |
| Matrix Engine | 参数化 Systolic Array |
| Vector Engine | SIMD + Reduction |
| Memory | Local SRAM + Shared SRAM + HBM |
| Data Movement | 独立 DMA |
| Execution Model | Command Queue |
| Synchronization | Event + Barrier + Fence |
| ISA 类型 | Descriptor-based Accelerator ISA |
| Simulator | Deterministic Functional Simulator |
| 实现语言 | C++ 为主，Python 辅助验证 |
| Build | CMake |

这里特别强调一个设计选择：

**建议 MorphArc 采用 Descriptor-based ISA，而不是直接模仿传统 CPU 的通用寄存器指令集。**

因为的核心计算单元是 Matrix、Vector、DMA 等异构 Engine。

例如：

```text
MATMUL {
A: 0x100000
B: 0x200000
C: 0x300000

M: 128
N: 128
K: 64

INPUT_DTYPE: FP16
ACC_DTYPE: FP32
}
```

它表达的是一个完整的硬件计算任务，而不只是一个标量运算。

---

### 三、第一轮 ISA 设计

先建立六个指令类别。

| 指令类别 | 核心指令 | 对应硬件 |
|---|---|---|
| Matrix | MATMUL、MATMUL_ACC | Matrix Engine |
| Vector | VADD、VMUL、VEXP、REDUCE | Vector Engine |
| Memory | DMA_COPY、PREFETCH、LOAD、STORE | DMA / Memory |
| Synchronization | EVENT_RECORD、EVENT_WAIT、BARRIER、FENCE | Controller |
| Configuration | SET_ENGINE_CONFIG | Engine Controller |
| Communication | P2P_COPY、BROADCAST、ALL_REDUCE | Chip Interconnect |

其中 Attention 暂时不作为基础 ISA 指令，而作为未来可以由底层 Matrix、Vector、Memory 指令组合实现的融合操作。

这样可以避免 ISA 与某一代 Attention 算法过度绑定。

---

### 四、第一轮 Functional Simulator 实现目标

建议第一版直接实现一个完整的最小执行闭环。

![图 50：第一轮 Functional Simulator 实现目标](/assets/img/morpharc/flow-50.svg)

*图：自绘，图 50：第一轮 Functional Simulator 实现目标。结构对照 [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)，未搬用原图。*

第一轮不要贪多。

建议实现以下完整流程：

```text
1. Allocate HBM Memory
2. Allocate Local SRAM
3. DMA_COPY A -> Local SRAM
4. DMA_COPY B -> Local SRAM
5. EVENT_WAIT
6. MATMUL(A, B, C)
7. EVENT_RECORD
8. DMA_COPY C -> HBM
9. EVENT_WAIT
10. Validate Result
```

通过这个例子，可以验证：

- 内存地址是否正确。
- DMA 是否正确。
- Matrix Engine 是否正确。
- 指令依赖是否正确。
- Event 是否正确。
- 异步 Buffer 生命周期是否正确。
- 最终计算结果是否与参考实现一致。

这比先实现几十条孤立指令更有价值。

---

### 五、工程实施准备

现有 MorphArc 工程的开发规范：

- 有 `AGENTS.md`。
- 已有 CMake 工程。
- MA-001 曾完成基础构建和测试。
- 要求每次选择一个 ready task。
- 架构变化必须记录 ADR。
- 必须有测试证据，不能虚报通过。

有一点需要特别处理：旧版项目规范曾将 MorphArc 定义为通用 Compiler/Runtime 项目。现在的目标已经明确转向芯片架构、ISA 和功能仿真，需要通过 ADR 正式记录这个方向调整，不能让旧规范与新目标冲突。

#### 第一阶段开发任务书

```text
正式启动 MorphArc Chip Architecture & ISA 项目。

项目最终目标：

设计一套面向大模型推理的专用 AI Accelerator 芯片架构，
定义其完整 ISA，并实现能够执行该 ISA 的 Functional Simulator。

终极目标必须支持多芯片。
第一阶段先实现单芯片，但架构、地址空间、执行模型和
Simulator 必须为未来多芯片扩展预留合理接口。

本轮工作必须遵循以下要求。

====================================
Phase 0: Repository Audit
====================================

首先检查：

1. 当前工作目录和 Git 状态。
2. AGENTS.md。
3. README。
4. docs/architecture.md。
5. docs/roadmap.md。
6. tasks/ 下的任务及依赖。
7. 当前 CMake 工程。
8. 已有测试和实现。

不要覆盖已有工作，不要假设之前的设计已经实现。

特别检查旧版 Compiler/Runtime 设计与本次
Chip Architecture + ISA + Functional Simulator
目标之间的冲突。

通过 ADR 正式记录项目方向调整。

====================================
Phase 1: Architecture Specification
====================================

建立正式的 MorphArc Chip Architecture Specification。

必须覆盖：

1. Overall Chip Architecture
2. Chip Topology
3. Compute Cluster
4. Matrix Engine
5. Vector Engine
6. Memory Subsystem
7. DMA Architecture
8. NoC Architecture
9. Execution Controller
10. Execution Model
11. Multi-chip Architecture

要求：

- 参数化设计，不锁死 Cluster 数量。
- Matrix Array 尺寸可配置。
- Memory Capacity 可配置。
- Engine 数量可配置。
- 明确每个模块的接口。
- 明确模块之间的数据流。
- 明确资源所有权。
- 明确同步和异步语义。
- 标注已经确定的决策和待验证的设计假设。

所有架构图优先使用 Mermaid。

====================================
Phase 2: ISA Specification
====================================

建立 MorphArc ISA Specification V0.1。

采用 Descriptor-based Accelerator ISA。

首先定义：

1. ISA Version
2. Instruction Format
3. Operand Format
4. Data Types
5. Address Spaces
6. Execution Semantics
7. Error Semantics
8. Synchronization Semantics

指令分类：

Matrix:
- MATMUL
- MATMUL_ACC

Vector:
- VADD
- VMUL
- VEXP
- REDUCE_SUM
- REDUCE_MAX

Memory:
- DMA_COPY
- PREFETCH
- LOAD
- STORE

Control:
- EVENT_RECORD
- EVENT_WAIT
- BARRIER
- FENCE

Configuration:
- SET_ENGINE_CONFIG

多芯片通信预留：
- P2P_COPY
- BROADCAST
- ALL_REDUCE

注意：
多芯片指令可以先定义接口和语义，不要求本轮全部实现。

每条指令必须明确：
- 输入参数
- 输入数据类型
- 输出数据类型
- Shape
- Alignment
- Memory Access
- Side Effects
- Completion Semantics
- Error Conditions

不要仅定义指令名称。

====================================
Phase 3: Functional Simulator
====================================

在现有工程结构上实现 Functional Simulator。

核心模块：

1. Instruction Decoder
2. Instruction Validator
3. Instruction Dispatcher
4. Matrix Engine Model
5. Vector Engine Model
6. Memory Model
7. DMA Model
8. Event Manager
9. Execution Trace
10. Correctness Checker

要求：

- C++ 实现核心。
- 确定性执行。
- 支持异步 Command Queue 语义。
- 明确 Memory Ownership。
- 检查非法地址。
- 检查非法 Shape。
- 检查不支持的数据类型。
- 错误必须显式返回。
- 不允许静默跳过指令。
- 不允许用假数据模拟成功。

注意：
V0.1 是 Functional Simulator，不是 Cycle-Accurate Simulator。
不要虚构执行周期和硬件性能。

====================================
Phase 4: First End-to-End Test
====================================

实现完整测试：

HBM Allocation
->
DMA A/B to Local SRAM
->
MATMUL
->
DMA Result to HBM
->
Event Synchronization
->
Result Validation

使用独立 CPU Reference 验证结果。

同时测试：

- 非法地址
- 非法 Shape
- 非法 Dtype
- Buffer 生命周期
- Queue Dependency
- Event Ordering
- DMA 边界条件

====================================
Engineering Requirements
====================================

1. 每次只执行一个 ready task。
2. 每个任务先定义范围、非目标、依赖、验收标准和风险。
3. 架构变化记录 ADR。
4. 代码、测试、文档同步提交。
5. 保留现有代码和无关修改。
6. 不引入未经论证的大型依赖。
7. 不实现没有明确语义的占位功能。
8. 不把性能估算伪装成实测。
9. 保留未来多芯片扩展能力。
10. 按照项目 AGENTS.md 执行。

完成每个任务后：
- 运行相关测试。
- 进行代码 Review。
- 检查内存安全。
- 检查数值语义。
- 检查资源生命周期。
- 更新任务状态。
- 输出具体测试命令和结果。

本轮先完成 Architecture Specification、
ISA Specification 和第一个最小 Functional Simulator
执行闭环。

不要提前开发完整 Compiler、Runtime 或 Inference Scheduler。

开始执行。
```

---

### 六、开发节奏与验收

每完成一个阶段，应以执行报告、架构图和关键代码作为输入，进入下一轮 Review。

**重要的硬件架构语义必须由架构评审明确决定。** 例如 Matrix Engine 的累加行为、DMA 的一致性、异步 Buffer 生命周期、跨芯片内存访问，这些都需要经过明确的架构审查。

---

#### 七、MorphArc 的交付形态

交付形态可以表述为：

最终能够通过配置描述一颗 AI 芯片：

```yaml
chip:
name: MorphArc
architecture_version: "0.1"

compute:
clusters: configurable

matrix_engine:
count: configurable
array_m: configurable
array_n: configurable
precision: [fp16, bf16, fp8, int8]

vector_engine:
count: configurable
reduction: true

memory:
local_sram: configurable
shared_sram: configurable
hbm: configurable

interconnect:
topology: mesh
multi_chip: true

execution:
command_queue: true
asynchronous: true
event_sync: true
```

然后：

1. 编写 MorphArc ISA 程序。
2. 交给 Functional Simulator 执行。
3. 观察每个 Engine 的行为。
4. 检查 Memory 的读写。
5. 检查指令执行结果。
6. 生成完整 Execution Trace。
7. 后续再扩展性能仿真。

这是 MorphArc 的完整形态。

**建议是：先把芯片架构和 ISA 的语义边界设计正确，再开始大规模编码。第一轮重点不是代码量，而是建立一套正确、可验证、可扩展的芯片执行模型。**

## 11 实施路线与工程验收

### 第一阶段：Functional Simulator 最小闭环

按照以下顺序开发：

| 优先级 | 模块 | 交付内容 |
|---|---|---|
| P0 | ISA Core | 指令定义、编码格式、Decoder、Validator |
| P0 | Memory Model | HBM、SRAM、地址空间、读写与生命周期 |
| P0 | DMA Engine | 数据搬运、异步执行 |
| P0 | Matrix Engine | GEMM、Accumulator、数据类型 |
| P0 | Event Manager | Event、Wait、Barrier、Fence |
| P0 | Simulator | 指令调度与执行 |
| P0 | Observability | Trace、统计、错误诊断 |
| P1 | Vector Engine | SIMD、Reduction |
| P1 | Multi-chip Interface | Chip ID、跨芯片地址、通信接口 |

### 第二阶段：第一个端到端测试

实现一个完整的 GEMM 程序：

```text
Allocate HBM
↓
DMA A → SRAM
↓
DMA B → SRAM
↓
Wait DMA Events
↓
MATMUL
↓
Wait Compute Event
↓
DMA C → HBM
↓
Validate against CPU Reference
```

要求每一步都能在 Trace 中观察到。

### 第三阶段：工程验收

每个模块必须满足：

- 有明确的 ISA/硬件语义。
- 有独立单元测试。
- 有错误路径测试。
- 有数值正确性验证。
- 有资源生命周期检查。
- 有可观测性。
- 有设计文档。

### 首轮实施范围

建议第一轮只完成：

1. Repository Audit。
2. Architecture ADR。
3. ISA Core。
4. Memory Model。
5. 一个最小 GEMM 执行闭环。

不要一开始就实现所有指令。

**设计约束：** 终极目标是支持多芯片，因此第一版 Memory Address、Device ID、Command Queue 和 Event 的设计就要考虑 Chip ID，避免未来推倒重来。

## 12 工程现状与代码仓库

代码仓库：[lrypcy/MorphArc](https://github.com/lrypcy/MorphArc)，分支 `main`，
基线 commit [`97402f30`](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)
（*Initialize MorphArc tensor and distributed Llama compiler*）。以下现状均以该 commit 为准。

### 12.1 当前仓库定位

README 将 MorphArc 定义为「面向 Apple Silicon 的实验性 AI 编译器」：把 FP32 矩阵程序编译为
CPU 原生代码、Metal kernel 调用或可移植的寄存器字节码；decoder compiler 把 Llama / Qwen 稠密
checkpoint 转成带张量并行与流水线并行的可执行 rank plan。

这一定位与**芯片架构 + ISA + Functional Simulator** 的目标并不相同：现有仓库是 Compiler/Runtime
方向的工程，而前文描述的是 AI Accelerator 的架构方案与功能级仿真。按第 10 章的方向调整要求，
两者差异需要通过 ADR 正式记录，避免旧版项目规范与新的架构目标冲突。`AGENTS.md` 也明确规定：
源码与文档使用英文、生成产物与本地环境及模型权重不入库、硬件测量与 cost estimates 分开记录、
后端不可用时显式失败而非静默回退、测试证据不得虚报。

### 12.2 目录结构与构建链

| 路径 | 职责 |
| --- | --- |
| `CMakeLists.txt` + `src/` | C++20 静态库 `morph`（kernels、decoder，Apple 平台另有 Metal 实现）；`ctest` 运行 `tests/` 的 unittest discover |
| `morpharc_compiler/` | 类型化 IR、变换、调度与 VM |
| `morpharc_llm/` | decoder 的 rank plan、权重打包与运行时执行 |
| `morpharc_debug/` | 图检查、单步执行与数值对比 |
| `morpharc.py` + `.agents/skills/validate/` | rank-two contiguous FP32 ABI 与校验流程 |
| `examples/`、`tests/` | 示例输入与回归测试 |
| `docs/` + `mkdocs.yml` | MkDocs Material 文档站（10 篇文档），产物在 `build/site` |

构建依赖 Python 3.10+、NumPy、CMake 3.20+、Ninja、Apple Command Line Tools 与匹配的
LLVM 22 工具链（clang、clang++、mlir-opt、mlir-translate）；MLX 仅 Metal / Ring 路径可选。

```bash
export PATH="$(brew --prefix llvm@22)/bin:$PATH"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
-DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DCMAKE_OBJCXX_COMPILER=/usr/bin/clang++
cmake --build build
ctest --test-dir build --output-on-failure
```

### 12.3 已验证的范围与边界

`docs/status.md` 给出的基线环境是 Apple M1 Pro、LLVM 22.1、Apple Clang 17、Python 3.14.3、
NumPy 2.5.2 与 Release build。矩阵图基线上，CPU tile 256 的中位耗时 178.917 µs
（同轮 NumPy 89.292 µs，最大绝对误差 5.59e-9），Metal 为 2149.833 µs
（同轮 NumPy 88.417 µs，最大绝对误差 7.45e-9）；`TEST_METAL=1` 下 26 个测试通过，
七例 decoder suite 之后另有六 rank 混合 replay 复现了全部 8 个期望 token ID。

这些是**现有编译器工程在 Apple Silicon 上的实测**，不是芯片架构方案的实测性能，两者不可混用。
文档同时明确了边界：观测不构成相对其他编译器的吞吐优势；分布式测试是单物理芯片上的多进程；
general model import、任意 rank 张量、CUDA/NPU 目标与 production serving 不在当前 release 范围。
cost model 使用的是 100 GFLOP/s、50 GB/s、2 µs 的假设 profile，按 `AGENTS.md` 的约定与硬件测量分开记录。

### 12.4 对架构方案的影响

`AGENTS.md` 的「文档先行 → 最小可复现失败用例 → 最小端到端改动 → 与参考实现比对 →
更新文档与测试」流程，可直接作为第 10、11 章工程规范的起点；方向差异走 ADR，
第一版 Memory Address、Device ID、Command Queue 与 Event 仍需预留 Chip ID。

---

## 结语

MorphArc 的起点不是指令集，也不是计算单元，而是目标工作负载的计算强度、数据复用与带宽平衡：
从 Prefill/Decode 的差异推出存储层次与数据流，从阵列规模推出 Compute Cluster，
再映射到 Transformer 推理、Attention 与 KV Cache，最后才收敛到 ISA 与功能仿真器。
把这些约束写进架构规范，让 ISA 语义、Memory Model 与 Execution Trace 可验证，
比先堆代码更接近一个可信的芯片架构工程。

---

**上一篇**：[芯片课 10：协同设计与性能建模](/2026/08/23/chip-for-ai-compiler-10-codesign-perf-modeling/)
**下一篇**：MorphArc ISA Core 与 Functional Simulator 最小闭环

## 参考

- [MorphArc 工程仓库](https://github.com/lrypcy/MorphArc)（[`97402f30`](https://github.com/lrypcy/MorphArc/commit/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)：README、`AGENTS.md`、`docs/status.md`）
- Samuel Williams et al., *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, [CACM 2009](https://dl.acm.org/doi/10.1145/1498765.1498785)
- Norman P. Jouppi et al., *In-Datacenter Performance Analysis of a Tensor Processing Unit*, [ISCA 2017](https://dl.acm.org/doi/10.1145/3079856.3080246)
