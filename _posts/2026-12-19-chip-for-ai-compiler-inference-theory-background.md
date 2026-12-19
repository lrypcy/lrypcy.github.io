---
title: "推理芯片设计（00）：理论背景——从算术强度到软硬协同"
date: 2026-12-19 20:00:00 +0800
categories:
  - 芯片架构
tags: [inference-chip, roofline, arithmetic-intensity, memory-hierarchy, systolic-array, codesign, morpharc]
layout: post
mathjax: true
---

> **系列导航**
>
> 芯片架构主线 · 推理芯片设计支线第 00 篇
>
> 承接「给 AI 编译器工程师的芯片课」十讲建立的物理底座，把视角从「芯片长什么样」换成「推理负载要求芯片长什么样」。

> **TL;DR**
>
> * **核心问题与结论**：推理芯片的设计变量由负载的两阶段性质决定——prefill 是算力受限、decode 是带宽受限；一阶判据是 Roofline 的 $P_{\mathrm{attain}}=\min(P_{\mathrm{peak}},\,\beta I)$ 与拐点 $I^*=P_{\mathrm{peak}}/\beta$，而 decode 的算术强度上界约为 $16B/b_W$，只由批大小和权重位宽决定。
> * **关键证据**：[MorphArc 的 cost model](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/status.md) 给出 100 GFLOP/s、50 GB/s 的假设 profile（拐点 2 FLOP/Byte），并明确排除缓存行为、并行执行与传输放大；其公开的短测里，六 rank 混合并行比单 rank 慢，说明通信与同步能盖过一阶算力账。
> * **适用边界与代价**：这些是上界与量级模型，不是性能预测；片上容量、KV 状态、启动开销、集合通信与数值精度都要另立账本。专用数据流换来复用，代价是可编程性与形状静态化。
> * **系列定位**：本篇只推导约束与判据，不重复芯片课十讲的电路级细节；后续篇目再落到具体架构与编译映射。

---

## 1. 问题设定：推理负载与训练负载不是同一个问题

芯片设计的起点不是晶体管，而是负载。对 decoder-only Transformer，一次请求被切成两个性质完全不同的阶段：prefill 把长度为 $n$ 的提示一次性算完，decode 每步只生成一个 token，却要重复访问同一批权重。设单个计算单元上常驻的权重参数量为 $N_w$，权重位宽为 $b_W$（bit），批大小为 $B$，峰值算力为 $P_{\mathrm{peak}}$（FLOP/s），带宽为 $\beta$（Byte/s）。

一次矩阵乘的计算量按 $2mnk$ 计，即每个权重参数每遇到一个输入 token 贡献 2 FLOP。于是两个阶段每步的计算量与最少读字节数可以写成：

$$
\begin{aligned}
\text{prefill:}\quad & W_{\mathrm{pre}} \approx 2 N_w n, & Q_{\mathrm{pre}} \geq N_w b_W/8 \\
\text{decode:}\quad & W_{\mathrm{dec}} \approx 2 N_w B, & Q_{\mathrm{dec}} \geq N_w b_W/8
\end{aligned}
$$

差别在于**权重被复用了多少次**：prefill 里一份权重服务 $n$ 个 token，decode 里一份权重只服务 $B$ 个并发序列。$n$ 通常是几百到几千，$B$ 受延迟目标与片上容量限制，往往只有个位到几十。这就是「同一颗芯片上跑同一个模型，两个阶段却落在两种瓶颈」的全部原因。

decode 还多出一个训练里没有的东西：**KV cache 是随序列增长的状态**，不是权重。按 [MorphArc 的 decoder 文档](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/llm.md)，每个 rank 的 KV 字节数写成「2 × 本地层数 × capacity × 本地 KV 头数 × 头维度 × 每元素字节」，其中开头的 2 是 K 与 V 两份。写成符号：

$$
Q_{\mathrm{KV}} = 2\,L_{\mathrm{local}}\,C\,H_{\mathrm{kv,local}}\,d_h\,b_{\mathrm{kv}}
$$

$Q_{\mathrm{KV}}$ 随上下文长度 $C$ 线性增长，且每个 decode 步都要重新读一遍。它既是带宽账的一项，也是片上容量预算的一项；[llm.md](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/llm.md) 里的 `--budget-mib` 正是把「权重 + 完整 KV」一起约束，并明确 workspace、分配器保留、编译峰值、系统与通信内存是额外的。GQA / MQA 把 KV 头数压下来（[arXiv:2305.13245](https://arxiv.org/abs/2305.13245)、[arXiv:1911.02150](https://arxiv.org/abs/1911.02150)），本质上是在改这一项，而不是在改算术量。

![推理芯片设计的三层约束：负载层、物理层、结构与编译层](/assets/img/inference-chip/fig1-three-layers.svg)

*图：自绘。结构对照 [MorphArc compiler guide](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/init.md) 的 IR / pass / target 分层（未搬用原图）。*

图中三层是贯穿全篇的主线：**负载层**给出必须搬运的字节与必须完成的算术；**物理层**给出算力、带宽、容量与能量的上界；**结构与编译层**决定把哪部分复用固化进硅、把哪部分留给软件调度。三者不是并列的可选项，而是逐层收紧的约束。下面从最硬的一层开始。

---

## 2. 第一约束：Roofline、算术强度与两个阶段落点

Roofline 模型（Williams, Waterman, Patterson, [CACM 2009](https://doi.org/10.1145/1498765.1498785)）把可达算力写成算力上界与带宽上界的较小值。令算术强度 $I=W/Q$（FLOP/Byte），则

$$
P_{\mathrm{attain}} = \min\left(P_{\mathrm{peak}},\,\beta I\right),
\qquad
I^* = \frac{P_{\mathrm{peak}}}{\beta}
$$

$I^*$ 称为拐点：$I<I^*$ 时无论堆多少算力单元都没用，性能由 $\beta I$ 决定；$I>I^*$ 时才轮到计算阵列说话。对应地，一个算子的时间下界是

$$
t \geq \max\left(\frac{W}{P_{\mathrm{peak}}},\,\frac{Q}{\beta}\right)
$$

这个式子的价值不在于精确，而在于**把设计问题变成一道比较题**：要提速，先判断自己在 $\min$ 的哪一侧。

把第 1 节的量代进去。忽略 KV 项时，两阶段的算术强度上界分别是

$$
I_{\mathrm{pre}} \approx \frac{2N_w n}{N_w b_W/8} = \frac{16n}{b_W},
\qquad
I_{\mathrm{dec}} \approx \frac{2N_w B}{N_w b_W/8} = \frac{16B}{b_W}
$$

两个式子都**不含 $N_w$**：模型变大，计算量和要读的权重字节同比例变大，算术强度不变。这正是低比特权重在 decode 阶段值钱的原因——$b_W$ 从 16 降到 4，$I_{\mathrm{dec}}$ 的上界提高 4 倍，收益来自带宽而不是算术单元（本站量化系列把这笔账记在 W4A16 的「4× 来自带宽不在算力」）。KV 项一旦不可忽略，$I_{\mathrm{dec}}$ 会被进一步拉低，长上下文因此更容易掉回带宽受限区。

![Roofline 上 prefill 与 decode 的落点，以及批大小如何把 decode 向右推](/assets/img/inference-chip/fig2-roofline.svg)

*图：自绘。结构对照 [Roofline 原始模型](https://doi.org/10.1145/1498765.1498785)（未搬用原图）；坐标取 [MorphArc cost model](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/status.md) 的假设 profile 100 GFLOP/s 与 50 GB/s，非实测。*

图上标出的拐点是 $I^*=100/50=2$ FLOP/Byte。以 FP16 权重（$b_W=16$）为例，$I_{\mathrm{dec}}\approx B$，因此 $B\geq 2$ 才能越过拐点；换成 4 bit 权重时 $I_{\mathrm{dec}}\approx 4B$，$B=1$ 就已越过。prefill 的 $I_{\mathrm{pre}}\approx n$ 通常远在右侧。**这里的所有数字都来自上面两个式子与那个假设 profile，不是某个硬件的实测**，只用来说明「推 batch、压位宽、把中间结果留在片上」三件事各自把落点往哪边挪。

一个容易被忽略的推论：既然 $I_{\mathrm{dec}}$ 与模型规模无关，**堆算力对单序列 decode 没有一阶收益**。要越过拐点只能增加 $B$（或降低 $b_W$），而 $B$ 又受延迟目标和 KV 容量约束——于是带宽、片上容量、调度策略三者被绑成一个设计问题，而不只是买更快的显存。

---

## 3. 第二约束：存储层次与「距离」的成本

Roofline 只给了一个带宽数字，没有解释为什么带宽这么贵、片上容量这么小。答案在存储层次里：越靠近算术单元，每字节越贵、越快、越省能量。Horowitz 在 [ISSCC 2014](https://doi.org/10.1109/ISSCC.2014.6757323) 给出的 45 nm 量级是：一次 32 位整数加法约 0.1 pJ、一次 32 位 SRAM 读取约 5 pJ、一次 32 位 DRAM 读取约 640 pJ。这些是数量级示意，工艺、位宽与 bank 结构不同不能直接套用，但**算术与搬运之间差三到四个数量级**这个结论是稳定的。

![存储层次金字塔、每级容量与相对搬运能量的量级关系](/assets/img/inference-chip/fig3-memory-hierarchy.svg)

*图：自绘。量级对照 [Horowitz, Computing's Energy Problem](https://doi.org/10.1109/ISSCC.2014.6757323) 的 45 nm 数据（未搬用原图）；金字塔为结构示意，非某款芯片的实测配置。*

这解释了编译器优化的物理含义。融合（fusion）不是「少几条指令」，而是把中间张量从 DRAM 往返改成寄存器 / SRAM 内传递；分块（tiling）不是「循环好看」，而是让工作集恰好落进容量有限的那一层；在线 softmax 一类 IO-aware 算法（[arXiv:2205.14135](https://arxiv.org/abs/2205.14135)）干脆让 $N\times N$ 的中间矩阵从不住进显存。换句话说，**编译器几乎不改变计算量，它改变的是数据移动的距离与等待的时间**——这也是芯片课第一讲的核心观点在推理负载上的具体化。

复用有三种，各自对应不同的结构选择：

| 复用对象 | 谁在复用 | 结构 / 编译手段 | 主要约束 |
|:---|:---|:---|:---|
| 权重 | 批内多个序列、同一序列多个 token | weight-stationary 数据流、权重常驻片上 | 片上容量、$b_W$ |
| 激活 / 中间结果 | 相邻算子 | 算子融合、分块、arena 复用 | SRAM 容量与端口数 |
| KV 状态 | 每个 decode 步的历史 | GQA / MQA、KV 布局与分块 | 上下文长度、容量预算 |

第三列里的「arena 复用」在 [MorphArc 的验证报告](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/status.md) 里有一个可核验的数字：某个残差 MLP 图上，arena 复用把分配量从 590848 字节降到 361472 字节。这是**编译期内存规划**的结果——[compiler guide](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/init.md) 说明 planner 在释放操作数之前先为结果分配空间、并从空闲区间里挑最小可容纳的一块，每次 native 调用的 arena 上限为 1 GiB。这类优化不改变 $W$，只压 $Q$ 中的冗余项，因此只在带宽受限侧有收益。

容量、带宽、能量三者不能同时最优：SRAM 每比特约需 6 个晶体管，面积预算固定时容量与算术单元争同一块硅。于是「把多少面积给片上存储、多少给 MAC 阵列」成为芯片设计中最直接的一个取舍，而它的判据仍然是第 2 节的拐点——如果负载长期落在 $\beta I$ 一侧，多给存储比多给算力有用。

---

## 4. 第三约束：把复用固化进硅——计算阵列与数据流

一旦确定了要让哪种数据复用，下一步是选择执行结构。SIMT 用大量线程和寄存器堆隐藏延迟，代价是每条指令都要取指、译码、调度；脉动阵列反过来让**数据在阵列里流动、指令保持不动**，每个 PE 只做乘加并把部分和传给邻居。TPU v1 的 $256\times256$ MXU 是这条路线的代表（[ISCA 2017](https://doi.org/10.1145/3079856.3080246)），其收益来自「一次读取、多次复用」而非单条 MAC 更快。

![脉动阵列与三类 stationary 数据流：谁驻留、谁流动](/assets/img/inference-chip/fig4-systolic-dataflow.svg)

*图：自绘。结构对照 [Sze et al., Efficient Processing of Deep Neural Networks](https://arxiv.org/abs/1703.09039) 的数据流分类与 [TPU v1](https://doi.org/10.1145/3079856.3080246) 的 MXU（未搬用原图）；阵列规模为示意，非实测配置。*

按 Sze 等人的综述（[arXiv:1703.09039](https://arxiv.org/abs/1703.09039)），数据流通常按「谁驻留在 PE 里」分类：weight stationary 把权重钉住、让激活与部分和流动；output stationary 把累加器钉住；input stationary 让输入驻留；row stationary 则在行粒度上同时复用多类数据。分类的价值在于它把面积与带宽账具体化：驻留的对象不需要反复搬运，但要在每个 PE 里配寄存器，并且需要阵列形状与算子形状匹配。

低精度 MAC 是同一笔账的另一半。$b_W$ 降低同时压低了 $Q$ 与每字节能量，MAC 单元在同等面积与功耗下也能堆更多；代价是数值精度需要单独验证。[MorphArc 的 decoder 测量](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/llm.md) 给出一个具体边界：FP16 全模型的最大相对 L2 为 0.0159513、top-1 全部 11/11 命中；仅把第 20–24 层换成 INT4（64 一组、FP16 scale 与 bias）后相对 L2 升到 0.180226、命中降到 8/11；全层 INT4 的早期试验相对 L2 达 2.187、只有 7/11。这些是**仓库公开的测量值，条件固定为 SmolLM2-135M、4 token 提示、8 个贪心 token**，且文档明确说明层的选择是在同一小样本上做的，其他提示上的精度未知。它们说明低比特的带宽收益不能与正确性账分开记。

专用化与可编程性的张力在这里达到顶点：把数据流、tile 大小、累加精度固化进硬件，复用效率最高；但模型结构一变，固化部分就变成约束。[MorphArc 的 target 表](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/init.md) 给出了一个有趣的中间形态：`loops` 走 MLIR 的 scf / arith / math / memref 再降 LLVM IR，`cpu` 走 dispatch 调用与 ARM NEON，`metal` 用同一套 dispatch ABI 加 Metal compute pipeline，`vm` 则降成 MARC v1 寄存器字节码、由 VM 用 NumPy kernel 与有界线程池调度。其中 VM 把「执行计划」与「具体硬件」解耦：程序里是九字节指令（一个 opcode 加两个 uint32 操作数），加载器校验尺寸、寄存器支配关系、形状与可达性。这类设计让同一份编译结果能在不同后端上验证，代价是每节点一次的启动与同步开销——[status.md](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/status.md) 明确写道小图上每个同步都要付费。

---

## 5. 第四约束：延迟、吞吐与互连把单机结论改写成系统结论

单芯片的 Roofline 只回答「一个算子最快多久」。服务一个请求还要满足延迟与吞吐目标，两者通过 Little's law（并发数 = 吞吐 × 延迟）耦合；推理场景常用 TTFT 与 TPOT 分别约束首 token 与后续 token（口径沿用本站性能分析系列），goodput 则把满足 SLO 的那部分吞吐单独记出来。于是「提高 $B$ 越过拐点」不是免费的：$B$ 增大提高单卡利用率，也把并发请求的延迟与 KV 容量一起推高。

模型放不进一颗芯片时，还得把权重与计算切开。[MorphArc 的 placement 说明](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/llm.md) 把 rank 写成 $\text{stage}\times\mathrm{TP}+\text{lane}$：TP 沿输出行切 Q/K/V/gate/up、沿输入列切 output/down，两次归约都在残差之前；PP 在相邻 stage 间传 hidden state；rank 只保存自己的头与层。KV 字节的公式因此按本地层数与本地 KV 头数计算（第 1 节）。placement 用动态规划在连续切分上最小化「常驻字节 / 带宽」比值的最大者，并且文档明确该估计**排除了计算、网络与缓存**。

![张量并行与流水并行的 rank plan、切分维度与通信点](/assets/img/inference-chip/fig5-rank-plan.svg)

*图：自绘。结构对照 [MorphArc decoder deployment](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/llm.md) 的 rank 与通信契约（未搬用原图）；rank 数为示意。*

通信量能被压到多小，决定了并行是否划算。同一个文档给出一个干净的对照：纯 TP 的贪心生成里，每个 rank 只需 gather 一个八字节对（float 分数 + 本地整数下标），所有 lane 各自重建全局 winner；而 TP3 若走完整 logits，每 rank 每步要传 32768 字节。文档同时注明这个比较**未计入协议开销**——这句话正是理论账与现实账的分界线。

现实的那一侧可以用同一份公开测量看到（[llm.md](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/llm.md)，Apple M1 Pro、MLX 0.31.0、每配置一次 warmup 三次计时）：

| 配置 | 首 token (ms) | decode (token/s) |
|:---|---:|---:|
| Metal FP16 | 10.80 | 171.19 |
| FP16 TP3 | 95.93 | 13.20 |
| FP16 PP2 不均衡 | 12.82 | 132.53 |
| FP16 TP3 × PP2 | 996.48 | 1.06 |

在「一台物理芯片上多进程、4 token 提示、8 个贪心 token、排除加载与编译」这一固定条件下，把 rank 数增加到六反而让每 token 时间上升两个数量级。文档自己把这些短测定位为**单芯片上的回归检测**，并注明多机执行未验证、microbatch 重叠未实现、归约与 token 同步走 CPU 通信流。所以这张表不能读成「TP/PP 无用」，只能读成：**在小程序、短序列、同步开销主导的设定下，通信与同步项支配时间下界**，一阶 Roofline 里那两项已经不是主要矛盾。

对应的理论修正是把每个算子的时间下界从单机形式扩成排队与通信形式：

$$
t_{\mathrm{step}} \geq \max\left(\frac{W_{\mathrm{local}}}{P_{\mathrm{peak}}},\,\frac{Q_{\mathrm{local}}}{\beta}\right) + t_{\mathrm{launch}} + t_{\mathrm{collective}}
$$

$t_{\mathrm{collective}}$ 里的每一项（归约、logits gather、token 同步、stage 间 hidden state）都与 $I$ 无关，因此**提高算术强度对它们无效**。这也是为什么第 2 节的结论必须带条件：它描述的是单计算单元上的上界，不是分布式系统的性能预测。

---

## 6. 编译器：把负载的约束翻译成硅能执行的计划

前五层约束都是「什么做不到」，编译器负责回答「那就怎么排」。它的输入是计算图与形状，输出是数据布局、循环顺序、内存规划、目标代码与（分布式时）rank 计划。以 [MorphArc 的 compiler guide](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/init.md) 为可核验的实例，这条链路有四个明确的接口：

1. **图与 IR**：矩阵图声明有序输入、拓扑有序的 SSA 定义和一个输出，每个定义形如 `[result, opcode, operand, ...]`；`Module` 提供带类型的值、使用计数与带版本的 JSON。dead instruction 在构图阶段被剪掉。
2. **Pass**：`Pipeline.run` 做公共子表达式消除、单使用者的 producer 融合、相邻空闲 arena 区间的合并，**每一阶段后都做校验**，并保持输入顺序、输出名与形状不变。文档特别说明「仅靠签名检查无法建立数值等价」——正确性由 CLI 把最终输出与原始展开图对照来保证。
3. **内存规划与调度**：planner 先给结果分配、再释放操作数，每次 native 调用独占 arena；VM 的调度器在最后一个消费者提交后丢弃引用，并发分支用独立数组。
4. **目标与 rank 计划**：`loops` / `cpu` / `metal` / `vm` 四个 target 各有 lowering 与执行方式；decoder 前端则为每个 rank 产出独立 Program 与共享 manifest（[llm.md](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/llm.md)）。

![从形状专门化到目标代码与 rank 计划的编译链路](/assets/img/inference-chip/fig6-compile-stack.svg)

*图：自绘。结构对照 [MorphArc compiler guide](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/init.md) 与 [decoder deployment](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/llm.md)（未搬用原图）。*

这里最关键的一条是**形状专门化**：guide 明写「每个专门化都是静态的，编译后的循环里没有运行时形状算术」。形状在编译期绑定（CLI 的 `--bind`），tile 大小、寄存器 / arena 偏移、指令数全部固化。这正是把第 3 节的容量约束与第 4 节的数据流约束变成可执行代码的方式：既然片上容量与 tile 必须在运行前决定，就不可能同时保留完全动态的形状。代价是遇到新形状要重新编译并有缓存策略——guide 里 engine 串行化 cache miss、保留最近使用的可执行文件，淘汰时把编译产物留在磁盘上。

对应的成本模型也给得很直白（[status.md](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/status.md)）：每个节点取「工作量 / 峰值算力」与「最少字节 / 带宽」的较大者，逐元素与超越函数用固定权重近似，再加每个节点的启动开销，沿一个串行时钟推进。写成式子即

$$
t_{\mathrm{model}} = \sum_{i}\left[\max\left(\frac{W_i}{P_{\mathrm{peak}}},\,\frac{Q_i}{\beta}\right) + t_{\mathrm{launch},i}\right]
$$

在 100 GFLOP/s、50 GB/s、2 µs 的假设 profile 下，残差 MLP 得到 104.42624 µs。文档同时列出这个模型的排除项：**缓存行为、并行执行与传输放大**，并说明该 trace 累加的是实测调用时长、忽略调用之间的空隙。把这些排除项与第 5 节的六 rank 数据放在一起看，恰好构成一张完整的地图：式子里的 $W_i/Q_i$ 是理论上界，$t_{\mathrm{launch},i}$ 是第一层现实税，$t_{\mathrm{collective}}$ 与缓存 / 并行效应是第二层。

调优闭环也落在同一层。`--tune` 对三个 schedule 各做一次 warmup 后计时取中位数，把获胜者写进 SQLite；key 里有有序图、平台、可用 CPU 标识、工具版本与 schedule 格式版本；命中时只重编译并校验获胜者。[status.md](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/status.md) 记录 `examples/dynamic.json` 在 $B=7$ 时选出 32 列、ikj 顺序，五次测量的中位数为 44.833 µs，复用 SQLite schedule 后为 44.333 µs。这里的数字是**同一仓库的公开测量**，且文档明确说这些观察不能证明相对其他编译器有吞吐优势——把「测量」与「上界」分开记，是成本模型能长期可信的前提。

---

## 7. 正确性、口径与理论模型的边界

性能上界之外还有一条不可让渡的约束：结果必须是对的。低精度 MAC、融合、在线递推、跨 rank 归约都会引入数值差异，专用硬件又常常缺少通用调试手段，因此验证路径必须与编译路径独立。[MorphArc 的 decoder 契约](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/llm.md) 给出一种标准做法：`reference.py` 用稠密 NumPy 从源权重重算每个完整前缀，与编译器共享配置解析与 checkpoint 读取；验证同时检查分块 prefill 与带缓存的 decode，误差口径是「最大相对 L2 = 被检查位置上误差范数除以 $\max(\text{参考范数},\,10^{-9})$ 的最大值」。编译侧则由 manifest 摘要与逐 rank 的本地摘要检测损坏，离线测试合成两种混合 dtype 的源分片。

由此可以把本文所有的量分成三层，混用就会得出错误结论：

| 层 | 例子 | 能回答什么 | 不能回答什么 |
|:---|:---|:---|:---|
| 理论上界 | $P_{\mathrm{attain}}$、$I^*$、$16B/b_W$ | 瓶颈在哪一侧、优化有没有一阶收益 | 实际耗时、精度 |
| 仿真 / 成本模型 | $t_{\mathrm{model}}$、placement DP | 调度与切分的相对排序 | 缓存、并行、协议开销 |
| 硬件实测 | TTFT、TPOT、相对 L2 | 特定设定下的真实行为 | 跨设定外推 |

第三层还有口径问题：TTFT 取中位数、decode 吞吐用后续 token 数除以后续总时间、排除加载与分词、编译与 tracing（[llm.md](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/llm.md)）；不同 rank 的单调时间戳来自不同机器时不能直接对齐，Metal tracing 会在每条指令后强制求值并包含同步。文档也把未测项单列：长上下文质量、连续批处理、跨主机恢复、CUDA / NPU 执行。**没有测的部分不写进结论**，这是理论背景能保持可证伪的唯一办法。

---

## 8. 把约束收敛成设计判据

到此可以把前七节压成一张可执行的判断表。拿到一个推理负载与一颗目标芯片，按顺序问五个问题：

| 判据 | 计算方式 | 落在左侧时该改什么 | 常见误判 |
|:---|:---|:---|:---|
| 阶段瓶颈 | 比较 $I_{\mathrm{pre}}$、$I_{\mathrm{dec}}$ 与 $I^*$ | 压 $b_W$、提 $B$、减少 KV 读写 | 给 decode 堆算力单元 |
| 容量 | $Q_{\mathrm{KV}}$ 加权重与 workspace 是否进预算 | GQA / MQA、分块、placement 切分 | 只看权重大小忽略 KV 状态 |
| 复用 | 权重 / 激活 / KV 哪一项在反复搬 | 数据流选择、融合、arena 规划 | 把融合当成省算术 |
| 并行 | $t_{\mathrm{collective}}$ 相对算子时间的占比 | 减 rank、压通信量、避免同步流 | 用单卡 Roofline 预测多 rank |
| 正确性 | 相对 L2 与 top-1 命中对照 oracle | 回退位宽、缩小低比特层范围 | 把带宽收益当成免费 |

五个判据的共同点是**都能在写 RTL 或写 kernel 之前算出来**，且都给出「什么时候不成立」。例如 $16B/b_W$ 假设 KV 项可忽略，长上下文下就不成立；$I^*$ 假设带宽与算力可以独立叠加，落在实际存储层次上就有缓存与端口的影响；$t_{\mathrm{model}}$ 假设串行时钟，遇到异步流与重叠执行就不成立。理论背景的作用不是给出精确答案，而是把「该测什么」缩小到一个有限集合。

---

## 9. 与既有系列的边界

芯片架构主线已有「给 AI 编译器工程师的芯片课」十讲，从流片、存储层次、ISA 与流水线、GPU 执行引擎、脉动阵列、互连与 Chiplet，一路讲到协同设计与性能建模。本篇不重复那些电路级与指令级细节，只补一条**自上而下**的推理负载约束链：负载 → 算术强度 → 存储与能量 → 数据流 → 系统并行 → 编译映射。两者互为反向：十讲从硅往上解释编译器为什么这么做，本篇从负载往下解释硅为什么得这么设计。

其他边界同样明确：量化算法的选择与校准细节归量化系列（本文只用 $b_W$ 与已发布的 W4A16 结论）；TTFT / TPOT / goodput 的定义归性能分析系列；引擎调度、KV 缓存组织与前缀复用归推理服务系列；注意力分块的等价性推导归 FlashAttention 系列。本文只在这些已有结论之间补上「芯片设计为什么必须听它们」的那层推导。

[MorphArc](https://github.com/lrypcy/MorphArc) 在本文中不是被评测的对象，而是**每一层约束都能落到一个公开可核验接口上的实例**：它的 IR 与 pass、四类 target、MARC 字节码、rank 计划、placement 动态规划、cost model 与验证 oracle，恰好把第 1 到第 7 节的抽象名词一一对应到具体契约。仓库自述是「面向 Apple Silicon 的实验性 AI 编译器」，[status.md](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/status.md) 也把通用模型导入、任意秩张量、CUDA / NPU target 与生产级服务列在当前版本范围之外——读它应当读契约与边界，而不是把它当成通用推理芯片的结论。

---

## 10. 小结

三句话收束全篇：

1. **推理芯片设计的第一性问题是数据移动**：$P_{\mathrm{attain}}=\min(P_{\mathrm{peak}},\beta I)$ 把算力与带宽压成一道比较题，而 $I_{\mathrm{dec}}\approx 16B/b_W$ 说明单序列 decode 的算术强度与模型规模无关，只受批大小与权重位宽支配。
2. **结构选择是复用选择的固化**：脉动阵列与 stationary 数据流把权重 / 部分和复用写进硅，融合与分块把中间结果的搬运距离压进存储层次，形状专门化则把这些决定提前到编译期；代价是可编程性、形状动态性与数值精度。
3. **系统与正确性各有一票否决权**：$t_{\mathrm{launch}}$、$t_{\mathrm{collective}}$、KV 容量与相对 L2 都不进一阶 Roofline，却能在短序列多 rank 的设定下支配结果。理论上界、仿真预测与硬件实测必须分开记账。

下一步是把这条约束链落到具体架构决策上：给定一组 SLO 与容量预算，$b_W$、$B$、tile、数据流与 rank 数之间的联合取舍如何求解。

---

**上一篇**：[给 AI 编译器工程师的芯片课（十）：协同设计与性能建模](/2026/08/23/chip-for-ai-compiler-10-codesign-perf-modeling/)
**下一篇**：推理芯片设计（01）：给定 SLO 与容量预算的联合取舍

## 参考

- Samuel Williams, Andrew Waterman, David Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, [CACM 2009](https://doi.org/10.1145/1498765.1498785)
- Mark Horowitz, *Computing's Energy Problem (and what we can do about it)*, [ISSCC 2014](https://doi.org/10.1109/ISSCC.2014.6757323)
- Vivienne Sze, Yu-Hsin Chen, Tien-Ju Yang, Joel Emer, *Efficient Processing of Deep Neural Networks: A Tutorial and Survey*, [arXiv:1703.09039](https://arxiv.org/abs/1703.09039)
- Norman Jouppi et al., *In-Datacenter Performance Analysis of a Tensor Processing Unit*, [ISCA 2017](https://doi.org/10.1145/3079856.3080246)
- Tri Dao et al., *FlashAttention*, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)；Joshua Ainslie et al., *GQA*, [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)；Noam Shazeer, *MQA*, [arXiv:1911.02150](https://arxiv.org/abs/1911.02150)
- [MorphArc](https://github.com/lrypcy/MorphArc) @ [`97402f30`](https://github.com/lrypcy/MorphArc/tree/97402f30e0fa4c4ec966a60c2ac55cf90cd05431)：[compiler guide](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/init.md)、[decoder deployment](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/llm.md)、[validation and performance](https://github.com/lrypcy/MorphArc/blob/97402f30e0fa4c4ec966a60c2ac55cf90cd05431/docs/status.md)
- 本文六张自绘 SVG 的生成脚本与结构对照：[`ipynbs/experiments/inference-chip/architecture`](https://github.com/lrypcy/ipynbs/blob/723e8f1/experiments/inference-chip/architecture/README.md)（ipynbs @ [`723e8f1`](https://github.com/lrypcy/ipynbs/tree/723e8f1)）
