---
title: "FlashAttention（01）：IO-aware 的注意力——分块、在线 Softmax 与三代演进"
date: 2026-12-10 10:00:00 +0800
categories:
  - 算子开发
tags: [attention, flashattention, online-softmax, io-aware, tiling]
layout: post
mathjax: true
---

> **系列导航**
>
> FlashAttention 系列 · 第 01 篇
>
> 承接算子开发系列的「融合 + 在线算法」这条线，把注意力从显存受限变成算力受限的那一套机制拆开。

> **TL;DR**
>
> * **核心问题与结论**：标准注意力把 $N\times N$ 的分数矩阵 $S$ 与概率矩阵 $P$ 反复写回 HBM，瓶颈是访存不是算术。FlashAttention 在不改变数学结果的前提下，用分块让 $S$、$P$ 从不住进显存。
> * **关键证据**：配套实验在 $N=8192$、$d=128$、FP16 下核出 $S$ 单矩阵 134217728 字节（128 MB），而 $64\times64$ 的片上片段仅 8 KB；33 条断言确认在线递推与物化 softmax 逐元素一致。
> * **适用边界与代价**：省的是 HBM 往返，不是 $O(N^2)$ 的计算复杂度；反向用重计算换显存，多花一遍 $QK^{\mathsf T}$ 但不再物化 $P$。收益依赖 SRAM 容量与块大小的匹配。
> * **系列定位**：本篇讲「为什么这样算等价、瓶颈在哪里」；下一篇接 FA2/FA3 的并行与异步细节。

---

## 1. 问题设定：注意力到底慢在哪

设输入 $Q,K,V\in\mathbb{R}^{N\times d}$，$N$ 是序列长度、$d$ 是头维度。标准缩放点积注意力写成

$$
O=\operatorname{softmax}\!\left(\frac{QK^{\mathsf T}}{\sqrt d}\right)V
$$

把它拆成三步，第一步就是图中这张 $n\times d_k$ 乘 $d_k\times n$ 的矩阵乘，产出 $n\times n$ 的分数矩阵。

![Query 与 Key 相乘得到注意力分数矩阵](https://images.openai.com/static-rsc-4/a1wfYWYmOsq2OsPqtWWsk4uwAEf8OdmL4fcOKgZQh0zJxAlI8-GmLhWyjByYAHGqE_MYDgo6QsnasR14eIQlpqVHmvic2dbuDHfRFGnPr48E7Ma1YSwXaEkI6zjEtsvUUuYwS2uJpLZAN6YCy6_oKwrdfqg5Q6FQP75OaNV-Y9M5mEz3-PO8azAKcXAQep3P?purpose=fullsize)

*图源：ChatGPT 对话[分享页](https://chatgpt.com/share/6b197e9d-ae00-83e8-8123-a28e6eab0bd7)中的生成配图 Figure 1，许可：对话生成内容（OpenAI 服务条款），未改动。*

标准实现里 $S$ 与 $P$ 都要落到 HBM：Step 1 写 $S$，Step 2 读 $S$ 写 $P$，Step 3 读 $P$。在 $N=8192$、$d=128$、FP16 的设定下，$S$ 与 $P$ 各占 128 MB，两者加起来就是几百 MB 的显存往返——而这一层真正要算的乘法次数并没有因为读写而变多。

这就是 FlashAttention 的出发点：**瓶颈不是 FLOPs，是 $S$ 和 $P$ 的写回与读回。** 论文把这一点称为 IO-aware（访存感知）：把数据在不同层级显存之间的搬运当成一等公民来优化，而不只看算术复杂度。

需要先把三个量分清，后面递推里会反复出现：

| 量 | 含义 | shape（单行） | 是否落 HBM |
| --- | --- | --- | --- |
| $S=QK^{\mathsf T}/\sqrt d$ | 注意力分数 | $[N,N]$ | 标准实现落；FA 不落 |
| $P=\operatorname{softmax}(S)$ | 归一化概率 | $[N,N]$ | 标准实现落；FA 不落 |
| $O=PV$ | 输出 | $[N,d]$ | 两种实现都落 |

配套实验 F 组把这三笔字节账固定了下来：$S$ 一个矩阵 134217728 字节、单个 $64\times64$ 片段 8192 字节、$64\times128$ 的输出片段 16384 字节。下文凡涉及显存数，都指这组设定。

## 2. 核心手段：分块让中间矩阵从不物化

FlashAttention 的第一个动作是把 $Q$ 切成 query block、把 $K,V$ 切成 key-value block：

$$
Q_i\in\mathbb{R}^{B_r\times d},\qquad K_j,V_j\in\mathbb{R}^{B_c\times d}
$$

每次只计算一个片段

$$
S_{ij}=\frac{Q_iK_j^{\mathsf T}}{\sqrt d}\in\mathbb{R}^{B_r\times B_c}
$$

而不是一次性生成完整的 $[N,N]$。在 $B_r=B_c=64$ 时，$S_{ij}$ 只有 8192 字节，可以直接放在片上 SRAM 里算完、用完即弃。

![Tiling 把 Q K V 切成小块送进 SRAM](https://images.openai.com/static-rsc-4/qcg5k8QBzBsp4Nf7mXFhLolJDape1OvR5-NNjNFZsohttPwVfLMVWN4IczZlyM2WkPwcz6Wa54kXje42yXw_vhygM2xlrB5Ba9uFcmMX0jpjwdFbpf3DyBE3y7CnH5WNolZ5Ak38CD1-lqEi_99qhJ4RPK0qhXyaSPWNyuMkvYkbDTJb6dxuqWRKHwEzBIYh?purpose=fullsize)

*图源：ChatGPT 对话[分享页](https://chatgpt.com/share/6b197e9d-ae00-83e8-8123-a28e6eab0bd7)中的生成配图 Figure 2，许可：对话生成内容（OpenAI 服务条款），未改动。*

图中 $Q,K,V$ 留在 HBM，只有当前的 $Q_{\mathrm{tile}},K_{\mathrm{tile}},V_{\mathrm{tile}}$ 被送进 SRAM；片段算完即弃。完整 $S$ 与完整 $P$ 从头到尾没有在 HBM 里出现过。

这里立刻遇到一个数学障碍：softmax 的分母依赖**整行**所有分数，分块之后每一块只看得到局部，怎么可能算出和一次性计算完全相同的结果？答案在下一步。

## 3. 在线 Softmax：一个可手算的三块例子

先看单个 query 行的 softmax。设它与 6 个 key 的分数是 $S=[2,1,3,5,2,4]$，对应 $V=[1,2,3,4,5,6]$（$d=1$，便于手算）。把它切成三块 $[2,1]$、$[3,5]$、$[2,4]$。

在线 softmax 维护三个量：

- $m$：目前见过的所有分数里的最大值（标量）；
- $l$：以 $m$ 为参考点时的归一化分母，即 $\sum_j e^{S_j-m}$；
- $a$：同样参考点下的加权和，即 $\sum_j e^{S_j-m}V_j$，是一个 $[d]$ 向量。

最终输出是

$$
O=\frac{a}{l}
$$

注意 $a$ 不是 softmax 概率，而是**尚未归一化的加权值累加**，这一点是理解递推的关键。

### 3.1 块 1：初始化

$$
m_1=\max(2,1)=2
$$

$$
l_1=e^{2-2}+e^{1-2}=1+e^{-1}\approx1.367879
$$

$$
a_1=e^{2-2}V_1+e^{1-2}V_2=1\times1+e^{-1}\times2\approx1.735759
$$

此时没有历史，缩放因子 $\alpha=0$。

### 3.2 块 2：最大值跳变

现在分数 $[3,5]$ 来了，新的最大值变成 5：

$$
m_2=\max(m_1,\max(S_2))=\max(2,5)=5
$$

麻烦在于 $l_1$ 和 $a_1$ 都是按旧参考点 $m_1=2$ 算出来的。把它们换到新参考点，只需要乘一个因子 $e^{m_1-m_2}=e^{-3}$：

$$
l_2=e^{m_1-m_2}l_1+\sum_{j\in S_2}e^{S_j-m_2}
$$

代入具体数：

$$
l_2=e^{-3}l_1+e^{3-5}+e^{5-5}=e^{-3}\times1.367879+e^{-2}+1\approx1.203438
$$

$$
a_2=e^{m_1-m_2}a_1+\sum_{j\in S_2}e^{S_j-m_2}V_j
$$

即

$$
a_2=e^{-3}a_1+e^{-2}V_3+V_4\approx4.492424
$$

**这就是在线 softmax 的全部技巧**：最大值变了，不必回头重读之前所有分数，只要把历史累积乘上 $e^{m_{\mathrm{old}}-m_{\mathrm{new}}}$ 就换到了新尺度。

### 3.3 块 3：最大值不变

第三块分数是 $[2,4]$。注意这里 $4$ 小于历史最大值 5，所以 $m_3=5$ 不变，$\alpha=1$：

$$
l_3=l_2+e^{2-5}+e^{4-5}=l_2+e^{-3}+e^{-1}\approx1.621105
$$

$$
a_3=a_2+e^{-3}V_5+e^{-1}V_6\approx6.948636
$$

最终

$$
O=\frac{a_3}{l_3}\approx4.286359
$$

这个值可以直接拿完整 softmax 验算：$\operatorname{softmax}([2,1,3,5,2,4])\cdot[1,2,3,4,5,6]^{\mathsf T}=4.286359$，逐位一致。

### 3.4 一般递推式

把上面的特例写成递推。初始化 $m_0=-\infty$、$l_0=0$、$a_0=0$，对第 $j$ 块：

$$
m_j=\max\!\left(m_{j-1},\operatorname{rowmax}(S_j)\right)
$$

$$
l_j=e^{m_{j-1}-m_j}l_{j-1}+\sum_k e^{S_{j,k}-m_j}
$$

$$
a_j=e^{m_{j-1}-m_j}a_{j-1}+\sum_k e^{S_{j,k}-m_j}V_{j,k}
$$

最后 $O=a_{\mathrm{final}}/l_{\mathrm{final}}$。这三个式子就是 FlashAttention 前向的全部数学基础。

配套实验 B 组用 $B=4,N=64,d=16$，把 chunk 依次设成 $1,4,7,16,64,128$，六种分块下输出都与物化 softmax 逐元素一致（相对误差 $\le 10^{-11}$）。C 组还验证了一个反直觉的性质：正序分块 rescale 发生 1 次、逆序发生 3 次，但两种顺序的输出逐元素相同——**重标定只改变中间尺度，不改变最终结果**。

## 4. 把递推放回矩阵：算法全流程

![FlashAttention 的内外循环与片上计算块](https://images.openai.com/static-rsc-4/280DGACJ0gHsfuTjhROWVfiT5o_x77cN3bcH84Pb1JGB50GFeNkpYGtulSbnVBMbUPRbkwVCOJHIj0BUfvC7dr4rG_TkpGcVne57IMIknfn9sRH3eLr7uLAfsJM67oxpF2-2Ro0dWjI5sqGvwYxuKYuDoFoVkUkD7770uFlRxdh-xeU7cw1u8w9dHIWXQbge?purpose=fullsize)

*图源：ChatGPT 对话[分享页](https://chatgpt.com/share/6b197e9d-ae00-83e8-8123-a28e6eab0bd7)中的生成配图 Figure 3，许可：对话生成内容（OpenAI 服务条款），未改动。*

对一个 query block $Q_i\in\mathbb{R}^{B_r\times d}$，外层固定它、内层遍历所有 $K_j,V_j$。伪代码（来自配套实验的等价实现）：

```python
for Q_block in query_blocks:
    m = -inf
    l = 0
    acc = 0
    for K_block, V_block in key_value_blocks:
        S = Q_block @ K_block.T / sqrt(d)
        m_new = maximum(m, rowmax(S))
        P = exp(S - m_new)
        alpha = exp(m - m_new)
        l = alpha * l + rowsum(P)
        acc = alpha * acc + P @ V_block
        m = m_new
    O_block = acc / l
```

各量的 shape 固定如下，读代码时对着看就不会乱：

| 量 | shape | 说明 |
| --- | --- | --- |
| $S_{ij}$ | $[B_r,B_c]$ | 局部分数 |
| $m_i$ | $[B_r,1]$ | 每行运行最大值 |
| $P_{ij}$ | $[B_r,B_c]$ | 减掉 $m_{\mathrm{new}}$ 的局部指数 |
| $l_i$ | $[B_r,1]$ | 每行归一化分母 |
| $\mathrm{acc}$ | $[B_r,d]$ | 未归一化输出累加 |

这里所有操作都在 SRAM 里完成，循环结束后只把 $O_i$ 写回 HBM。真正的 CUDA kernel 还会叠加 Tensor Core、warp 级并行与双缓冲，但那是工程层，不改变上面这段代数。

## 5. 反向传播：不保存 $P$ 怎么求导

前向省下的显存，如果反向又把它找回来，就白省了。标准反向需要完整的 $P=\operatorname{softmax}(QK^{\mathsf T}/\sqrt d)$，那还是 $O(N^2)$。

FlashAttention 的做法是**存统计量、不存矩阵**，反向时重算。前向额外保存每一行的

$$
L_i=m_i+\log l_i=\log\sum_j e^{S_{ij}}
$$

即 logsumexp。反向按块重新读 $Q,K,V$，算出局部 $S_{ij}$ 后直接复原

$$
P_{ij}=e^{S_{ij}-L_i}
$$

配套实验 G 组逐块验证了这件事：只存 $L_i$、按 $8$ 个一组重算 $P$，与前向物化的 $P$ 在每一块上都逐元素一致，且每行和为 1。D 组另外验证 $m+\log l$ 与数值稳定 logsumexp 逐元素相等。

这是一笔明确的**用计算换显存**：反向多算一遍 $QK^{\mathsf T}$，换来 $N\times N$ 的 $P$ 不再落盘。对访存受限的注意力，这笔交易通常划算。

## 6. 数值稳定性：减去运行最大值不是可有可无

递推里 $\exp(S-m)$ 的减法常被当成「防溢出的工程细节」，其实它是正确性与稳定性的共同前提。

配套实验 E 组给了一个极端例子：$S=[1000,1001,999,1002]$。直接算 $\exp(1000)$ 在 float64 也会溢出成 $\infty$，naive softmax 的定义式直接给出 NaN；而在线算法先取 $m=1002$，所有指数都变成 $e^{-2}$、$e^{-1}$ 这类小数，输出保持有限且与稳定参考一致。

换句话说，$m$ 不只是为了递推，它同时承担了两件事：让 softmax 的数值定义成立，以及让分块累积不溢出。块 2 里 $m$ 从 2 跳到 5 时那个 $\alpha=e^{2-5}=e^{-3}$，就是把旧块「搬」到新参考点上的桥梁。

## 7. IO 复杂度：优化的到底是什么

这是最容易混淆的地方。把三类复杂度分开列：

| 指标 | 标准注意力 | FlashAttention |
| --- | --- | --- |
| 算术复杂度 | $O(N^2d)$ | $O(N^2d)$，没有降低 |
| 中间矩阵显存 | $O(N^2)$ | $S,P$ 不物化 |
| 额外存储 | $O(N^2)$ | 约 $O(Nd)$（存 $L$ 与 $O$） |
| HBM 读写 | $S,P$ 多次往返 | 只搬 $Q,K,V,O$ 与块片段 |

**FlashAttention 没有把 $O(N^2)$ 变成 $O(N)$。** 每个 query 仍要和所有 key 算相似度，乘法次数一点没少。它优化的是访存：把 $N^2$ 个中间元素的写回与读回从关键路径上拿掉。这也是它被称为 IO-aware 而不是 linear attention 的原因。

用配套实验 F 组的数字感受量级：完整 $S$ 是 128 MB，单个 $64\times64$ 片段是 8 KB，两者相差 16384 倍。把「128 MB 写一遍再读一遍」换成「16384 个 8 KB 片段在片上用完即弃」，省下的正是这笔 HBM 往返。论文在 [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) 里对 SRAM 尺寸做了 IO 复杂度分析，证明在一定范围内这个访存量是最优的。

## 8. 三代演进：同一数学，三批不同的优化

三个版本的前向代数完全一样（无近似），区别在「怎么把这段代数跑得更快」。配图展示的是第三代在 Hopper 上的流水线：TMA 生产、Tensor Core 消费、ring buffer 在两者之间过渡，让搬运与计算重叠。

![FA3 面向 Hopper 的 warp-specialized 异步流水线](https://images.openai.com/static-rsc-4/nzKyyH_XlFf_xaTGUVW8dExF9XyGLI828vzqQOQL99-KoR5ihEUGYh5tkYGmiRZpuj9tADBIlUhg2bl6jiU82266NebRjBVie8Ay2MDRposuT-Xw-eG8dSLdvI4zmtTo8yxeJDoUho9O1eKjV7BmUBxs67_B4ZSBcposwMVO5o1bugkHYB1sSv_BPgXFp4gj?purpose=fullsize)

*图源：ChatGPT 对话[分享页](https://chatgpt.com/share/6b197e9d-ae00-83e8-8123-a28e6eab0bd7)中的生成配图 Figure 4，许可：对话生成内容（OpenAI 服务条款），未改动。*

- **FlashAttention（2022）**：IO-aware、分块、在线 softmax、kernel fusion，解决中间矩阵带来的 HBM 往返。
- **FlashAttention-2（2023）**：FA1 只达到理论峰值 FLOPs/s 的 25–40%，瓶颈在工作分区。FA2 减少非矩阵乘 FLOPs、沿序列维并行提升 occupancy、在 thread block 内重新分配 warp 工作以减少 shared memory 通信，达到 50–73%（A100）。
- **FlashAttention-3（2024）**：面向 Hopper，用 TMA 与异步 Tensor Core 把数据搬运和计算重叠，用 warp specialization 交错 matmul 与 softmax，再加块量化与非相干处理支持 FP8。论文给出的 H100 数字是 FP16 最高 740 TFLOPs/s（75% 利用率）、FP8 接近 1.2 PFLOPs/s。

三代的论文年份与数字均取自 arXiv 摘要（链接见本节）。注意这些速度数字是各自论文里的实验设定，彼此硬件与精度不同，不能直接相减比较；配图里的流水线数字来自对话生成的示意图，非本文实验测量。

## 9. 边界与常见误解

**误解一：FlashAttention 是近似算法。** 不是。前向输出与标准注意力精确等价（数值误差级别），反向靠重算 $P$ 得到同样的梯度。近似版本的 block-sparse FlashAttention 是论文另开的一节，不等于主算法。

**误解二：省的是计算量。** 见第 7 节——$O(N^2d)$ 没变，变的是访存。收益上限因此受 SRAM 容量与块大小约束：块太小则片段数多、循环开销大，块太大则放不进片上。

**误解三：$m$ 可以用修正前的分数算。** 数学上 softmax 对参考值的选择是不变的，但真实算 $\exp$ 时上界会被吃掉。本站 FlexAttention 系列第 1 篇用一个 bias 实验量化过这个边界：当修正量把指数推过 float32 的 $2^{127}$，取修正前会直接溢出。结论是「取修正之后的最大值」不只是实现偏好，而是数值上的必要选择。

**适用边界**：序列越长、$N^2$ 中间矩阵越大，省下的访存越可观；短序列上收益有限。反向重计算多花一遍 $QK^{\mathsf T}$，在算力极廉价而显存极紧的场景才划算。本篇只讲代数与访存账，不含任何实测加速比——具体 kernel 的并行与异步细节留给下一篇。

## 10. 小结

把这一篇压缩成三句话：

1. 标准注意力的瓶颈是 $S$、$P$ 两笔 $N\times N$ 的 HBM 往返，不是算术。
2. 分块 + 在线 softmax 让 $S$、$P$ 从不住进显存：最大值跳变时用 $e^{m_{\mathrm{old}}-m_{\mathrm{new}}}$ 缩放历史累积，结果逐元素等价。
3. 反向只存 $L_i$，用重算换显存；三代优化的是访存与利用率，始终没有改变 $O(N^2)$ 的计算复杂度。

配套实验的 33 条断言把这三句话逐位验证了一遍，从 $S=[2,1,3,5,2,4]$ 的手算到 128 MB 的字节账，都落在 `results/stdout.txt` 里。

---

**上一篇**：无（系列首篇）
**下一篇**：FlashAttention 2/3 的并行、异步与低精度

## 参考

- Tri Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
- Tri Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
- Jay Shah et al., *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*, [arXiv:2407.08608](https://arxiv.org/abs/2407.08608)
- 配套实验：[`flashattn-online-softmax`](https://github.com/lrypcy/ipynbs/blob/0b6f7f0/experiments/attention/flashattn-online-softmax)（ipynbs 仓库，`flashattn_lab.py` + `flashattn_lab.ipynb`，33 条断言，输出固化在 `results/stdout.txt`）
