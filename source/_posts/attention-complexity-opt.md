---
title: Attention性能优化
date: 2026-12-28 15:54:20
toc: true
mathjax: true
categories: 
- LLM
tags:
- Attention
---

标准 Transformer 中的 Self-Attention 的复杂度是 $O(L^2)$，L为序列长度，对于序列很长时复杂度变得难以接受，需要优化。分为两大类：**算法优化**（通常会改变计算结果，是一种近似）和**工程优化**（理论上保持结果不变，通过工程优化加速）。

<!-- more -->

# 算法优化（用精度换效率）

## 稀疏注意力：只关注部分Token

> [Generating Long Sequences with Sparse Transformers](https://papers.cool/arxiv/1904.10509)

核心思想是让每个 token 只关注一部分其他 token，而非全部，从而将复杂度从 $O(L^2)$ 降至 $O(L\log(L))$ 甚至 $O(L)$。

sparse attention 与传统 self-attention（称为 dense attention） 的区别在于：

- dense attention：每个 token 之间两两计算 attention， $O(L^2)$ 
-  sparse attention：每个 token 只与其他 token 的一个子集计算 attention，复杂度  $O(L\log(L))$。具体来说，sparse attention 除了相对距离不超过 k（局部紧密相关）以及相对距离为 k，2k，3k...（远程稀疏相关）的 token，其他所有 token 的注意力都设为 0，如下图所示：

<center>
<img src="./attention-complexity-opt/sparse_attention.png" width="600" class="full-image">
</center>

> 图片来源：[为节约而生：从标准Attention到稀疏Attention —— 科学空间](https://spaces.ac.cn/archives/6853)

使用 sparse attention 的好处主要有以下两点：

1. **减少注意力层的计算复杂度**，节约显存和耗时，从而能够处理更长的输入序列（GPT-3 上下文长度扩展至 **2048**）。
2. **具有“局部紧密相关和远程稀疏相关”的特性**，对于距离较近的上下文关注更多，对于距离较远的上下文关注较少。

**PyTorch 原生高效实现**

PyTorch 较新版本引入的  `torch.nn.attention.flex_attention` 允许通过一个评分函数（score_mod） 来定义任意的注意力模式，并且结合`torch.compile`能够生成优化的内核，在**不实际分配完整 N×N 注意力矩阵**的情况下进行计算，从而获得真正的效率提升。
以下是使用 `flex_attention` 实现滑动窗口注意力的概念性示例：

```python

import torch
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
def sliding_window_score_mod(score, b, h, q_idx, kv_idx):
    """评分修改函数：只保留滑动窗口内的连接。"""
    window_size = 64
    # 条件：key 的索引在 query 索引的窗口范围内
    return score.masked_fill(
        (kv_idx < q_idx - window_size // 2) | (kv_idx > q_idx + window_size // 2),
        float('-inf')
    )
实际使用时，flex_attention 会利用此函数生成高效的计算路径
output = flex_attention(q, k, v, score_mod=sliding_window_score_mod)
```

这种方法将稀疏模式的定义与底层高效实现解耦，是 PyTorch 中进行自定义高效注意力的推荐方法。

## 线性注意力：去掉Softmax

> [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/pdf/2006.16236)

核心思想：通过数学变换（如核函数近似）将会导致二次复杂度的 softmax 计算重构为线性计算，将复杂度降至  $O(L)$。

Linear Attention与原始 Full Attention主要不同点：
- Linear Attention去掉了softmax计算；
- 因果Attention由一个因果Mask矩阵乘法运算转变成了递推运算，类似RNN。

由于线性注意力计算效率较高，目前在一些主流LLM模型（如Qwen、Kimi等）都有应用，一般和Full Attention混用，平衡效果和性能。

### Softmax带来的问题

回顾一下标准Scaled-Dot Attention，形式为  
$$
\text{Attention}(Q,K,V)= \text{softmax}(\frac{QK^T}{\sqrt{d_k}})V
$$
这里的 $Q \in \mathbf{R}^{L \times d_k}, K \in \mathbf{R}^{L \times d_k}, V \in \mathbf{R}^{L \times d_v}$，$QK^T$ 这一步我们会得到一个 $L \times L$ 的矩阵，这一步决定了Attention复杂度为二次复杂度。如果我们不考虑缩放因子（因为可以提前在Q或者K中除掉），且没有Softmax，那么就变成了三个矩阵连乘 $QK^TV$ ，根据矩阵乘法的结合律，可以先计算 $K^TV$  得到一个 $d_k \times d_v$ 的矩阵，由于 d 相比 L 一般是很小的可以忽略，这一步的复杂度近似为 $O(L)$，然后再用 Q 左乘这个矩阵，最终复杂度还是线性复杂度 $O(L)$。也就是说，**去掉Softmax的Attention的复杂度可以降到最理想的线性复杂度。**

<center>
<img src="./attention-complexity-opt/linear.png" width="600" class="full-image">
</center>

### 线性注意力的基本形式

Transformers are RNNs（2020年）提出了一种替换softmax的方法。先把原始Attention写成单个输出元素的表达式（不考虑缩放因子）：

$$
Attention(\boldsymbol{Q},\boldsymbol{K},\boldsymbol{V})_i = \frac{\sum\limits_{j=1}^L e^{\boldsymbol{q}_i^{\top}\boldsymbol{k}_j}\boldsymbol{v}_j}{\sum\limits_{j=1}^L e^{\boldsymbol{q}_i^{\top}\boldsymbol{k}_j}}
$$
所以可以看做原始Attention就是先算 q 和每个 k 的相似度 $e^{\boldsymbol{q}_i^{\top}\boldsymbol{k}_j}$ ，再把相似度作为权重对 v 作加权平均，写成一般化定义：
$$
Attention(\boldsymbol{Q},\boldsymbol{K},\boldsymbol{V})_i = \frac{\sum\limits_{j=1}^L \text{sim}(\boldsymbol{q}_i, \boldsymbol{k}_j)\boldsymbol{v}_j}{\sum\limits_{j=1}^L \text{sim}(\boldsymbol{q}_i, \boldsymbol{k}_j)}
$$
为了保证注意力特性，上式要求 $\text{sim}(\boldsymbol{q}_i, \boldsymbol{k}_j)\geq 0$ 。为了能够先计算 k 和 v ，再用 q 进行左乘以实现线性复杂度，上式需要把相似度函数进行拆分：
$$
\text{sim}(\boldsymbol{q}_i, \boldsymbol{k}_j) = \phi(\boldsymbol{q}_i)^{\top} \varphi(\boldsymbol{k}_j)
$$
其中 $\phi(\cdot),\varphi(\cdot)$ 是值域非负的核函数（激活函数）。论文 Transformers are RNNs 选择的是 $\phi(\cdot) = \varphi(\cdot) = elu(x)+1$ 。

苏神在[线性Attention的探索](https://spaces.ac.cn/archives/7546)还提出一种更接近原始softmax的核函数选择，由泰勒展开有
$$
e^{\boldsymbol{q}_i^{\top}\boldsymbol{k}_j} \approx 1 + \boldsymbol{q}_i^{\top}\boldsymbol{k}_j
$$
如果 q 和 k 都做了归一化，那么二者内积就大于 -1，上式大于0，满足相似度要求，即
$$
\text{sim}(\boldsymbol{q}_i, \boldsymbol{k}_j) = 1 + \left( \frac{\boldsymbol{q}_i}{\Vert \boldsymbol{q}_i\Vert}\right)^{\top}\left(\frac{\boldsymbol{k}_j}{\Vert \boldsymbol{k}_j\Vert}\right)
$$
理论上这个形式更加接近原始的softmax Attention。


### RNN形态

在decoder-only的架构中，使用的是Casual Attention，也就是第 t 个输出只会感知 t 之前的序列。此时，如果不考虑核函数（这不影响推导），有
$$
\boldsymbol{o}_t = \sum_{j=1}^t \boldsymbol{v}_j (\boldsymbol{k}_j^{\top} \boldsymbol{q}_t) = \sum_{j=1}^t (\boldsymbol{v}_j \boldsymbol{k}_j^{\top}) \boldsymbol{q}_t = \left(\sum_{j=1}^t \boldsymbol{v}_j \boldsymbol{k}_j^{\top}\right) \boldsymbol{q}_t
$$
记括号部分为 $\boldsymbol{S}_t$ ，那么可以写成递推形式：
$$
\boldsymbol{o}_t = \boldsymbol{S}_t \boldsymbol{q}_t, \qquad \boldsymbol{S}_t = \boldsymbol{S}_{t-1} + \boldsymbol{v}_t \boldsymbol{k}_t^{\top}
$$
由此可见，Causal线性Attention可以看成一个以 $\boldsymbol{S}_t$ 为 State 的RNN，这也是论文 Transformers are RNNs 标题的由来。

参考RNN的一些改进（比如LSTM引入Gate，加入遗忘机制等），线性Attention也有一系列改进工作，如DeltaNet，Mambda等。

## 紧凑注意力：减少KV Cache开销

目前主流的自回归LLM使用的是Causal Attention，在token by token递归生成时，新预测出来的第 t+1 个token，并不会影响到已经算好的 $\boldsymbol{k}_{\leq t} ,\boldsymbol{v}_{\leq t}$ ，因此这部分结果我们可以缓存下来供后续生成调用，避免不必要的重复计算，这就是所谓的KV Cache。

当上下文很长时，这个KV Cache会很大，以至于单卡甚至单机放不下，那就需要进行多卡甚至多机通信，拉慢整体推理速度。下文的MQA、GQA、MLA，都是围绕“**如何减少KV Cache存储开销的同时尽可能地保证效果**”这个问题发展而来的。

- **MQA (Multi-Query Attention)**：所有注意力头共享同一组 Key 和 Value 投影，大幅减少 KV cache。
- **GQA (Grouped-Query Attention)**：折中方案，将注意力头分组，每组共享一组 Key 和 Value，在效率和效果间取得平衡。
- **MLA (Multi-head Latent Attention)**：由 DeepSeek V2提出，将 Key 和 Value 投影到一个低维的潜在向量空间进行缓存，实现了极致的压缩率。

<center>
<img src="./attention-complexity-opt/mha.png" width="800" class="full-image">
</center>

> 图片来源：[DeepSeek-V2](https://arxiv.org/abs/2405.04434)

### MQA：所有头共享KV

MQA，即“**M**ulti-**Q**uery **A**ttention”，直接让所有 Head 共享同一个K、V，这样的话KV Cache直接减少 1/h ，h是头数。效果方面，目前看来大部分任务的损失都比较有限，共享了 KV 将会导致Attention的参数量减少了将近一半，而为了模型总参数量的不变，通常会相应地增大FFN/GLU的规模，这也能弥补一部分效果损失。

### GQA：分组共享，折中方案

相比MQA将所有头共享一个KV可能带来的效果损失，GQA（**G**rouped-**Q**uery **A**ttention）则是标准MHA与MQA之间的过渡版本。GQA 将所有Head分为g个组（g可以整除h，当 g=h 时就是MHA，g=1 时就是MQA），每组共享KV。GQA虽然压缩率比如MQA，但效果更有保证，使用更广泛一些。

### MLA：低秩压缩

MLA（**M**ulti-head **L**atent **A**ttention）由[DeepSeek-V2](https://arxiv.org/abs/2405.04434) 提出，其主要思路是采用低秩投影来压缩KV。

MLA 先用下投影把输入（这里用 h 表示） 压缩一个低维潜变量 c 并缓存它：

$$
c_j^{KV}=W^{DKV}h_j,\qquad c_j^{KV}\in \mathbb{R}^{d_c}.
$$

这里 $d_c$ 是 KV 压缩维度，注意这里的 c 是多头共享的。

然后再解压：每个头用自己的上投影，从同一个潜变量中生成 Key 和 Value：

$$
k_{j,i}^{C}=W_i^{UK}c_j^{KV},\qquad v_{j,i}=W_i^{UV}c_j^{KV}.
$$

这里有两层共享：不同头共享同一个潜变量，Key 和 Value 也来自同一个潜变量。但各头的上投影不同（上述公式下标 i 表示第 i 个头），所以它们的 Key 和 Value **不相同**。这正是 MLA 和 MQA 的区别：**MQA 共享并缓存的是投影后的 K、V；而MLA 共享的是生成 K、V 的输入（压缩后的 c） 。**
> 值得一提的是，虽然缓存的是 c 而不是KV，如果不考虑位置编码，由于计算K使用的上投影矩阵 $W^{UK}$ 可以被吸收进计算Q的 $W^Q$ ，计算V使用的 $W^{UV}$ 可以被吸收进注意力最终输出的映射矩阵 $W^O$，所以效果和缓存KV是一样的。  

**训练**
训练阶段由于要处理所有Token，此时流程和标准MHA差别不大，只是有压缩和解压缩的过程。流程如下：
- 压缩：把输入压缩成 c 用于计算KV，类似的，也会再把输入压缩用于Q的计算（为了节约训练参数）
- 解压：用上投影恢复KV，以及Q
- 注意力计算

**推理**
在推理阶段（自回归生成），我们每次只处理一个新 token，并要用到之前所有 token 的缓存。流程如下：
- 压缩并缓存：对于一个新Token，先对输入压缩成 c 并缓存
- 解压：计算得到当前query对应的Q，再对历史所有token根据缓存的 c 恢复成 KV
- 注意力计算：用当前的Q以及历史的KV，计算注意力输出

**RoPE与缓存的冲突**

前面提到，MLA在做KV缓存的时候依赖将计算K使用的上投影矩阵 $W^{UK}$ 吸收进计算Q的 $W^Q$ ，但如果考虑RoPE的话，这一步就没法实现了：

$$
q_i = R_i  W^{Q} c_i^{Q}, \quad k_i = R_i W^{UK} c_i^{KV} \\
q_t^{\top}  k_i = (R_t  W^{Q} c_t^{Q})^{\top} (R_i W^{UK} c_i^{KV}) = {c_t^{Q}}^{\top} {W^{Q}}^{\top} R_{t-i}^{\top} W^{UK} c_i^{KV}
$$

其中 R 为旋转位置编码矩阵（满足 $R_{t}^{\top} R_{i} = R_{t-i}^{\top}$），由于**矩阵乘法不满足交换律**，旋转矩阵的存在让结果中的 ${W^{Q}}^{\top} R_{t-i}^{\top} W^{UK}$ 没法将 $W^Q$ 和 $W^{UK}$ 吸收成一个矩阵。

要怎么办呢？Deepseek采用了一个把RoPE解耦出来的办法：把 Q 和 K 各自拆成内容与位置两部分，内容不做旋转，保留矩阵吸收，位置单独做 RoPE。具体的，为每个头的Q、K新增 $d_r$ 个维度用来添加RoPE，这部分是由原始输入乘上旋转矩阵得到的，其中 K 新增的部分每个Head共享（在推理时缓存）。此时，MLA推理时需要**缓存的就是内容潜变量 c 和 位置 K，均是多头共享的**。


# 工程优化（极致榨取硬件性能）

## KV Cache：用空间换时间

目前主流的自回归LLM，在token by token递归生成时，新预测出来的第 t+1 个token，并不会影响到已经算好的 $\boldsymbol{k}_{\leq t} ,\boldsymbol{v}_{\leq t}$ ，因此这部分结果我们可以缓存下来供后续生成调用，避免不必要的重复计算，这就是所谓的KV Cache，用空间换时间。

## PagedAttention：高效显存管理

PagedAttention 的提出是为了解决KV Cache带来的显存碎片利用率低的问题，该问题的主要原因在于将 KV Cache 存储在连续的显存空间中，会导致：

1. 碎片：由于 KV Cache 占用的显存大小随着 seq_len 动态变化，所以对于每个请求都需要预留 max_seq_len 对应的显存大小给 KV Cache。预留的这部分显存在请求的整个生命周期都被保留，未被使用的部分无法被其他请求利用，存在浪费；不同 max_seq_len 也导致显存碎片化严重。
2. 无法进行内存共享：在使用 Beam search 进行输出时，系统会为每个请求产生多个输出，这些输出序列具有公共前缀，它们可以共享 KV cache。如果直接把 KV cache 存储在单独的连续空间中，就无法进行共享。

受到操作系统使用带分页的虚拟内存解决了内存碎片和共享的方案启发，PagedAttention 将请求的 KV Cache 划分成固定大小的块（blocks），每个 block 存储固定数量 tokens 对应的 KV Cache 数据。block 数量按需分配，此时同一条请求的 block 就不是物理连续的了，减少了大量的显存预分配导致的显存浪费与碎片问题；此外，还可以按 block 为单位进行共享。

## Flash Attention：降低存储访问开销

### 核心思想

核心思想：通过分块计算Softmax来降低存储访问开销（Memory Access Cost，MAC），**注意不是降低FLOPS（甚至还增加了FLOPS）**。

FlashAttention是一种精确的优化算法，它的计算结果在理论上与标准的Attention一致（实际会因数值问题有轻微差异）。

先来看一下GPU的存储结构：
<center>
<img src="./attention-complexity-opt/flash.png" width="600" class="full-image">
</center>

> A100存储结构以及FlashAttention示意图，[图片来源](https://arxiv.org/pdf/2205.14135)

其中GPU的存储主要由两部分构成：HBM（High Bandwidth Memory）和SRAM（Static Random-Access Memory）。从上图可看出，SRAM的读写速度远大于HBM，但其存储空间则远小于HBM。

原始的Attention由于存在较多存储访问密集型任务（如Softmax），需要多次读写HBM，FlashAttention的核心思想就是将Softmax进行分块然后送进SRAM进行计算，减少对HBM的读取。

### Softmax分块计算

回顾下标准的Softmax计算：
- 先用每个元素减去全局最大值（为了后续exp的数值稳定性）
- 再计算每个元素的EXP项，以及所有EXP的和
- 最后用每个元素的EXP项除以总的EXP和，得到最终的Softmax值

分块Softmax的算法：
- 首先计算一个分块的局部Softmax值，然后存储起来。
- 当处理完下一个分块时，可以根据此时的新的最大值和全局EXP求和项来更新旧的Softmax值。接着再处理下一个分块，然后再更新
- 当处理完所有分块后，此时的所有分块的Softmax值都是“全局的”。

假设我们要计算从1到10的平均值，但每次只能算两个数。那么FlashAttention v1的计算方法类似于：
- 第一次算出前两个数的平均值，并记录下当前已经计算过的数字数量N：(1 + 2) / 2 = 1.5,  N=2
- 第二次算出前三个数的平均值，需要使用之前的N（N=2）来更新： ((1.5×2) + 3) / 3 = 2,  N=3。
- 以此类推...
换言之，这种方法每一步计算出的都是前N个数精确的平均值，当有新的值来了后，我们再更新至新的全局平均值。

改进版FlashAttention v2的方法类似于：
- 第一次算出前两个数的和，并记录下当前已经计算过的数字数量N： 1 + 2 = 3, N = 2。
- 第二次算出前三个数的和，并记录下当前已经计算过的数字数量N： 3 + 3 = 6, N = 3。
- 以此类推...
计算完毕后，只需要将当前的总和除以N即可。

除此之外，v2还有一个针对Causal Mask的优化：FlashAttention v1本身基于分块计算，因此如果某个分块需要被完全mask，那么可以直接跳过该分块，而无需进行任何计算。


# 参考
- [Generating Long Sequences with Sparse Transformers](https://papers.cool/arxiv/1904.10509)
- [为节约而生：从标准Attention到稀疏Attention —— 科学空间](https://spaces.ac.cn/archives/6853)
- [线性Attention的探索：Attention必须有个Softmax吗？—— 科学空间](https://spaces.ac.cn/archives/7546)
- [LLM线性注意力(LinearAttention)的原理与细节(AlphaDeltaGate)解析 —— 知乎](https://zhuanlan.zhihu.com/p/1969419528065773811)
- [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/pdf/2006.16236)
- [缓存与效果的极限拉扯：从MHA、MQA、GQA到MLA —— 科学空间](https://spaces.ac.cn/archives/10091)]
- [万字长文详解FlashAttention v1/v2](https://zhuanlan.zhihu.com/p/642962397)
