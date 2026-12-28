---
title: 门控注意力Gated Attention
date: 2026-12-28 15:25:17
toc: true
mathjax: true
categories: 
- LLM
tags:
- Attention
---


门控机制已经被广泛应用，从早期的LSTM到近期的SwiGLU，以及推荐系统的里经常加的涨点利器LHUC；阿里Qwen的这篇 Gated Attention 在传统的多头Attention 添加了一个门控，极大提升了模型性能和训练稳定性；论文进行了大量的实验，回答了 **"门控到底贡献了什么、为什么有效、放在哪里最有效"**，有一些比较有趣的insight，这里做一个简单的记录留作日后参考。

<!-- more -->

# 怎么做

> 论文链接: [Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](https://arxiv.org/abs/2505.06708)
作者：Qwen 团队（阿里）+ 爱丁堡 / 斯坦福 / MIT / 清华；NeurIPS 2025 Best Paper。
代码：<https://github.com/qiuzh20/gated_attention>


一句话：在缩放点积注意力（SDPA）的多头输出concat后（最终输出映射前，即下图G1处）应用element-wise sigmoid门控。

<center>
<img src="./gated-attention/gated.png" width="800" class="full-image">
</center>

> 上图(left)表示论文调研了多个加入gate位置：G1-G5，上图(middle)表明gate加到多头输出concat后（即G1）是最优的，加到V后（即G2）也还行。上图(right)表明加入gate后loss曲线更低且训练更稳定，尖刺更少。

形式化表达：

$$
\text{head}_i' = \text{SDPA}(Q_i,K,V)_i \odot \sigma(X W_{g,i}), \\ \qquad o = W_O \cdot \text{Concat}(\text{head}_1',\dots,\text{head}_h')
$$

其中 $\sigma$ 表示 sigmoid，$X$ 表示attention的Query侧输入。

具体怎么加，加在哪，论文做了一系列实验。**实验结果总结**：

- 位置：G1 > G2 ≫ G5 ≈ G3 ≈ G4 → 必须加在 $W_V$ 与 $W_O$ **之间**。
- 形式：乘性 + sigmoid > 加性/SiLU > 纯非线性（RMSNorm / SiLU）> baseline。
- head：head-specific 很重要，不可共享；
- 收益拆分：非线性约贡献一半，query-dependent 稀疏性贡献另一半并额外带来 sink 消除 + 长文本外推 + 训练稳定性。

**最优配置**：**head-specific + multiplicative + sigmoid**，位置选在 **多头输出concat之后（G1）**。


# 为什么有效

对应论文标题的三个词：Non-linearity, Sparsity, and Attention-Sink-Free

## 1. 非线性——打破输出低秩瓶颈

多头 attention 第 $k$ 个 head 第 $i$ 个 token 的输出可写成（Eq.6）：

$$
o_i^k=\Big(\sum_{j\le i} S_{ij}^k \cdot X_j W_V^k\Big) W_O^k=\sum_{j\le i} S_{ij}^k \cdot X_j\,(W_V^k W_O^k)
$$

关键在于 $W_V^k W_O^k$ 可以被吸收成**一个低秩线性映射**（因为 $d_k \ll d_{\text{model}}$），GQA 下 $W_V$ 还在 group 内共享，表达能力进一步被压缩。于是有两种加非线性的方式：

$$
o_i^k=\Big(\sum_{j\le i} S_{ij}^k \cdot \phi(X_j W_V^k)\Big)W_O^k \quad\text{(对应 G2 门控，Eq.7)}
$$

$$
o_i^k=\phi\Big(\sum_{j\le i} S_{ij}^k \cdot X_j W_V^k\Big)W_O^k \quad\text{(对应最优配置 G1 门控，Eq.8)}
$$
这解释了两件事：G1、G2 有效；而 G5（$W_O$ 之后）无效——因为它在低秩映射之外。

## 2. 稀疏性——强制去噪

论文实验表明，哪怕只是在 G1 加一个 RMSNorm（引入非线性）效果也有提升。但 Gated Attention 带来的提升远超简单的 Norm，因为它还引入了更关键的特性——稀疏性。

由于Softmax的存在，标准 Attention 必须要关注点什么，哪怕是垃圾信息。而 Sigmoid Gate 输出大部分都接近0，过滤了大量无效信息，让后续FFN能接收到更纯净的输入。

G2的效果不如G1是因为G1是 Query-dependent 的，而G2处的Gate是与Query无关的，G1 的稀疏性等价于"按当前 query 过滤无关上下文"。

如果人为降低稀疏性，比如将 sigmoid 改为 `NS-sigmoid(x) = 0.5 + 0.5·sigmoid(x)`，即保留非线性但去除稀疏性，实验效果会明显变差。

## 3. 抑制 Attention-sink

标准Attention由于softmax强制归一化，模型在长上下文中经常把大量注意力分数盲目分配给第一个 token，哪怕它和当前query毫无关系，即Attention sink现象。在引入 Gated Attention 后，相当于引入了以当前query为中心的动态过滤机制，首个 token 的注意力权重从原本的 46.7% 直接降到了 4.8% ，Attention Map 变得极其干净，模型不再盲目地盯着开头，而是真正去关注序列中包含语义的部分。

Attention-sink的解决也使模型训练更加稳定（消除了异常激活极值，loss曲线更平滑，可以使用更大的batchsize和学习率），以及在做上下文长度外推时性能更好。


