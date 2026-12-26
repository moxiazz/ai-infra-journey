# Week 0 Day 5：上下文长度扫描（2026-12-26）

固定 batch=8，输出 64 token，greedy，3 次取中位数，warm-up 丢弃。模型 Qwen2.5-0.5B-Instruct FP16，RTX 3050 Laptop 4GB。KV 理论 12.0 KB/token/sequence。

| prompt | prefill(s) | total(s) | decode ms/step | total tok/s | peak GB | KV theory MB |
|---|---|---|---|---|---|---|
| 36 | 0.034 | 1.58 | 24.2 | 323.9 | 1.04 | 9.8 |
| 256 | 0.165 | 1.77 | 25.0 | 289.7 | 1.10 | 31.5 |
| 1024 | 0.649 | 2.30 | 25.7 | 223.0 | 1.40 | 107.0 |
| 4096 | 2.936 | 4.58 | 25.7 | 111.8 | 2.60 | 408.9 |

## 结论
- decode 基本不动：24.2 → 25.7 ms/step。prompt 拉长 114 倍，decode 只慢约 6%。每步多读的 KV 相对固定开销（权重读取 + Python/kernel launch）是零头。
- 变慢全在 prefill：0.034 → 2.936 s，涨约 86 倍。4096 档 prefill 占总时间 64%。
- 总吞吐 323.9 → 111.8 tok/s，掉约 65%，原因是首 token 等待变长，不是 decode 变慢。
- 显存峰值 1.04 → 2.60 GB。4096 档 KV 理论 409 MB，差值约 1.2 GB 是 prefill 激活值。长 prompt 先爆显存，爆的不是 KV 是激活值。

## 概念
- Prefill 是计算瓶颈：线性层正比于长度，attention 正比于长度平方。
- Decode 是带宽瓶颈：每步读全部权重 + 历史 KV，KV 增量相对固定开销小。
- 生产解法：chunked prefill 切块交错、PagedAttention 分页管理 KV、prefix caching 复用前缀 KV。

## 实验二：量化对比（同日）
FP16 vs INT8 vs INT4(NF4)，bitsandbytes，batch 1/8，输出 64。

| 精度 | batch=1 tok/s | batch=8 total tok/s | peak GB (b=1) |
|---|---|---|---|
| FP16 | 40.0 | 252.6 | 1.00 |
| INT8 | 5.2 | 35.5 | 0.65 |
| INT4 | 19.2 | 132.1 | 0.49 |

结论：量化省显存不等于加速。bitsandbytes 每步先把权重反量化回 FP16 再算，0.5B 小模型反量化开销吃掉带宽收益，INT8 的离群值分解慢约 8 倍。生产加速靠 AWQ/GPTQ + 融合反量化 kernel：权重以低精度读入、寄存器内即时还原。量化加速三要素：算法保精度、kernel 融合反量化、硬件支持低精度计算。

## 实验三：AWQ 官方模型（同日）
Qwen2.5-0.5B-Instruct-AWQ，transformers 5.x 经 gptqmodel 加载，kernel 为 AwqGEMMTritonLinear（Marlin 未启用）。

| 精度 | batch=1 tok/s | batch=8 total tok/s | peak GB (b=1) |
|---|---|---|---|
| AWQ INT4 | 12.1 | 119.9 | 0.47 |

结论：比 bnb INT4（19.2）还慢，显存最省。Triton GEMM kernel 为大 batch 设计，batch=1 矩阵向量乘分块浪费；0.5B 模型维度小，launch 与解包开销盖过带宽收益。量化加速 = 算法 × kernel × 模型规模 × batch 形态，四者对齐才加速。小模型单请求 FP16 最快。Marlin 专为小 batch 低精度 decode 设计，学思想不复现。
