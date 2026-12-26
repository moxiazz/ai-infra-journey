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
