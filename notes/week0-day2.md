# Week 0 Day 2：本地 Qwen3-0.6B 测速 🐢

书读不进去，改成动手先行：先跑，再翻书查。

## 环境

- GPU：RTX 3050 Laptop 4GB（带不带 A 待确认）
- 模型：Qwen3-0.6B，FP16，HuggingFace transformers

## 结果

- 模型加载：1.90s
- Prefill（输入 36 tokens）：39.3 ms
- Decode 生成 128 tokens × 3 次：32.5 / 31.6 / 27.9 tok/s，平均 **30.7 tok/s**
- 峰值显存（张量）：0.94 GB，整卡 1.75/4.00 GB

## 对账 Day 1

- 显存：权重估算约 1.2 GB，实测张量 0.92 GB，同量级 ✅
- 带宽天花板：不带 A 约 160 tok/s，带 A 约 107 tok/s。实测 30.7 tok/s，只用到约两到三成 😅
- 差距不在显卡，在 `generate` 的逐 token Python 开销：小模型每步计算量小，kernel 启动和 Python 循环的固定成本占比大

## 学到的

- Prefill 并行处理输入，快；decode 逐个生成，慢。推理分两阶段优化的原因亲手测到了
- 下一步：测 batch 增大时吞吐怎么变，看固定开销怎么被摊薄
