# Week 0 Day 1：Qwen3-0.6B 在 RTX 3050 4GB 上的显存账

> 用法：先自己估，写下你的数，再展开文末核对。估错没关系，差在哪一步才是今天要学的东西。算完这页可以直接贴进 ai-infra-journey 当第一篇记录。

## 模型参数（查 config.json，不要背）

- 层数 layers = 28
- hidden size = 1024
- attention heads = 16，KV heads = 8（GQA），head_dim = 128
- vocab = 151,936，embedding 与 lm_head 共享（tie_word_embeddings）
- 有效参数量约 0.596B；权重文件约 1.5GB，因为文件里存了未共享的那份 embedding 副本

## 三个问题，先写你的估计

1. FP16 权重占多少显存？
   我的估计：____ GB
2. 上下文 8K、batch=1 时，KV Cache 占多少？
   我的估计：____ GB
3. 4GB 显存里，权重 + 8K KV + 运行时开销之后，还剩多少？最大能开多长上下文？
   我的估计：____

## 公式（估完再看）

- 权重显存 = 参数量 × 每参数字节数（FP16 = 2 字节）
- KV Cache = 2（K 和 V）× 层数 × KV heads × head_dim × 上下文长度 × batch × 每元素字节数
  - 注意用 KV heads（8），不是 attention heads（16）——这正是 GQA 省显存的地方
- decode 速度上限 ≈ 显存带宽 ÷ 每生成一个 token 要读的权重字节数
  - 先查你这张 3050 Laptop 的位宽/带宽版本（不同功耗版带宽差很多），再代入

## 核对答案

<details>
<summary>算完再展开</summary>

- 权重：0.596B × 2B ≈ 1.19 GB（约 1.11 GiB）
- KV Cache 每 token：2 × 28 × 8 × 128 × 2B = 112 KiB/token
  - 4K 上下文 ≈ 0.44 GiB；8K ≈ 0.88 GiB；16K ≈ 1.75 GiB；32K ≈ 3.5 GiB（单 KV 就快吃满 4GB）
- 4GB 账本（8K 上下文）：权重约 1.11 GiB + KV 约 0.88 GiB + 框架/激活/碎片预留约 0.5–0.8 GiB ≈ 2.5–2.8 GiB，还剩约 1.2–1.5 GiB
- 结论：8K 稳，16K 可以试，32K 别想。vLLM 里先把 max_model_len 设 8192，gpu_memory_utilization 别拉满
- decode 上限示例：若带宽 128 GB/s，128 ÷ 1.19 ≈ 107 token/s，这还没算 KV 读取和框架开销，实测必然低于它。实测和上限差多少，就是后面几周要拆的账

一个容易踩的坑：vocab 151,936 × hidden 1024，embedding 一项就约 156M 参数，占全模型约四分之一。小模型里词表是大头，这是读 config 时第一个该注意的比例。

</details>

## 今天收尾只做两件小事

- [ ] 上面三问写下估计并核对，把差得最远的那一问记一句原因
- [ ] 查自己 3050 的带宽版本，算出你的 decode 理论上限，写在这里：____ GB/s → 上限约 ____ token/s

仓库和本地跑通不用今晚赶完，这页算完，Day 1 就成立。
