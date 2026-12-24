# Serving Lab：在双 V100 上演进 llama.cpp 的推理调度

**状态：设计提案，尚无新调度器、分页注意力内核或 GPU 加速结论。** 已提供的
[传输核心与离线测试](../serving/README.md) 只优化请求传输。它不改变采样、模型计算或
KV 布局，也不要求服务端改用 vLLM。本分支沿用补丁仓库形式，不复制完整上游源码。

## 先把两个问题分开

- 连续生成时，两条长序列可能都变慢。先测 **decode + decode**，判断同批验证、
  不同草稿宽度、上下文长度差异和双卡同步各占多少。两路都在解码时，调整
  prefill 分块不会自动加速它们。
- 一条流正在输出，另一条长输入进入时，测试 **decode + prefill**。关注活跃流最长停顿、
  两路 TTFT 和等待队列。这里才是限制每轮新增提示 token 的主要收益点。
- 相同前缀第二次提交时，分别测**上传字节复用、分词后的前缀命中、设备状态恢复**。
  ZV1 允许复用任意相同字节段；模型 KV 则依赖完整前缀、位置和模型状态。不能将
  传输收据、任意中间字节命中或相同文本片段当作可复用的 KV 块。

## 基线和改动边界

补丁仓库起点 `37f31bdd3e9cf289ab699fa93fac50d7f8cb2d5a`；
Qwen4 公开上游固定为 [8e86d543](https://github.com/ggml-org/llama.cpp/tree/8e86d543c8aa4eec47596480d769102894ec3e05)，
再应用 [qwen4-a3b-dflash-auto](qwen4-35b-a3b-dflash-auto.zh-CN.md) 的补丁序列。
以下锚点指准备后的源码，不是这个薄仓库内的同名文件。

| 已有实现 | 下一步扩展 |
|---|---|
| `tools/server/server-queue.cpp` 和 `server-slot-sched.cpp`：任务排队、可用槽位选择和最长公共前缀相似度 | 增加等待时间、状态恢复成本和公平性观测；不要另起一个看不到槽位的 HTTP 排队器 |
| `tools/server/server-context.cpp`：`update_slots()` 相关批次构造先放生成行，再按兼容性和剩余批容量装入提示；已有连续批处理和提示分块能力 | 抽出每轮的纯决策对象，独立控制混合批的提示预算，而不是直接缩小全局 batch |
| `common/speculative.cpp`：自适应 DFlash2，长上下文或多路并行起草时现行策略将提案上限收至 3 | 先保留同一验证批内等宽的约束，再比较兼容分组和调度顺序 |
| `src/llama-kv-cache.cpp`、`src/llama-memory-hybrid.cpp`、`src/llama-memory-recurrent.cpp`、`src/models/qwen4exp.cpp` | 先区分普通注意力 KV、循环状态、卷积历史、草稿状态及检查点；不能把混合模型全部当作标准 K/V 数组 |

参考 [vLLM 的分块预填充与 token 预算](https://docs.vllm.ai/en/stable/configuration/optimization/)
和 [自动前缀缓存设计](https://docs.vllm.ai/en/stable/design/prefix_caching/)。
借鉴其调度与资源核算，保留 GGUF、SM70 CUDA、现有 OpenAI 风格接口和回退栈。
不承诺 vLLM 的命令行、协议扩展或所有并行模式都兼容。

## 第一阶段：先旁路计算，再切换执行

```text
HTTP / SSE -> existing queue -> slot selection -> iteration plan
                                    |                  |
                          prompt / state reuse    compatible rows
                                                       |
                               accepted tokens <- llama_decode + DFlash2
                                       |
                           commit / rollback -> stream
```

1. **只观测**：记录不含正文的轮次统计。按 decode-only、prefill-only、mixed 分桶。
   记录活跃序列数、上下文长度桶、目标验证行数、提案数、接受数、每轮时间、等待时间、
   GPU 内存峰值和状态复制量。每次只新增一个变量。将原调度决策作为对照；
   旁路计划只读计数和元数据，不额外起草、不修改 RNG、KV 或已发送文本。
2. **双路解码**：固定同模型与同采样配置。以现有共同验证为基线，比较按兼容性
   分组和有限轮转；不兼容的 LoRA、不同状态操作或不同草稿形状不能强行合批。
   如果拆批只改善一路而使总吞吐下降，应作为延迟取舍报告，不能称作普遍提速。
3. **混合批**：先扣除本轮的实际验证行，再把剩余预算分给可切分的提示。两个
   生成序列各使用 3 个提案时，最多占 8 个目标行，不能只扣 2 个名义输出 token。
   草稿和目标计算另记成本。处理短尾、拒绝、取消、回退和上下文上界，不能拆开
   不可分的输入片段。无解码负载时允许大块 prefill。
4. **公平性**：正在排队的长提示必须能取得进展。按等待时长增加配额，过期时
   有界轮转，不跨模型或认证边界抢占。不可切分且放不下的工作进入专门轮次，
   超出硬上限则显式拒绝。初期只考虑空闲槽位和轮次边界，不实现任意点抢占。

候选算法（伪代码，不是现有 API 或已启用选项）：

```text
snapshot <- read active tasks, cache watermarks, age, compatible input spans
rows     <- reserve sampled anchors and draft verification rows per compatible group
room     <- max(0, target_batch_capacity - rows)
budget   <- if decoding then min(room, mixed_prefill_cap) else room
plan     <- schedule eligible prompt spans within budget, honoring age and checkpoints
validate plan against slot limits, context, memory and microbatch constraints
execute only if enabled; on failure honor the original retry/rollback semantics
publish only accepted tokens; release temporary rows on reject, cancel or end
```

全局 batch 上限、物理 microbatch 和混合 prefill 配额是三个参数。优先用现有
`can_batch_with`、上下文检查、检查点和拆批逻辑做硬约束。不要为适应调度而降低
上下文上限、量化精度、最大生成长度，或隐式关闭投机解码。

## 第二阶段：前缀共享和分页内存

先验证同槽复用、槽间复制与检查点命中，再考虑 GPU 物理分页。调度器可先用逻辑块
估算容量；逻辑块表本身不会减少注意力读取量，也不会让现有内核自动支持分页。

- 缓存身份包括安全域、模型与适配器版本、位置/旋转配置、KV 格式、多模态输入及
  链式 token 前缀。只共享已提交的完整前缀。未提交的猜测、尾块与可变状态私有；
  分叉时写时复制，过期和取消按引用计数回收。
- 只有注意力 KV 与对应位置的循环/卷积历史、必要的草稿状态都可恢复时才算命中；
  否则退回最近一致的检查点并重算缺口。验证拒绝后恢复相同目标与草稿位置，
  不允许跨会话串用状态。释放物理块要等待使用它们的 GPU 工作完成。
- 对比分页内核、连续布局和必要拷贝开销。先做小范围原型，检验 SM70 量化 KV
  的访存对齐、块表开销、跨卡同步、显存碎片和长上下文结果，再决定是否替换原布局。
  不要在每一步把所有页重新收集到连续大缓冲区后只计算核函数耗时。

## 复现与准入

沿用现有 [构建及启动说明](qwen4-35b-a3b-dflash-auto.zh-CN.md) 和
[证据规范](../CONTRIBUTING.md)。新增候选须独立版本目录、独立回环端口、显式开关，
默认关闭，不覆盖原服务。先跑正确性和取消测试，再跑性能；不用线上真实会话。

| 场景 | 固定输入与对照 | 重点观察 |
|---|---|---|
| 单路 | 4K、64K、128K、256K，固定生成长度 | 单流 decode TPS、显存、首字和输出一致性 |
| 双路稳定生成 | 64K+64K、128K+256K，错开预填充，统计实际重叠窗口 | 总 TPS、慢流 TPS、每流 P95 间隔 |
| 长提示插队 | 生成中注入 64K 或更长冷提示，比较原策略和不同混合配额 | 已有流 P95 间隔、新流 TTFT、最长排队时间 |
| 重复与分叉 | 同前缀、尾部变化、头部变化、不同安全域、取消与重连 | 实际重算量、隔离、内存回收、投机回退正确性 |

- 每组先预热，至少 3 次有效重复；P95 需足够多的样本并报告样本量。固定驱动、
  构建、时钟策略、采样、token 序列和请求到达顺序，分别记录冷、热缓存。
- 总 TPS = 同一测量窗口内所有序列新增的已提交 token 数之和 / 窗口墙钟秒数。
  记录每个请求输出和实际重叠窗口，不把不同阶段的瞬时峰值相加；不能用
  `n_prompt_tokens` 的增长替代生成数。首字按首个有效输出增量，不用 HTTP 响应头时间。
- 确定性对照比对 token ID、停止条件和请求归属；若批形状引入数值差异，
  单独检查 logits 和采样差异，不能把未验证的结果宣传成无损。
- 建议合并门槛（非测量结果）：在目标双路负载中总 TPS 至少提升 10%，单路吞吐
  回退不超过 3%，慢流无饥饿，P95 间隔回退不超过 5%。专门优化延迟的候选另定
  指标，单独报告取舍。任一状态恢复、取消、内存上界或隔离测试失败均不启用。
