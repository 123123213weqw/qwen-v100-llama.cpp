# 双 V100：DFlash2 自动选择 3 或 7 个候选

`qwen4-a3b-dflash-auto` 在 [fused](qwen4-35b-a3b-fused-2026-12-08.zh-CN.md) 的
同一上游版本、同一前四个补丁上追加 05–08。不改变以前的构建和启动默认值。

## 构建与启动

在具有 CUDA 开发环境的 V100 构建机上，从本仓库根目录运行。使用新的构建目录和空闲的回环端口。
需要 Qwen4-35B-A3B Uncensored Q6_K（F16 HC）和匹配的 DFlash2 Q8_0 草稿，
不包含模型权重。下面的配置是两张 32 GiB V100 PCIe，按层切分，草稿固定在第二张卡。

```bash
variant=qwen4-a3b-dflash-auto
./scripts/prepare-source.sh "$variant"
./scripts/build-sm70.sh ".work/llama.cpp-$variant" ".work/build-$variant"

LLAMA_SERVER=".work/build-$variant/bin/llama-server" \
MODEL=/path/to/target.gguf DRAFT_MODEL=/path/to/dflash2.gguf \
LLAMA_SM70_DFLASH_AUTO=1 SPEC_DRAFT_MAX=7 BACKEND_SAMPLING=on \
CONTEXT=1048576 PARALLEL=2 BATCH=8192 UBATCH=1024 \
KV_TYPE_K=q8_0 KV_TYPE_V=q8_0 PORT=18080 \
./scripts/run-qwen4-a3b-dual-v100.sh
```

启动日志中的 `SM70 DFlash2 auto active` 表示分流已启用。将
`LLAMA_SM70_DFLASH_AUTO` 设为 `0` 或取消设置后重启，即恢复固定上限；
不用回退 CUDA 补丁。完整回退时改用分开的旧构建目录。

## 运行逻辑

- 05：改进 SM70 上的稀疏 KV 转换和长上下文注意力，加入 Q6_K MoE 特化，
  合并采样结果读取，减少重复同步与拷贝。该补丁同时涉及 llama 库和调用方，需一起构建。
- 06、07：分别优化验证批次为 8 行和 2–4 行时的 Q6_K 路由专家调度。
  行数含锚点，提案上限 3 对应最多 4 行。保留其他形状和架构的回退路径。
- 08：只在 DFlash2 草稿为 8 槽、selector top-16、非概率式提案、
  上限 7、下限不高于 1、最低概率为 0 时允许自动选择。目标模型仍验证所有提案。
  每序列从 3 开始，统计每轮是否至少接受 3 个候选，指数移动平均初值 0.32、
  更新权重 0.112。每 12 轮判断一次，高于 0.55 切到 7，低于 0.32 切回 3。
  当前 token 位置达到 4096 时固定 3；多个序列同时起草时也统一用 3，
  以保证同一批的 selector 块等宽。4096 是工程分界，不是测出的最优阈值。

## 验证范围

以下为选择策略时的**分开实验**。四道未参与设阈值的短题分别生成 320 个 token；
长文是在同一份 213,000 token 合成前缀上复用问答、改问代码，各生成 512 个 token。
温度 0，固定生成长度，忽略 EOS，单请求。吞吐按各次输出数减 1 后求和，
再除以总生成秒数，不含预填。不是旧文档的结构化输出基准。

| DFlash2 提案策略 | 短题 tok/s | 长文 tok/s |
|---|---:|---:|
| 固定 7 | 99.82 | 90.75 |
| 固定 3 | 109.45 | 95.91 |
| 只按命中率调整 3/7（无长文强制限制） | 112.66 | 89.41 |

因此 08 将短题的自适应逻辑与长文固定 3 组合。新分流版实测覆盖了两道短题、
4096 边界、16,384 token、非零温度、两个槽位重叠生成和聊天接口；
没有将上述 213K 数据当作分流版重测。只替换窄批次 CUDA 库的 26 对请求
输出 token 序列与提案、接受计数一致。改变提案长度则可导致输出分叉，
不是逐 token 一致性或质量等价的承诺。

本补丁栈从锁定的上游版本重建后，涉及的 17 个源文件中 16 个与实测构建输入
逐字节一致；`common/sampling.cpp` 仅保留原有公开补丁 01 的英文注释差异。
