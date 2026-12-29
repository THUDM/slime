# CREMA / KL 中心化实现计划

调研基准：当前仓库 HEAD `d07f0eb`；论文 [CREMA](https://arxiv.org/pdf/2612.40955)，v1（2026-12-24）。本文是实施计划，尚未实现或测试。

## 目标与边界

先在现有 Megatron score centering 路径上加入论文式局部 KL 中心化；默认关闭，保证已有行为不变。再独立实现 EMA 参考模型，最后才称为完整 CREMA。第一阶段优先 top-k、temperature=1、top_p=1，无 TIS、router replay、熵正则、reward KL；其他组合在数学定义和测试齐备前显式拒绝。固定 reference 的阶段是 CREMA 的局部 KL 组件，不是完整 CREMA。

## 数学契约

设 B 为生成时 sampler，Q 为当前训练策略，P 为参考策略，a 是实际 token。令 δ(a)=log Q(a|h)-log P(a|h)，b=E_B[δ]，s(a)=log Q(a|h)-E_B[log Q(·|h)]。在求梯度时 B、P、δ、b 和优势 A 均视为常数。每个 token 的 surrogate 梯度应等于

`- stopgrad(A - λ(δ(a)-b)) * grad(s(a))`。

实际实现可重用现有 score-centering correction，但要保证 KL 项同时作用于 sampled score 和 correction；现有单独 K2 loss 只得到未中心化梯度，不能直接沿用，也不能额外重复加一次 KL。baseline b 是每个 prefix 下的词表期望，不是 batch、序列或 sampled-token 平均。仅启用 centered KL 而不启用 b，是合理消融，但不是完整 Eq. (6)。

## 仓库现状和关键差距

- `slime/backends/megatron_utils/loss.py` 的 `get_score_centering_terms` 实现 top-k 长尾近似和 top-p replay；`policy_loss_function` 将 correction 只乘 reward advantage，之后另加原有独立 KL loss。必须改为相同 token 系数同时乘 sampled loss 和 correction。
- sampler top-k ID、概率及 top-p support 已经随 rollout 传递，复用现有数据，不应重新用当前权重计算 sampler。`slime/utils/score_centering.py` 的 tail 模型为剩余 sampler mass 按 trainer 尾部分布分配。
- `actor.py` 的 reference 前向目前输出 sampled-token `ref_log_probs`；KL baseline 需要同一 support 上的 reference 概率，top-k 论文式完整尾部期望还需要 reference 尾部的信息。仅获取 head reference logprob 并忽略尾巴是新的近似，不能称作论文同等实现。精确尾部需要设计按 TP/CP 分片的 reference/trainer 联合归约或分块计算，评估中间数据成本；不得默认缓存全量 `[tokens, vocab]`。
- 现有 `--ref-update-interval` 是按 rollout 硬复制，不是 EMA。reference 前向当前 `use_rollout_top_p_replay=False`；支持 top-p 时应明确 Q/P 的归一化分布并测试，不得把 support 归一化 Q 和全词表 P 隐式混用。

## 执行步骤

1. 固定接口和参数：增加独立开关及 KL baseline 开关，复用或清晰映射 `kl_loss_coef`；启动时验证 REINFORCE、SC、reference、采样设置和不兼容组合。确保 `kl_coef=0`，避免 reward KL 与局部 KL 双重计入。确认采样 temperature 对 Q/P 的定义一致。
2. 优先实现无 baseline 的 centered local KL：使用现有 sampled reference logprob，构造 detached `A - λδ` 并用于 sampled score 与 score-centering correction；禁止原 KL loss 重复叠加。先验证梯度，再增加 baseline。该阶段不需要 reference 全词表信息。
3. 扩展 reference forward 与 batch 数据流，计算 baseline 所需概率或充分统计量；对 top-k head 和尾部共同建立与现有 sampler 近似一致的公式。按 TP 分片、CP 切片、pipeline microbatch 处理，并考虑内存和数据传输；可先用微小词表的全词表实现作为 oracle。考虑 Q 在训练 forward 中变化，而 reference forward 较早执行，不能把依赖当前 Q 的尾部期望过早固定。
4. 可选支持 top-p：对记录 support 分别定义 Q、P 的归一化及 KL、对齐 sampled token，并单独验证；记录其目标与论文 full-support 前提的区别。若暂不实现，参数校验明确拒绝。
5. 增加 EMA reference：明确 `P ← decay*P + (1-decay)*Q` 的更新频率以 optimizer step 计，初始化、低精度累积策略、分片模型、offload、reference 一致性和 checkpoint/restart 状态均需设计。不要将现有 rollout 级硬复制误称 EMA；若 train() 内有多个 optimizer step，必须在正确的 step 钩子更新，不能简单在 train_actor 末尾更新一次。
6. 完成参数说明、日志和训练样例。报告 reward 项、KL 项、baseline、KL 系数分布、sampler head mass、有效 token、梯度有限性；保留关闭状态的原有配置行为。

## 验收与实验

- 小词表枚举 autograd oracle：固定 B/Q/P，对每个 token 加权求期望，比较理论 centered gradient；检查符号、detach、batch mask、归一化。检查 Q=P 时 KL 项为零、常数 baseline 的期望梯度为零、λ=0 回归现有 SC、开关关闭旧行为不变。
- 验证 top-k 全词表极限、非零尾部、极小尾质量、top-p 支持集及温度口径；数值稳定、NaN、空 response、CP/TP 分片一致性。必要时用全词表 oracle 对尾部近似误差作定量测试。
- EMA 单测覆盖初始值、多次更新、参数精度、保存/恢复连续性和 optimizer step 频率；不支持的组合须 fail fast。
- 运行现有 `tests/test_score_centering.py` 及新增针对性测试，环境允许时跑 `tests/test_qwen2.5_0.5B_score_centering.py` 对应 GPU smoke，记录实际命令和结果。检查长序列显存、reference forward 时间与吞吐。
- 训练消融：SC only、SC + centered local KL（无 baseline）、再加 baseline、再加 EMA；固定任务/预算/采样，监控 reward、Pass@1、正常终止率、KL、长度、吞吐及多随机种子。论文每个配置只报告一次训练，不能把论文收益当成本仓库保证。

## 复杂度结论

只做无 baseline 的 centered local KL 是中等工作量；论文式 KL baseline 为中到偏高，难点是现有 reference forward 只有 sampled logprob，而 top-k 尾部基线需要 reference 与当前 Q 的联合信息和分布式计算。完整 EMA、恢复及优化器步级语义是更高工作量。具体时间取决于训练环境和可用 GPU；不能仅因已有 sampler top-k 就认为改几个参数即可。
