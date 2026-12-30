# CREMA / KL 中心化实现计划

调研基准：调研时的仓库 HEAD `d07f0eb`；论文 [CREMA](https://arxiv.org/pdf/2612.40955)，v1（2026-12-24）。本文保留原始实施计划，当前进度和检查点见下方记录。

## 完成情况一览（核对至 ea93241）

- [x] 默认关闭的无 baseline centered local KL 消融：固定 reference，sampled score 与 score-centering correction 使用相同的 detached 系数；参数校验拒绝尚不支持的组合。实现检查点为 `db899439562f63fb51003c9b823922f7451c9a09`。
- [x] 无 baseline 消融的参数说明、最小启动参数示例，以及 advantage、sampled log-ratio、缩放后项和 score coefficient 的掩码均值日志。日志阶段检查点为 `af5b2db7f601a3d5083d2acf5f3747f13ab062c8`。
- [x] CPU 回归：`tests/test_score_centering.py` 150 项通过；reference 口径和 sampler transport 测试 56 项通过。命令、临时依赖及先前失败见下方记录。
- [x] 单卡组件检查：已验证随机微型 GPT 的真实 Megatron 前向、生产 sampled-logprob 计算及 `TensorBackuper` 的 reference/actor 权重恢复。它没有覆盖完整 actor 调度、SGLang 或 optimizer 训练。
- [ ] 逐 prefix KL baseline：尚未实现 sampler top-k head 与尾部的完整期望、reference 数据流、TP/CP 联合计算和相应数学 oracle；不能用 sampled-token、序列或 batch 均值代替。
- [ ] EMA reference：尚未实现成功 optimizer step 级更新、初始化、累积精度、分片、offload、checkpoint 保存/恢复和更新后正确的 reference forward。
- [ ] 完整功能的参数、日志、训练样例和针对性测试：baseline/EMA 的配置与日志、系数分布、有效 token、训练样例及对应回归尚待补齐；现有示例仅覆盖无 baseline 消融。
- [ ] 端到端与效果验证：尚未验证真实 Megatron + SGLang 训练、新局部 KL 路径的多 GPU/CP 训练、吞吐和学习效果；单卡组件或合成梯度测试不能替代这些证据。
- [ ] local KL 的 top-p 支持：当前明确拒绝；若后续实现，必须先固定 Q/P 的归一化口径并补齐测试。此项按原计划为可选支持，明确拒绝本身已完成。

## 进度与回退检查点（2026-12-29）

- 实现检查点：`db899439562f63fb51003c9b823922f7451c9a09`（提交标题 `Add centered local KL ablation`）；此前基础版本为 `d07f0eb`。需要回退或对照时，使用此完整提交号定位已保存的代码、测试、文档和本计划。
- 已实现：默认关闭的 `--use-centered-local-kl` 无 baseline 消融，复用 `--kl-loss-coef`，将 detached 的 `A - λ(log Q(a)-log P(a))` 同时用于 sampled score 与 score-centering correction。按开关加载固定 reference；拒绝独立 KL loss、reward KL、TIS、routing replay、非零 entropy、非单位 temperature、top-p 截断和 reference 硬更新。
- CPU：WSL 环境 `/mnt/d/conda_envs/aii` 中，`tests/test_score_centering.py` 的 150 项分批通过：83 项通过后遇到缺少 `straw` 而停止；随后 118 项非磁盘相关用例通过，剩余 23 项磁盘相关用例使用临时目录中的 `straw-queue 0.1.8` 通过。之前通过的 9 项非磁盘分布式用例加上后两批覆盖全部 150 项。临时依赖位于 `/tmp/slime-centered-kl-test-deps`，并非 conda 环境持久安装。
- GPU：单张 RTX 5060 Laptop 8 GB；直接调用生产 policy loss 的合成数据 CUDA smoke 中，FP32/BF16、λ=0/0.37 的梯度均与独立 dense oracle 一致；合成线性模型使用固定 reference logprob 连续运行 4 次 Adam 更新，loss 与梯度有限。两次 GPU smoke 为临时脚本，非已提交的自动化测试。
- 尚未验证：真实 Megatron + SGLang 端到端训练、真实 reference forward 与 rollout 连接、新增局部 KL 路径的多 GPU/CP 训练、学习效果和吞吐。仓库现有 GPU smoke 要求两张 GPU，当前环境只有一张且缺少 Megatron、对应模型和数据；现有 smoke 也未启用新开关。
- 尚未实现：逐 prefix 的 KL baseline、EMA reference、局部 KL 的 top-p 支持。当前组件不能称为完整 CREMA；现有多随机种子收益实验是评估学习效果的建议，并非已确认的 PR 提交硬性要求。


## Progress update: local KL diagnostics

- This phase adds masked advantage and scaled sampled log-ratio metrics to the existing no-baseline ablation, with a masked-gradient test and usage documentation. It does not implement a vocabulary baseline or EMA.
- Verification: `OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /mnt/d/conda_envs/aii/bin/python -m pytest -q -p no:cacheprovider tests/test_score_centering.py -k centered_local_kl`: 16 passed, 134 deselected. An earlier run failed one new metric assertion by 9.1e-9 due to reduction order; an explicit 1e-7 absolute tolerance fixed it.
- Implementation checkpoint: `af5b2db7f601a3d5083d2acf5f3747f13ab062c8`. This subsequent documentation-only commit records the implementation hash; it does not change that checkpoint.
- Additional verification: `PYTHONPATH=/tmp/slime-crema-test-deps OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /mnt/d/conda_envs/aii/bin/python -m pytest -q -p no:cacheprovider tests/test_reference_top_p_replay.py tests/test_score_centering_transport.py`: 56 passed. The same test selection without PYTHONPATH had 38 passed, 18 failed due to missing straw. straw-queue 0.1.8 was installed with --no-deps into that temporary directory using PyPI after the configured mirror failed SSL; the conda environment was not modified.
- Full CPU regression: `PYTHONPATH=/tmp/slime-crema-test-deps OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /mnt/d/conda_envs/aii/bin/python -m pytest -q -p no:cacheprovider tests/test_score_centering.py` passed all 150 tests in 757.24 seconds. An earlier run without straw was interrupted after multiple failures while the complete run with the isolated dependency was started; it was not a completed test run.
- Single-GPU component verification: `PYTHONPATH=/tmp/slime-megatron-HXmrPH:/tmp/slime-crema-test-deps:/mnt/d/lc/slime OMP_NUM_THREADS=1 /mnt/d/conda_envs/aii/bin/python /tmp/slime-megatron-HXmrPH/single_gpu_forward.py` passed on a randomly initialized tiny GPT using Megatron commit ae76c60e6c35d913867d6dd7bad0f30b128b54e7 with both latest slime patches applied in /tmp. Real Megatron forward logits matched slime's production sampled-logprob function and dense log-softmax; TensorBackuper restored distinct ref/actor weights and their outputs. The initial script failed because model-parallel CUDA RNG was not initialized; adding model_parallel_cuda_manual_seed fixed it. Apex and Transformer Engine were unavailable and Megatron used fallback implementations. The temporary script and checkout are not committed and can be removed by the OS. This is not the actor's full reference scheduling, SGLang, optimizer training, or an efficacy experiment.
- Remaining: per-prefix head and tail baseline; optimizer-step EMA with per-step reference forward, sharded checkpoint/recovery and precision semantics; real Megatron/SGLang verification and learning-effect evaluation. Top-p remains rejected for local KL.
- Environment observed: one 8151 MiB GPU, CUDA available, Megatron absent in the specified environment; the existing Megatron/SGLang smoke requires two GPUs. No end-to-end or model-benefit claim is made.
- Next: implement and validate the joint Q/P tail data path and optimizer-step reference lifecycle; preserve the existing fixed-reference ablation until those paths are verified.

## 目标与边界

先在现有 Megatron score centering 路径上加入论文式局部 KL 中心化；默认关闭，保证已有行为不变。再独立实现 EMA 参考模型，最后才称为完整 CREMA。第一阶段优先 top-k、temperature=1、top_p=1，无 TIS、router replay、熵正则、reward KL；其他组合在数学定义和测试齐备前显式拒绝。固定 reference 的阶段是 CREMA 的局部 KL 组件，不是完整 CREMA。

## 数学契约

设 B 为生成时 sampler，Q 为当前训练策略，P 为参考策略，a 是实际 token。令 δ(a)=log Q(a|h)-log P(a|h)，b=E_B[δ]，s(a)=log Q(a|h)-E_B[log Q(·|h)]。在求梯度时 B、P、δ、b 和优势 A 均视为常数。每个 token 的 surrogate 梯度应等于

`- stopgrad(A - λ(δ(a)-b)) * grad(s(a))`。

实际实现可重用现有 score-centering correction，但要保证 KL 项同时作用于 sampled score 和 correction；现有单独 K2 loss 只得到未中心化梯度，不能直接沿用，也不能额外重复加一次 KL。baseline b 是每个 prefix 下的词表期望，不是 batch、序列或 sampled-token 平均。仅启用 centered KL 而不启用 b，是合理消融，但不是完整 Eq. (6)。

## 仓库现状和关键差距

- 初始调研时，`policy_loss_function` 的 correction 只乘 reward advantage；无 baseline 消融已改为使用同一 token 系数乘 sampled score 与 correction。`get_score_centering_terms` 仍提供 top-k 长尾近似和 score-centering 的 top-p replay。
- sampler top-k ID、概率及 top-p support 已经随 rollout 传递，复用现有数据，不应重新用当前权重计算 sampler。`slime/utils/score_centering.py` 的 tail 模型为剩余 sampler mass 按 trainer 尾部分布分配。
- `actor.py` 的 reference 前向目前输出 sampled-token `ref_log_probs`；KL baseline 需要同一 support 上的 reference 概率，top-k 论文式完整尾部期望还需要 reference 尾部的信息。仅获取 head reference logprob 并忽略尾巴是新的近似，不能称作论文同等实现。精确尾部需要设计按 TP/CP 分片的 reference/trainer 联合归约或分块计算，评估中间数据成本；不得默认缓存全量 `[tokens, vocab]`。
- 现有 `--ref-update-interval` 是按 rollout 硬复制，不是 EMA。reference 前向当前 `use_rollout_top_p_replay=False`；支持 top-p 时应明确 Q/P 的归一化分布并测试，不得把 support 归一化 Q 和全词表 P 隐式混用。

## 执行步骤

1. **部分完成：固定接口和参数**：增加独立开关及 KL baseline 开关，复用或清晰映射 `kl_loss_coef`；启动时验证 REINFORCE、SC、reference、采样设置和不兼容组合。确保 `kl_coef=0`，避免 reward KL 与局部 KL 双重计入。确认采样 temperature 对 Q/P 的定义一致。
2. **已完成：无 baseline 的 centered local KL**：使用现有 sampled reference logprob，构造 detached `A - λδ` 并用于 sampled score 与 score-centering correction；禁止原 KL loss 重复叠加。先验证梯度，再增加 baseline。该阶段不需要 reference 全词表信息。
3. **未完成：扩展 reference forward 与 batch 数据流**，计算 baseline 所需概率或充分统计量；对 top-k head 和尾部共同建立与现有 sampler 近似一致的公式。按 TP 分片、CP 切片、pipeline microbatch 处理，并考虑内存和数据传输；可先用微小词表的全词表实现作为 oracle。考虑 Q 在训练 forward 中变化，而 reference forward 较早执行，不能把依赖当前 Q 的尾部期望过早固定。
4. **已拒绝，支持未实现：可选 top-p**：对记录 support 分别定义 Q、P 的归一化及 KL、对齐 sampled token，并单独验证；记录其目标与论文 full-support 前提的区别。若暂不实现，参数校验明确拒绝。
5. **未完成：EMA reference**：明确 `P ← decay*P + (1-decay)*Q` 的更新频率以 optimizer step 计，初始化、低精度累积策略、分片模型、offload、reference 一致性和 checkpoint/restart 状态均需设计。不要将现有 rollout 级硬复制误称 EMA；若 train() 内有多个 optimizer step，必须在正确的 step 钩子更新，不能简单在 train_actor 末尾更新一次。
6. **部分完成：参数说明、日志和训练样例**。报告 reward 项、KL 项、baseline、KL 系数分布、sampler head mass、有效 token、梯度有限性；保留关闭状态的原有配置行为。

## 验收与实验

- 小词表枚举 autograd oracle：固定 B/Q/P，对每个 token 加权求期望，比较理论 centered gradient；检查符号、detach、batch mask、归一化。检查 Q=P 时 KL 项为零、常数 baseline 的期望梯度为零、λ=0 回归现有 SC、开关关闭旧行为不变。
- 验证 top-k 全词表极限、非零尾部、极小尾质量、top-p 支持集及温度口径；数值稳定、NaN、空 response、CP/TP 分片一致性。必要时用全词表 oracle 对尾部近似误差作定量测试。
- EMA 单测覆盖初始值、多次更新、参数精度、保存/恢复连续性和 optimizer step 频率；不支持的组合须 fail fast。
- 运行现有 `tests/test_score_centering.py` 及新增针对性测试，环境允许时跑 `tests/test_qwen2.5_0.5B_score_centering.py` 对应 GPU smoke，记录实际命令和结果。检查长序列显存、reference forward 时间与吞吐。
- 训练消融：SC only、SC + centered local KL（无 baseline）、再加 baseline、再加 EMA；固定任务/预算/采样，监控 reward、Pass@1、正常终止率、KL、长度、吞吐及多随机种子。论文每个配置只报告一次训练，不能把论文收益当成本仓库保证。

## 复杂度结论

只做无 baseline 的 centered local KL 是中等工作量；论文式 KL baseline 为中到偏高，难点是现有 reference forward 只有 sampled logprob，而 top-k 尾部基线需要 reference 与当前 Q 的联合信息和分布式计算。完整 EMA、恢复及优化器步级语义是更高工作量。具体时间取决于训练环境和可用 GPU；不能仅因已有 sampler top-k 就认为改几个参数即可。
