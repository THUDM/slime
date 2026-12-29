# Reproducibility

Reproducibility is a bedrock of scientific progress. By combining the [deterministic inference](https://lmsys.org/blog/2025-09-22-sglang-deterministic/) of SGLang and the deterministic mode of Megatron-LM, slime supports bitwise experiment reproduction.

To enable deterministic training, you need to first uninstall the flash attention 3 in the docker with `pip uninstall flash_attn_3 -y` and set:
```bash
  # sglang config
  --sglang-enable-deterministic-inference
  --sglang-attention-backend flashinfer

  # megatron config
  --deterministic-mode
```

> 在 **H100** 上用 SGLang 0.5.21 和 FlashInfer 0.6.18 运行 **Qwen2.5-1.5B-Instruct** 时，请将上面包含 `flashinfer` 的一行替换为 `--sglang-attention-backend fa3`，并保留两个确定性选项。
> 据 [#2609](https://github.com/THUDM/slime/issues/2609) 的测试结果，FlashInfer 在预填充时可能将部分有效行的注意力输出置零，导致 rollout 的对数概率出现偏差，但程序不会报错。
> SGLang 的 `fa3` 后端使用 `sgl_kernel.flash_attn`，所以请按上面的步骤卸载 `flash_attn_3`。

And set the following environment variables:

```bash
     "env_vars": {
        ...,
        "NCCL_ALGO": "Ring",
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8"
     }
```

GSM8K 样例使用 Qwen3-4B-Instruct-2507，启用 deterministic、CP=4 和 128K 回复上限。

For data and checkpoint preparation, please run:

```bash
# download
hf download --repo-type dataset zhuzilin/gsm8k --local-dir /root/gsm8k
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir /root/Qwen3-4B-Instruct-2507

# convert ckpt
cd slime/
source scripts/models/qwen3-4B-Instruct-2507.sh
PYTHONPATH=/root/Megatron-LM/ python \
   tools/convert_hf_to_torch_dist.py \
   ${MODEL_ARGS[@]} \
   --hf-checkpoint /root/Qwen3-4B-Instruct-2507 \
   --save /root/Qwen3-4B-Instruct-2507_torch_dist/
```

And to run training,

```bash
bash scripts/run-qwen3-4B-reproducibility.sh
```

For screen shots of the wandb, please refer to [pull#370](https://github.com/THUDM/slime/pull/370).

## Train/rollout log-prob alignment (GLM-5)

Beyond single-side bitwise reproduction, slime can align the training log-probs with the rollout (inference) log-probs. This is currently supported only for the **GLM-5 structure** (MLA + DSA sparse attention), and requires the deterministic SGLang / batch-invariant DeepGEMM / DeepEP build plus the `megatron-sglang-aligned.patch` Megatron.

Supported in this path:

- DSA sparse attention (`flashmla_sparse` prefill/decode), including deterministic NSA RadixCache/prefix cache;
- DeepGEMM batch-invariant block-FP8 forward for dense and grouped-MoE layers (with BF16 backward);
- fp32 MoE router (the LM head stays bf16 on both train and rollout — matching precision, not fp32, is what aligns);
- SGLang rollout 使用 DeepEP low-latency，Megatron 训练使用 DeepEP normal。
  第二次小 payload normal dispatch 保留每个 top-k route，token owner 按
  slot 顺序做 FP32 加权归约；这条对齐路径不支持普通 Megatron all-to-all；
- 支持 bf16 或 FP8-E4M3 KV cache。`flashmla_sparse` 路径把 KV 以 FP8
  packed 格式保存，只 gather 并反量化被选中的 page，再交给 BF16 sparse
  kernel。维护的 gate 默认使用 FP8-E4M3，不使用 rollout routing replay
  (R3)，因此包括 router 和 experts 在内的主模型参数都会执行 backward；
  辅助 DSA indexer 通过 `--freeze-indexer` 始终保持冻结。

回归 gate 是 `tests/test_glm52_6layer_deterministic_e2e.py`（6-layer GLM-5.2，
单机 EP8）：它执行真实的 Megatron→SGLang online-weight-update rollout，
训练全部主模型参数，并断言 `train_rollout_logprob_abs_diff < 1e-6`（已验证的
DeepEP 对齐参考结果为 `x e-7` 量级）。

另有一个较短的 EP8 gate `tests/test_glm52_layerwise_zero_e2e.py`，会同时
记录训推两侧 decoder layer 0–5 的可见输出，并要求所有匹配 hidden-state
元素的绝对误差严格等于 0。
