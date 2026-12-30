# GCU (燧原) 支持

slime 内置 `gcu` 加速器后端, 用于燧原 GCU 设备。GCU 运行时 (`torch_gcu`) 把设备挂在
`torch.cuda` 命名空间下, 因此设备字符串 (`cuda:0`, ...) 与 Megatron / SGLang 的代码路径
与 CUDA 后端共用。

## 环境要求

* 带 GCU 后端的 PyTorch 运行时, 即 `torch` 加上厂商发行包中配套的 `torch_gcu` wheel。
* ECCL 集合通信库, 随 GCU 运行时一起安装。
* 支持 GCU 的 Megatron-LM / TransformerEngine 训练栈 (按厂商 migration 说明安装, slime 侧无需打补丁)。

## 环境变量

GCU 软件栈通过环境变量激活。启动训练前设置; 这些属于设备运行时, 不属于 slime。

| 变量 | 取值 | 不设置时的后果 |
| --- | --- | --- |
| `ENFLAME_ENABLE_AUTO_MIGRATION` | `1` | 厂商对 Megatron / TransformerEngine 的适配层不加载, `import megatron.core` 失败 |
| `ENFLAME_MIGRATION_ENABLE_SGLANG` | `1` | SGLang 的 GCU 适配不加载, rollout 起不来 |
| `ENFLAME_MIGRATION_ENABLE_SGLANG_PATCHES` | `1` | SGLang 补丁不生效 |
| `ENFLAME_MIGRATION_SGLANG_OVERLAY` | SGLang overlay 的路径 | overlay 适配层不加载 |
| `TORCHGCU_INDUCTOR_ENABLE` | `1` | Megatron 的 `jit_fuser` (`torch.compile`) 在第一个 `bias_dropout_add` 处报 `InductorError: AssertionError: Device gcu not supported` |
| `ECCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` | 节点的 RDMA / 主机网口 | 进程组建不起来 |
| `TORCHINDUCTOR_COMPILE_THREADS` | `1` | inductor 默认在 fork 子进程里编译 Triton kernel, GCU 运行时不支持 (`Cannot re-initialize GCU in forked subprocess`) |
| `SGLANG_IS_FLASHINFER_AVAILABLE` | `false` | SGLang 在 GCU 上会去探测 CUDA-only 的 `flashinfer` 包 |

## 后端选择

```bash
export SLIME_ACCELERATOR=gcu
```

该环境变量可省略: `torch_gcu` 可导入且能看到 GCU 设备时会自动选中。

选中后 `slime.utils.accelerator.get_accelerator()` 返回 `GCUAccelerator`:

```python
from slime.utils import accelerator

accelerator.get_accelerator().name                 # "gcu"
accelerator.device_type()                          # "cuda"
accelerator.process_group_backend()                # "eccl"
accelerator.weight_update_backend()                # "eccl"
```

## 与 CUDA 后端的差异

* 集合通信走 ECCL 而不是 NCCL, 包括 colocate 下 actor→rollout 的权重更新进程组。
* 无 NVML, `nvml_affinity` 关闭。
* CUDA 专属的可选算子由 GCU 栈不提供, `supports(...)` 返回 `False`:
  `triton_kernels`、`sglang_fp8_utils`、`cuda_int4_extension`、`strict_fp32_logits`。
* 参数直接在设备上初始化 (`requires_cpu_initialization` 为 `False`)。

## 模型与数据

与 CUDA / AMD 教程使用同一份模型与数据集:

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir /root/Qwen3-4B-Instruct-2507
hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/dapo-math-17k
```

## 权重转换

除后端之外不需要改 slime: 模型定义、并行切分、权重转换都与 CUDA 侧相同,
因为 GCU 版 TransformerEngine 保留了 Megatron TE spec 使用的融合参数名。

```bash
cd /root/slime
source scripts/models/qwen3-4B-Instruct-2507.sh
PYTHONPATH=/root/Megatron-LM python tools/convert_hf_to_torch_dist.py \
   "${MODEL_ARGS[@]}" \
   --hf-checkpoint /root/Qwen3-4B-Instruct-2507 \
   --save /root/Qwen3-4B-Instruct-2507_torch_dist
```

## 训练

`scripts/run-qwen3-4B-gcu.sh` 对应 AMD 的 `scripts/run-qwen3-4B-amd.sh`:
脚本内已带上表的环境变量与 GCU 相关参数 (`--sglang-attention-backend torch_native`、
`--sglang-disable-cuda-graph`、`--no-offload-train`)。

```bash
cd /root/slime
SLIME_DIR=/root MODEL_DIR=/root DATA_DIR=/root \
  bash scripts/run-qwen3-4B-gcu.sh
```

若从 `scripts/run-qwen3-4B.sh` 改起, 需注意 CUDA 的注意力后端在 GCU 上不可用,
要换成 `--sglang-attention-backend torch_native`。

## 状态

已在 8× 燧原 L600 上用 Qwen3-4B-Instruct-2507 与 GRPO 示例 (`dapo-math-17k`) 验证:
SGLang rollout、ECCL 上的 colocate 权重更新、Megatron 训练步在同一次运行中跑通,
且与 H20 上运行的是同一份 slime 代码。
