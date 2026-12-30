"""CPU checks for skipping score-centering / top-p loading on non-last PP stages."""

import ast
from argparse import Namespace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import _cp_dist_helpers  # noqa: F401
import pytest
import torch
from straw import SharedFilesystemStore
from straw.tensor import TensorRef

from slime.backends.megatron_utils.loss import ROLLOUT_TOP_P_TOKEN_KEYS, get_rollout_top_p_logprob_kwargs
from slime.data.codec import CODECS, SampleCodec
from slime.data.transport import TrainBatchRef, unpack_rollout_payload
from slime.utils.data import process_rollout_data

NUM_GPUS = 0

SC_KEYS = (
    "rollout_topk_token_ids",
    "rollout_topk_log_probs",
    "rollout_top_p_token_ids",
    "rollout_top_p_token_offsets",
    "rollout_top_p_log_probs",
)


def _load_actor_get_rollout_data(namespace):
    source = Path(__file__).resolve().parents[1] / "slime/backends/megatron_utils/actor.py"
    tree = ast.parse(source.read_text())
    const_nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_LAST_PP_STAGE_ONLY_ROLLOUT_KEYS" for t in node.targets)
    ]
    actor = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MegatronTrainRayActor")
    method = next(
        node for node in actor.body if isinstance(node, ast.FunctionDef) and node.name == "_get_rollout_data"
    )
    isolated = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *const_nodes,
            method,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(isolated), "actor.py", "exec"), namespace)
    return namespace["_get_rollout_data"]


def _load_model_forward_only(namespace):
    source = Path(__file__).resolve().parents[1] / "slime/backends/megatron_utils/model.py"
    tree = ast.parse(source.read_text())
    funcs = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in ("_with_rollout_top_p_token_keys", "forward_only")
    }
    isolated = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            funcs["_with_rollout_top_p_token_keys"],
            funcs["forward_only"],
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(isolated), "model.py", "exec"), namespace)
    return namespace["forward_only"]


def _publish_train_batch_ref(tmp_path):
    payload = {
        "tokens": [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])],
        "loss_masks": [torch.tensor([1, 1]), torch.tensor([1, 1])],
        "total_lengths": [3, 3],
        "response_lengths": [2, 2],
        "rollout_topk_token_ids": [torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)] * 2,
        "rollout_topk_log_probs": [torch.tensor([[-0.1, -0.2], [-0.3, -0.4]], dtype=torch.float32)] * 2,
        "rollout_top_p_token_ids": [torch.tensor([1, 2, 3], dtype=torch.int32)] * 2,
        "rollout_top_p_token_offsets": [torch.tensor([0, 2, 3], dtype=torch.int32)] * 2,
        "rollout_top_p_log_probs": [torch.tensor([-0.1, -0.2, -0.3], dtype=torch.float32)] * 2,
    }
    with SharedFilesystemStore(tmp_path / "straw", "pp-sc-test", codecs=CODECS) as store:
        manifest = SampleCodec(store).publish(payload, submission_id="batch-0")
    selection = {k: [0] if k != "total_lengths" else None for k in payload}
    return TrainBatchRef(
        manifest=manifest,
        root=str(tmp_path / "straw"),
        batch_id="b0",
        rank=0,
        plan_digest="digest-0",
        selection=selection,
        schedule={"partition": [0]},
    )


def test_train_batch_ref_exclude_keys_skips_disk_reads(tmp_path, monkeypatch):
    ref = _publish_train_batch_ref(tmp_path)

    full = unpack_rollout_payload(ref)
    for key in SC_KEYS:
        assert key in full

    original_load = TensorRef.load
    loaded_shapes = []

    def tracking_load(self, *args, **kwargs):
        loaded_shapes.append(self.shape)
        return original_load(self, *args, **kwargs)

    monkeypatch.setattr(TensorRef, "load", tracking_load)

    filtered = unpack_rollout_payload(ref, exclude_keys=frozenset(SC_KEYS))
    for key in SC_KEYS:
        assert key not in filtered
    assert "tokens" in filtered
    assert "loss_masks" in filtered
    # Only tokens (3,) and loss_masks (2,) should be loaded from disk — none of the 5 SC tensors.
    assert loaded_shapes == [(3,), (2,)]


def test_process_rollout_data_excludes_keys_for_dict_and_ref(tmp_path, monkeypatch):
    import slime.utils.data as data_mod

    monkeypatch.setattr(data_mod.ray, "get", lambda x: x)

    raw_dict = {
        "tokens": [torch.tensor([1, 2, 3])],
        "loss_masks": [torch.tensor([1, 1])],
        "total_lengths": [3],
        "response_lengths": [2],
        "partition": [0],
        "rollout_topk_token_ids": [torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)],
        "rollout_topk_log_probs": [torch.tensor([[-0.1, -0.2], [-0.3, -0.4]], dtype=torch.float32)],
        "rollout_top_p_token_ids": [torch.tensor([1, 2], dtype=torch.int32)],
        "rollout_top_p_token_offsets": [torch.tensor([0, 1, 2], dtype=torch.int32)],
        "rollout_top_p_log_probs": [torch.tensor([-0.1, -0.2], dtype=torch.float32)],
    }
    box = SimpleNamespace(inner=raw_dict)
    out = process_rollout_data([box], dp_rank=0, dp_size=1, exclude_keys=frozenset(SC_KEYS))
    for key in SC_KEYS:
        assert key not in out
    assert out["total_lengths"] == [3]

    ref = _publish_train_batch_ref(tmp_path)
    out_ref = process_rollout_data([SimpleNamespace(inner=ref)], dp_rank=0, dp_size=1, exclude_keys=frozenset(SC_KEYS))
    for key in SC_KEYS:
        assert key not in out_ref
    assert out_ref["total_lengths"] == [3]


@pytest.mark.parametrize("is_last_pp_stage", [False, True])
def test_actor_get_rollout_data_gates_score_centering_on_last_pp_stage(tmp_path, monkeypatch, is_last_pp_stage):
    import slime.utils.data as data_mod

    monkeypatch.setattr(data_mod.ray, "get", lambda x: x)
    ref = _publish_train_batch_ref(tmp_path)

    slice_calls = []
    ignore_virtual_flags = []

    def fake_is_last_stage(*, ignore_virtual=False):
        ignore_virtual_flags.append(ignore_virtual)
        return is_last_pp_stage

    def fake_slice(value, total, response):
        slice_calls.append((value.shape, total, response))
        return value

    fake_mpu = SimpleNamespace(
        is_pipeline_last_stage=fake_is_last_stage,
        get_data_parallel_rank=lambda with_context_parallel=False: 0,
        get_data_parallel_world_size=lambda with_context_parallel=False: 1,
    )
    namespace = {
        "mpu": fake_mpu,
        "process_rollout_data": process_rollout_data,
        "accelerator": SimpleNamespace(current_device=lambda: torch.device("cpu")),
        "torch": torch,
        "TensorRef": TensorRef,
        "slice_log_prob_with_cp": fake_slice,
    }
    get_rollout_data = _load_actor_get_rollout_data(namespace)
    actor = SimpleNamespace(args=Namespace(allgather_cp=False))

    result = get_rollout_data(actor, [SimpleNamespace(inner=ref)])

    assert ignore_virtual_flags == [True]
    if is_last_pp_stage:
        for key in SC_KEYS:
            assert key in result
        assert len(slice_calls) == 2
    else:
        for key in SC_KEYS:
            assert key not in result
        assert slice_calls == []


@pytest.mark.parametrize("is_last_pp_stage", [False, True])
def test_forward_only_gates_top_p_replay_keys_on_last_pp_stage(is_last_pp_stage):
    requested_keys = []
    captured_post_kwargs = []

    def fake_get_batch(_iter, keys, _pad, _allgather_cp):
        requested_keys.append(list(keys))
        batch = {
            "unconcat_tokens": [torch.tensor([1, 2])],
            "tokens": torch.tensor([[1, 2]]),
            "packed_seq_params": None,
            "total_lengths": [2],
            "response_lengths": [1],
            "full_loss_masks": torch.tensor([[1, 1]]),
            "multimodal_train_inputs": None,
        }
        if is_last_pp_stage:
            batch["rollout_top_p_token_ids"] = [torch.tensor([1, 2], dtype=torch.int32)]
            batch["rollout_top_p_token_offsets"] = [torch.tensor([0, 2], dtype=torch.int32)]
        return batch

    def fake_fwd_bwd(*, forward_step_func, data_iterator, model, num_microbatches, **_kw):
        _out, post_fn = forward_step_func(data_iterator[0], model[0])
        captured_post_kwargs.append(dict(post_fn.keywords))
        return [{"log_probs": [torch.zeros(1)]}] if is_last_pp_stage else []

    class DummyModel:
        def eval(self):
            pass

        def train(self):
            pass

        def __call__(self, **_kw):
            return torch.zeros(1)

    class DummyIter:
        def reset(self):
            pass

    fake_mpu = SimpleNamespace(
        is_pipeline_last_stage=lambda ignore_virtual=False: is_last_pp_stage,
        get_data_parallel_rank=lambda: 0,
        get_tensor_model_parallel_rank=lambda: 0,
        get_context_parallel_rank=lambda: 0,
        get_pipeline_model_parallel_rank=lambda: 1 if is_last_pp_stage else 0,
    )
    namespace = {
        "mpu": fake_mpu,
        "partial": partial,
        "ROLLOUT_TOP_P_TOKEN_KEYS": ROLLOUT_TOP_P_TOKEN_KEYS,
        "get_rollout_top_p_logprob_kwargs": get_rollout_top_p_logprob_kwargs,
        "get_model_config": lambda _m: SimpleNamespace(timers=None),
        "get_batch": fake_get_batch,
        "get_forward_backward_func": lambda: fake_fwd_bwd,
        "tqdm": lambda **_kw: SimpleNamespace(close=lambda: None, update=lambda _n=1: None),
        "_disable_tqdm_for_non_main_rank": lambda: True,
        "_wrap_forward_step_with_microbatch_pbar": lambda fn, _pbar: fn,
        "get_megatron_data_iterator": lambda it: it,
        "is_megatron_main_rank": lambda: False,
        "torch": torch,
    }
    forward_only = _load_model_forward_only(namespace)
    args = Namespace(
        rollout_top_p=0.9,
        data_pad_size_multiplier=1,
        allgather_cp=False,
        use_rollout_entropy=False,
        use_dynamic_batch_size=False,
        custom_megatron_before_log_prob_hook_path=None,
        seq_length=4,
        micro_batch_size=1,
        global_batch_size=1,
        pipeline_model_parallel_size=2,
        virtual_pipeline_model_parallel_size=None,
    )

    forward_only(
        lambda *_a, **_kw: (None, {}),
        args,
        [DummyModel()],
        [DummyIter()],
        [1],
        use_rollout_top_p_replay=True,
    )

    if is_last_pp_stage:
        assert "rollout_top_p_token_ids" in requested_keys[0]
        assert "rollout_top_p_token_offsets" in requested_keys[0]
        assert "top_p_token_ids" in captured_post_kwargs[0]
        assert "top_p_token_offsets" in captured_post_kwargs[0]
    else:
        assert "rollout_top_p_token_ids" not in requested_keys[0]
        assert "rollout_top_p_token_offsets" not in requested_keys[0]
        assert "top_p_token_ids" not in captured_post_kwargs[0]
        assert "top_p_token_offsets" not in captured_post_kwargs[0]
