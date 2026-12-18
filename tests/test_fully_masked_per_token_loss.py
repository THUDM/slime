"""CPU regressions for per-token loss with an all-zero loss mask."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

NUM_GPUS = 0
ROOT = Path(__file__).resolve().parents[1]


def _load_function(path, name, **namespace):
    # Load the training functions without importing the GPU training stack.
    path = ROOT / path
    tree = ast.parse(path.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    annotations = ast.parse("from __future__ import annotations").body[0]
    ast.fix_missing_locations(annotations)
    exec(compile(ast.Module(body=[annotations, function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


class TestFullyMaskedPerTokenLoss(unittest.TestCase):
    def test_per_token_loss_and_metrics(self):
        mpu = SimpleNamespace(get_context_parallel_world_size=lambda: 1)

        def policy_loss(args, batch, logits, reduce_tokens):
            loss = reduce_tokens(logits)
            return loss, {"loss": loss}

        reduce_tokens = _load_function(
            "slime/backends/megatron_utils/cp_utils.py", "get_sum_of_sample_mean", torch=torch, mpu=mpu
        )
        loss_function = _load_function(
            "slime/backends/megatron_utils/loss.py",
            "loss_function",
            torch=torch,
            mpu=mpu,
            get_sum_of_sample_mean=reduce_tokens,
            policy_loss_function=policy_loss,
        )
        args = SimpleNamespace(
            loss_type="policy_loss", calculate_per_token_loss=True, recompute_loss_function=False, allgather_cp=False
        )

        def run(masks, values):
            lengths = [mask.numel() for mask in masks]
            batch = {
                "loss_masks": masks,
                "response_lengths": lengths,
                "total_lengths": [length + 2 for length in lengths],
                "rollout_mask_sums": [mask.sum() for mask in masks],
            }
            return loss_function(args, batch, 1, len(masks), torch.tensor(values))

        reduce_metrics = _load_function(
            "slime/observability/train_metric_utils.py",
            "reduce_train_step_metrics",
            dist=SimpleNamespace(all_reduce=lambda values, *, group: None),
        )

        def metric(*reports):
            return reduce_metrics(
                list(reports),
                calculate_per_token_loss=True,
                step_global_batch_size=2,
                cp_size=1,
                dp_with_cp_group=None,
            )["loss"]

        valid, masked = torch.ones(2), torch.zeros(3)
        loss_a, count_a, report_a = run([valid], [2.0, 4.0])
        loss_ab, count_ab, report_ab = run([valid, masked], [2.0, 4.0, 9.0, 9.0, 9.0])
        loss_b, count_b, report_b = run([masked], [9.0, 9.0, 9.0])

        self.assertEqual(count_a.item(), 2)
        with self.subTest("mixed microbatch"):
            self.assertEqual(metric(report_ab), metric(report_a))
            self.assertEqual(count_ab.item(), 2)
            torch.testing.assert_close(loss_ab / count_ab, loss_a / count_a)
        with self.subTest("separate microbatches"):
            self.assertEqual(metric(report_a, report_b), 3.0)
        with self.subTest("fully masked step"):
            self.assertEqual(loss_b.item(), 0)
            self.assertEqual(metric(report_b), 0.0)
            self.assertEqual(count_b.item(), 0)
