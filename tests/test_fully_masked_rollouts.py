"""CPU regression for REINFORCE++ returns with fully masked responses."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from slime.utils.ppo_utils import get_reinforce_plus_plus_returns

NUM_GPUS = 0


class TestFullyMaskedReinforceReturns(unittest.TestCase):
    def test_reinforce_plus_plus_returns(self):
        core = SimpleNamespace(mpu=SimpleNamespace(get_context_parallel_world_size=lambda: 1))
        with patch.dict(sys.modules, {"megatron": SimpleNamespace(core=core), "megatron.core": core}):
            valid = get_reinforce_plus_plus_returns(
                torch.tensor([1.0]), [torch.zeros(3)], [torch.ones(3)], [3], [5], kl_coef=0.0, gamma=1.0
            )
            for filtered_reward, filtered_kl, kl_coef in [(0.0, 0.0, 0.0), (7.0, 3.0, 0.1)]:
                with self.subTest(filtered_reward=filtered_reward):
                    returns = get_reinforce_plus_plus_returns(
                        torch.tensor([1.0, filtered_reward]),
                        [torch.zeros(3), torch.full((2,), filtered_kl)],
                        [torch.ones(3), torch.zeros(2)],
                        [3, 2],
                        [5, 4],
                        kl_coef=kl_coef,
                        gamma=1.0,
                    )
                    torch.testing.assert_close(returns, [valid[0], torch.zeros(2)])
