"""CPU regression tests for math rollot-buffer generator"""

from types import SimpleNamespace
from unittest.mock import patch
import pytest

# The CPU job does not install the Openai sdk. Vailidation needs neither the inference nor the math reward stack.
with patch.dict(
    "sys.modules",
    {
        "openai": SimpleNamespace(OpenAI=None),
        "slime.rollout.rm_hub": SimpleNamespace(get_deepscaler_rule_based_reward=None),
    },
):
    from slime_plugins.rollout_buffer.generator.base_generator import is_valid_group


NUM_GPUS = 0


@pytest.mark.unit
@pytest.mark.parametrize("with_instance_id", [False, True], ids=["list", "tuple"])
@pytest.mark.parametrize(
    ("contents", "min_size", "expected"),
    [
        pytest.param(["1", "2", "3", None], 3, True, id="none-enough-valid"),
        pytest.param(["1", "2", "3", None], 4, False, id="none-below-threshold"),
        pytest.param(["1", None, "2", "3"], 3, True, id="count-after-none"),
        pytest.param(["1", "2", "3", ""], 4, False, id="empty"),
        pytest.param(["1", "2", "3", " \t\n"], 4, False, id="whitespace"),
        pytest.param(["1", "2", "3", " 4 "], 4, True, id="nonempty"),
    ],
)
def test_is_valid_group_counts_only_nonempty_responses(contents, min_size, expected, with_instance_id):
    items = [{"messages": [{"role": "assistant", "content": content}]} for content in contents]
    group = ("q1", items) if with_instance_id else items
    assert is_valid_group(group, min_valid_group_size=min_size) is expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
