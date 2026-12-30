"""Search-R1 scores the full prompt and response, including the answer example in the prompt."""

from pathlib import Path

import pytest

NUM_GPUS = 0

PROMPT = "<|im_start|>user\nUse <answer>...</answer>.<|im_end|>\n<|im_start|>assistant\n"
GOLD = {"target": ["Paris"]}


@pytest.fixture
def score(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "search-r1"))
    from qa_em_format import compute_score_em

    return compute_score_em


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("<think>check</think><answer>Paris</answer>", 1.0),
        ("<think>check</think><answer>London</answer>", 0.2),
        ("<answer>Paris</answer>", 0.8),
        ("<answer>London</answer>", 0.0),
    ],
)
def test_search_r1_format_reward(score, response, expected):
    assert score(PROMPT + response, GOLD, format_score=0.2) == pytest.approx(expected)


def test_search_r1_explicit_structure_score_takes_precedence(score):
    text = PROMPT + "<think>check</think><answer>London</answer>"
    assert score(text, GOLD) == 0.0
    assert score(text, GOLD, structure_format_score=0.4) == 0.4
    assert score(text, GOLD, format_score=0.2, structure_format_score=0.0) == 0.0


def test_search_r1_format_and_retrieval_rewards_add_up(score):
    text = PROMPT + (
        "<think>check</think><search>capital</search><information>Paris</information>"
        "<think>answer</think><answer>London</answer>"
    )
    assert score(text, GOLD, format_score=0.25, retrieval_score=0.1) == pytest.approx(0.35)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
