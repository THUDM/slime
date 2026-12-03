import pytest

from slime.utils.mask_utils import MultiTurnLossMaskGenerator

NUM_GPUS = 0

BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
USER = "<｜User｜>"
ASSISTANT = "<｜Assistant｜>"


class FakeDistillQwenTokenizer:
    """Char-level stand-in for the DeepSeek-R1-Distill-Qwen chat template.

    Special tokens are single ids so the test can check that EOS is a real token.
    The generation prompt is `<｜Assistant｜><think>\\n`.
    """

    specials = [BOS, EOS, USER, ASSISTANT]
    eos_token_id = 1_000_001

    def _encode(self, text):
        ids = []
        i = 0
        while i < len(text):
            for index, special in enumerate(self.specials):
                if text.startswith(special, i):
                    ids.append(1_000_000 + index)
                    i += len(special)
                    break
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self._encode(text)}

    def decode(self, token_ids):
        return "".join(
            self.specials[token_id - 1_000_000] if token_id >= 1_000_000 else chr(token_id) for token_id in token_ids
        )

    def apply_chat_template(self, messages, tokenize=True, tools=None, add_generation_prompt=False, **kwargs):
        rendered = BOS
        for message in messages:
            if message["role"] == "system":
                rendered += message["content"]
            elif message["role"] == "user":
                rendered += USER + message["content"]
            elif message["role"] == "assistant":
                content = message["content"].split("</think>")[-1]
                rendered += ASSISTANT + content + EOS
        if add_generation_prompt:
            rendered += ASSISTANT + "<think>\n"
        return self._encode(rendered) if tokenize else rendered


@pytest.fixture
def generator():
    return MultiTurnLossMaskGenerator(FakeDistillQwenTokenizer(), tokenizer_type="distill_qwen")


def _trained_and_prompt(generator, messages):
    token_ids, loss_mask = generator.get_loss_mask(messages)
    assert len(token_ids) == len(loss_mask)
    prompt = generator.tokenizer.decode([t for t, m in zip(token_ids, loss_mask, strict=True) if m == 0])
    return generator.get_text_from_loss_mask(token_ids, loss_mask), prompt, token_ids


def test_system_message_keeps_user_prompt(generator):
    messages = [
        {"role": "system", "content": "You are a tutor."},
        {"role": "user", "content": "What is 2+3?"},
        {"role": "assistant", "content": "<think>\nadd\n</think>\n\nThe answer is 5."},
    ]
    trained, prompt, _ = _trained_and_prompt(generator, messages)
    assert prompt == BOS + "You are a tutor." + USER + "What is 2+3?" + ASSISTANT + "<think>\n"
    assert trained == ["add\n</think>\n\nThe answer is 5." + EOS]


def test_multi_turn_history_is_kept_in_prompt(generator):
    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "<think>\nr1\n</think>\n\na1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "<think>\nr2\n</think>\n\na2"},
    ]
    trained, prompt, _ = _trained_and_prompt(generator, messages)
    assert prompt == BOS + USER + "q1" + ASSISTANT + "\n\na1" + EOS + USER + "q2" + ASSISTANT + "<think>\n"
    assert trained == ["r2\n</think>\n\na2" + EOS]


def test_response_ends_with_trained_eos_token(generator):
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    trained, prompt, token_ids = _trained_and_prompt(generator, messages)
    assert prompt == BOS + USER + "hi" + ASSISTANT + "<think>\n"
    assert trained == ["hello" + EOS]
    assert token_ids[-1] == FakeDistillQwenTokenizer.eos_token_id


def test_step_loss_mask_zero_masks_everything(generator):
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello", "step_loss_mask": 0}]
    _, loss_mask = generator.get_loss_mask(messages)
    assert not any(loss_mask)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
