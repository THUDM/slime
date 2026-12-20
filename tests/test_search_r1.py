import asyncio
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

from slime.utils.types import Sample

NUM_GPUS = 0


def test_search_r1_reuses_exact_rollout_tokens_after_search(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "examples" / "search-r1" / "generate_with_search.py"
    monkeypatch.syspath_prepend(str(path.parent))
    observation = "\n\n<information>Paris</information>\n\n"
    prompt = "Capital of France?"
    query = "<search>France</search>"
    answer = "<answer>Paris</answer>"

    def tokenize(text, *, add_special_tokens):
        assert not add_special_tokens
        # Re-encoding the decoded query would merge its two sampled tokens.
        return {"input_ids": {prompt: [10], observation: [30], prompt + query + observation: [10, 99, 30]}[text]}

    state = SimpleNamespace(tokenizer=tokenize, aborted=False)
    monkeypatch.setitem(sys.modules, "slime.rollout.sglang_rollout", SimpleNamespace(GenerateState=lambda args: state))
    spec = importlib.util.spec_from_file_location("generate_with_search", path)
    rollout = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rollout)

    prefixes = []

    async def post(url, payload):
        assert payload["return_logprob"]
        if "text" in payload:
            prefixes.append(tokenize(payload["text"], add_special_tokens=False)["input_ids"])
        else:
            prefixes.append(payload["input_ids"])
        text, logprobs = (query, [(-0.1, 20), (-0.2, 21)]) if len(prefixes) == 1 else (answer, [(-0.3, 40)])
        return {"text": text, "meta_info": {"finish_reason": {"type": "stop"}, "output_token_logprobs": logprobs}}

    async def search(query):
        assert query == "France"
        return "Paris"

    monkeypatch.setattr(rollout, "post", post)
    monkeypatch.setattr(rollout, "search", search)
    args = SimpleNamespace(partial_rollout=False, sglang_router_ip="localhost", sglang_router_port=1234)
    sample = asyncio.run(rollout.generate(args, Sample(prompt=prompt), {"max_new_tokens": 32}))

    assert prefixes == [[10], [10, 20, 21, 30]]
    assert sample.tokens == [10, 20, 21, 30, 40]
    assert sample.loss_mask == [1, 1, 0, 1]
    assert sample.rollout_log_probs == [-0.1, -0.2, 0.0, -0.3]
    assert sample.response == query + observation + answer
    assert sample.status == Sample.Status.COMPLETED
