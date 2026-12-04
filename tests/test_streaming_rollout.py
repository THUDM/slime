import asyncio
import base64
import json
import struct
import sys
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import sglang_router  # noqa: F401
except ImportError:
    sys.modules["sglang_router"] = SimpleNamespace(__version__="0.3.0")

try:
    import transformers  # noqa: F401
except ImportError:
    sys.modules["transformers"] = SimpleNamespace(
        AutoProcessor=object,
        AutoTokenizer=object,
        PreTrainedTokenizerBase=object,
        ProcessorMixin=object,
    )

from slime.rollout import sglang_rollout
from slime.rollout import sglang_streaming_rollout as streaming
from slime.rollout.streaming_utils import SGLangStreamAccumulator
from slime.utils.async_utils import AsyncPacer
from slime.utils.types import Sample

NUM_GPUS = 0


def _chunk(text, pairs, output_length, **meta_info):
    return {
        "text": text,
        "meta_info": {
            "output_token_logprobs": pairs,
            "output_token_logprobs_length": output_length,
            **meta_info,
        },
    }


def _b64_int32(values):
    return base64.b64encode(struct.pack(f"<{len(values)}i", *values)).decode("ascii")


@pytest.mark.parametrize(
    ("output_mode", "chunks", "expected_updates", "expected"),
    [
        (
            "cumulative",
            [
                _chunk("a", [[-0.1, 11, None]], 1),
                _chunk("ab", [[-0.1, 11, None], [-0.2, 12, None]], 2),
            ],
            [[11], [12]],
            ([11, 12], [-0.1, -0.2], "ab"),
        ),
        (
            "incremental",
            [
                _chunk("a", [[-0.1, 11, None]], 1),
                _chunk("b", [[-0.2, 12, None]], 2),
                _chunk("", [], 2),
            ],
            [[11], [12], []],
            ([11, 12], [-0.1, -0.2], "ab"),
        ),
        (
            "incremental",
            [
                _chunk(None, [[-0.1, 11, None]], 1),
                _chunk(None, [[-0.2, 12, None]], 2),
            ],
            [[11], [12]],
            ([11, 12], [-0.1, -0.2], "<11><12>"),
        ),
    ],
    ids=["cumulative", "incremental", "null-text"],
)
def test_merge_stream_chunks(output_mode, chunks, expected_updates, expected):
    accumulator = SGLangStreamAccumulator(output_mode=output_mode)
    updates = []
    for chunk in chunks:
        updates.append(accumulator.add(chunk).tokens)

    decode_calls = 0

    def decode(token_ids):
        nonlocal decode_calls
        decode_calls += 1
        return "".join(f"<{token_id}>" for token_id in token_ids)

    result = (accumulator.tokens, accumulator.log_probs, accumulator.response_text(decode))

    assert updates == expected_updates
    assert result == expected
    assert decode_calls == int(chunks[-1]["text"] is None)


def test_merge_stream_rejects_inconsistent_length():
    accumulator = SGLangStreamAccumulator(
        output_mode="incremental",
        output_length=1,
        tokens=[11],
    )
    with pytest.raises(ValueError, match="output_token_logprobs_length"):
        accumulator.add(_chunk("bc", [[-0.2, 12, None], [-0.3, 13, None]], 4))


def _generation_state():
    return SimpleNamespace(
        tokenizer=SimpleNamespace(
            decode=lambda token_ids, skip_special_tokens=False: "".join(f"<{token_id}>" for token_id in token_ids)
        ),
        processor=None,
        aborted=False,
        cancellable_tasks=set(),
        active_server_generations=0,
        pendings=set(),
        semaphore=asyncio.Semaphore(8),
        generation_pacer=AsyncPacer(),
        dp_rank_context=lambda: nullcontext(None),
    )


def _streaming_args():
    return SimpleNamespace(
        ci_test=False,
        rollout_external=False,
        rollout_health_check_timeout=30,
        sglang_router_ip="frontend",
        sglang_router_port=8000,
        use_rollout_routing_replay=False,
        sglang_incremental_streaming_output=True,
        router_policy=None,
        sglang_speculative_algorithm=False,
        num_layers=1,
        moe_router_topk=1,
        partial_rollout=False,
        mask_offpolicy_in_partial_rollout=False,
        custom_generate_function_path="slime.rollout.sglang_streaming_rollout.generate_streaming",
        group_rm=True,
        rollout_sample_hook_path=None,
    )


def _patch_streaming(monkeypatch, state, stream):
    monkeypatch.setattr(streaming, "GenerateState", lambda _args: state)
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)
    monkeypatch.setattr(sglang_rollout, "load_function", lambda _path: streaming.generate_streaming)
    monkeypatch.setattr(streaming, "_prepare_prompt_ids", lambda *_args: [1, 2])
    monkeypatch.setattr(streaming.http_utils, "_http_client", SimpleNamespace(stream=stream))
    monkeypatch.setattr(
        streaming,
        "trace_span",
        lambda *_args, **_kwargs: nullcontext(SimpleNamespace(update=lambda *_args, **_kwargs: None)),
    )


def _http_stream(*chunks, lines=None, expected_payload=None, on_close=None):
    async def chunk_lines():
        for chunk in chunks:
            yield "data: " + json.dumps(chunk)

    response = SimpleNamespace(raise_for_status=lambda: None, aiter_lines=lines or chunk_lines)

    @asynccontextmanager
    async def stream(method, url, json, headers):
        assert (method, url, json["stream"]) == ("POST", "http://frontend:8000/generate", True)
        for key, value in (expected_payload or {}).items():
            assert json[key] == value
        try:
            yield response
        finally:
            if on_close is not None:
                on_close()

    return stream


def test_streaming_generate_selects_request_abort():
    assert streaming.generate_streaming.abort_mode == "request"


def test_stream_accumulator_requires_reported_length():
    with pytest.raises(ValueError, match="must include output_token_logprobs_length"):
        SGLangStreamAccumulator(output_mode="incremental").add(
            {"text": "x", "meta_info": {"output_token_logprobs": [[-0.1, 11, None]]}},
        )


def test_stream_accumulator_rejects_output_incompatible_with_configured_mode():
    accumulator = SGLangStreamAccumulator(output_mode="incremental")
    accumulator.add(_chunk("a", [[-0.1, 11, None]], 1))

    with pytest.raises(ValueError, match="incremental streaming output has inconsistent"):
        accumulator.add(
            _chunk(
                "ab",
                [[-0.1, 11, None], [-0.2, 12, None]],
                2,
            ),
        )


@pytest.mark.parametrize("stream_interval", [1, 20, 64])
@pytest.mark.parametrize("incremental", [True, False], ids=["incremental", "cumulative"])
@pytest.mark.parametrize("top_p_layout", ["final_full", "per_chunk"])
def test_generate_streaming_preserves_metadata_across_stream_intervals(
    monkeypatch, stream_interval, incremental, top_p_layout
):
    # Keep the response longer than the largest interval so the second chunk
    # makes cumulative versus incremental output observable on the wire.
    response_tokens = list(range(11, 76))
    chunks = []
    previous = 0
    for end in range(stream_interval, len(response_tokens) + stream_interval, stream_interval):
        end = min(end, len(response_tokens))
        start = previous if incremental else 0
        token_slice = response_tokens[start:end]
        is_final = end == len(response_tokens)
        top_p_tokens = token_slice if top_p_layout == "per_chunk" else response_tokens
        top_p_metadata = (
            {
                "top_p_token_ids": [token_id + 1000 for token_id in top_p_tokens],
                "top_p_token_offsets": list(range(len(top_p_tokens) + 1)),
            }
            if top_p_layout == "per_chunk" or is_final
            else {}
        )
        chunks.append(
            _chunk(
                "".join(f"<{token_id}>" for token_id in token_slice),
                [[-float(token_id), token_id, None] for token_id in token_slice],
                end,
                finish_reason={"type": "stop"} if is_final else None,
                **top_p_metadata,
            )
        )
        previous = end
        if end == len(response_tokens):
            break

    state = _generation_state()
    args = _streaming_args()
    args.sglang_incremental_streaming_output = incremental
    _patch_streaming(monkeypatch, state, _http_stream(*chunks))

    result = asyncio.run(
        streaming.generate_streaming(
            args,
            Sample(prompt="hello"),
            {"max_new_tokens": len(response_tokens), "skip_special_tokens": False},
        )
    )

    assert result.status == Sample.Status.COMPLETED
    assert result.tokens == [1, 2, *response_tokens]
    assert result.response_length == len(response_tokens)
    assert result.rollout_log_probs == [-float(token_id) for token_id in response_tokens]
    assert result.rollout_top_p_token_ids.tolist() == [token_id + 1000 for token_id in response_tokens]
    assert result.rollout_top_p_token_offsets.tolist() == list(range(len(response_tokens) + 1))


@pytest.mark.parametrize("incremental", [True, False], ids=["incremental", "cumulative"])
def test_generate_streaming_handles_encoded_terminal_metadata(monkeypatch, incremental):
    first = _chunk("λ", [[-0.1, 11, None]], 1)
    second = _chunk(
        "<|eot_id|>" if incremental else "λ<|eot_id|>",
        [[-0.2, 12, None]] if incremental else [[-0.1, 11, None], [-0.2, 12, None]],
        2,
    )
    terminal = _chunk(
        "" if incremental else "λ<|eot_id|>",
        [] if incremental else [[-0.1, 11, None], [-0.2, 12, None]],
        2,
        finish_reason={"type": "length"},
        top_p_token_ids=_b64_int32([1011, 1012]),
        top_p_token_offsets=_b64_int32([0, 1, 2]),
        routed_experts=_b64_int32([101, 102, 103]),
    )

    state = _generation_state()
    args = _streaming_args()
    args.use_rollout_routing_replay = True
    args.sglang_incremental_streaming_output = incremental
    stream = _http_stream(first, second, terminal, expected_payload={"return_routed_experts": True})
    _patch_streaming(monkeypatch, state, stream)

    result = asyncio.run(
        streaming.generate_streaming(
            args,
            Sample(prompt="hello"),
            {"max_new_tokens": 2, "skip_special_tokens": False},
        )
    )

    assert result.status == Sample.Status.TRUNCATED
    assert result.response == "λ<|eot_id|>"
    assert result.tokens == [1, 2, 11, 12]
    assert result.rollout_top_p_token_ids.tolist() == [1011, 1012]
    assert result.rollout_top_p_token_offsets.tolist() == [0, 1, 2]
    assert result.rollout_routed_experts.tolist() == [[[101]], [[102]], [[103]]]


def test_streaming_generator_fails_closed_on_unexpected_eof(monkeypatch):
    stream = _http_stream(_chunk("a", [[-0.1, 11, None]], 1))
    _patch_streaming(monkeypatch, _generation_state(), stream)

    with pytest.raises(RuntimeError, match="without a terminal finish_reason"):
        asyncio.run(
            streaming.generate_streaming(
                _streaming_args(),
                Sample(prompt="hello"),
                {"max_new_tokens": 2},
            )
        )


def test_server_abort_keeps_last_observed_prefix(monkeypatch):
    state = _generation_state()

    async def lines():
        state.aborted = True
        yield "data: " + json.dumps(_chunk("a", [[-0.1, 11, None]], 1))
        raise AssertionError("server-aborted stream should stop after the next observed chunk")

    _patch_streaming(monkeypatch, state, _http_stream(lines=lines))
    result = asyncio.run(
        streaming.generate_streaming(
            _streaming_args(),
            Sample(prompt="hello"),
            {"max_new_tokens": 2},
        )
    )

    assert result.status == Sample.Status.ABORTED
    assert (result.tokens, result.rollout_log_probs, result.response) == ([1, 2, 11], [-0.1], "a")
    assert not state.cancellable_tasks


def test_stream_cancellation_closes_request_and_keeps_prefix(monkeypatch):
    first_chunk_seen = asyncio.Event()
    request_closed = asyncio.Event()
    server_started = asyncio.Event()
    server_released = asyncio.Event()
    state = _generation_state()

    async def lines():
        yield "data: " + json.dumps(
            {
                "text": None,
                "meta_info": {
                    "output_token_logprobs": [[-0.1, 11, None]],
                    "output_token_logprobs_length": 1,
                },
            }
        )
        first_chunk_seen.set()
        await asyncio.Event().wait()

    _patch_streaming(monkeypatch, state, _http_stream(lines=lines, on_close=request_closed.set))
    args = _streaming_args()
    args.custom_generate_function_path = None

    async def server_generate(args, sample, sampling_params):
        server_started.set()
        await server_released.wait()
        sample.status = Sample.Status.ABORTED
        return sample

    async def get_workers(_url, *, timeout):
        return [{"url": "http://worker:30000"}]

    async def abort_servers(urls):
        assert urls == ["http://worker:30000"]
        server_released.set()

    monkeypatch.setattr(sglang_rollout, "generate", server_generate)
    monkeypatch.setattr(sglang_rollout, "get_live_router_workers", get_workers)
    monkeypatch.setattr(sglang_rollout, "abort_servers_until_idle", abort_servers)

    async def exercise():
        request_task = asyncio.create_task(
            sglang_rollout.generate_and_rm(
                args,
                Sample(prompt="hello", generate_function_path="streaming"),
                {"max_new_tokens": 8},
            )
        )
        server_task = asyncio.create_task(sglang_rollout.generate_and_rm(args, Sample(), {}))
        await asyncio.gather(first_chunk_seen.wait(), server_started.wait())
        await sglang_rollout.abort(args, rollout_id=0)
        return await asyncio.gather(request_task, server_task)

    result, server_result = asyncio.run(exercise())

    assert result.status == Sample.Status.ABORTED
    assert server_result.status == Sample.Status.ABORTED
    assert (result.tokens, result.rollout_log_probs, result.response) == ([1, 2, 11], [-0.1], "<11>")
    assert request_closed.is_set()
    assert not state.cancellable_tasks
    assert state.active_server_generations == 0


def test_unrelated_stream_cancellation_propagates(monkeypatch):
    request_started = asyncio.Event()
    state = _generation_state()

    async def lines():
        request_started.set()
        await asyncio.Event().wait()
        yield "unreachable"

    _patch_streaming(monkeypatch, state, _http_stream(lines=lines))
    args = _streaming_args()

    async def exercise():
        task = asyncio.create_task(
            sglang_rollout.generate_and_rm(
                args,
                Sample(prompt="hello"),
                {"max_new_tokens": 8},
            )
        )
        await request_started.wait()
        state.aborted = True
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(exercise())
    assert not state.cancellable_tasks


def test_partial_abort_buffers_and_resumes_only_aborted_siblings(monkeypatch):
    partial = Sample(
        tokens=[1, 11],
        response="x",
        response_length=1,
        rollout_log_probs=[-0.1],
        loss_mask=[1],
        status=Sample.Status.ABORTED,
    )
    terminal = Sample(
        tokens=[1, 21, 22],
        response="done",
        response_length=2,
        rollout_log_probs=[-0.3, -0.4],
        loss_mask=[1, 1],
        reward=1.0,
        status=Sample.Status.COMPLETED,
    )
    empty = Sample(response="", response_length=0, status=Sample.Status.ABORTED)
    mixed_group = [terminal, partial]

    async def exercise():
        state = SimpleNamespace(
            aborted=False,
            cancellable_tasks=set(),
            active_server_generations=0,
            pendings={
                asyncio.create_task(asyncio.sleep(0, result=group)) for group in (mixed_group, [terminal], [empty])
            },
        )
        monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)
        args = SimpleNamespace(
            partial_rollout=True,
            mask_offpolicy_in_partial_rollout=True,
            group_rm=False,
            custom_generate_function_path="test.resume_generate",
            rollout_sample_hook_path=None,
            sglang_enable_deterministic_inference=False,
            sglang_speculative_algorithm=False,
        )

        buffered_groups = await sglang_rollout.abort(args, rollout_id=7)
        assert buffered_groups == [mixed_group]

        async def resume_generate(args, sample, sampling_params):
            assert sample is partial
            sample.append_response_tokens(
                args,
                tokens=[12],
                log_probs=[-0.2],
                meta_info={"finish_reason": {"type": "stop"}},
                text="y",
            )
            return sample

        async def reward(_args, sample):
            assert sample is partial
            return 2.0

        monkeypatch.setattr(sglang_rollout, "load_function", lambda _path: resume_generate)
        monkeypatch.setattr(sglang_rollout, "async_rm", reward)
        state.aborted = False
        state.semaphore = asyncio.Semaphore(2)
        state.generation_pacer = AsyncPacer()
        state.dp_rank_context = lambda: nullcontext(None)

        resumed_group = await sglang_rollout.generate_and_rm_group(args, mixed_group, {"max_new_tokens": 1})
        return buffered_groups, resumed_group

    buffered_groups, resumed_group = asyncio.run(exercise())

    assert buffered_groups == [mixed_group]
    assert resumed_group == [terminal, partial]
    assert partial.metadata["start_rollout_id"] == 7
    assert terminal.metadata["start_rollout_id"] == 7
    assert terminal.status == Sample.Status.COMPLETED
    assert terminal.reward == 1.0
    assert partial.status == Sample.Status.COMPLETED
    assert partial.tokens == [1, 11, 12]
    assert partial.response == "xy"
    assert partial.response_length == 2
    assert partial.rollout_log_probs == [-0.1, -0.2]
    assert partial.loss_mask == [0, 1]
    assert partial.reward == 2.0


def test_partial_abort_handles_nested_fanout_groups(monkeypatch):
    completed_segments = [
        Sample(index=0, response="turn1", response_length=2, reward=1.0, status=Sample.Status.COMPLETED),
        Sample(index=0, response="turn2", response_length=3, reward=1.0, status=Sample.Status.COMPLETED),
    ]
    flat_input = Sample(index=1, prompt="flat", status=Sample.Status.PENDING)
    aborted_flat = Sample(index=1, response="partial", response_length=2, status=Sample.Status.ABORTED)
    original_fanout_input = Sample(index=2, prompt="retry me", status=Sample.Status.PENDING)
    aborted_segments = [
        Sample(index=2, response="seg1", response_length=2, status=Sample.Status.COMPLETED),
        Sample(index=2, response="seg2", response_length=1, status=Sample.Status.ABORTED),
    ]

    async def exercise():
        args = SimpleNamespace(
            partial_rollout=True,
            mask_offpolicy_in_partial_rollout=False,
            group_rm=False,
            custom_generate_function_path="test.retry_fanout",
            rollout_sample_hook_path=None,
            sglang_enable_deterministic_inference=False,
            sglang_speculative_algorithm=False,
        )
        state = object.__new__(sglang_rollout.GenerateState)
        state.args = args
        state.sampling_params = {"max_new_tokens": 4}
        state.reset()

        real_generate_and_rm_group = sglang_rollout.generate_and_rm_group

        async def fake_generate_and_rm_group(_args, group, sampling_params, evaluation=False):
            # Simulate a custom generator mutating its input sample in place before returning.
            if group[1] is original_fanout_input:
                group[1].response = "mutated"
                group[1].status = Sample.Status.ABORTED
                return [completed_segments, aborted_segments]
            return [completed_segments, aborted_flat]

        monkeypatch.setattr(sglang_rollout, "generate_and_rm_group", fake_generate_and_rm_group)
        state.submit_generate_tasks(
            [
                [completed_segments, flat_input],
                [completed_segments, original_fanout_input],
            ]
        )
        assert len(state.pending_inputs) == 2

        monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)
        buffered = await sglang_rollout.abort(args, rollout_id=9)
        assert len(buffered) == 2
        assert state.pending_inputs == {}

        resumed_fanout = next(g for g in buffered if isinstance(g[1], Sample) and g[1].index == 2)
        mixed = next(g for g in buffered if g[1] is aborted_flat)
        assert mixed[0] is completed_segments
        assert resumed_fanout[0] is completed_segments
        # Snapshot captured by submit_generate_tasks must preserve the unmutated original input.
        assert resumed_fanout[1].prompt == "retry me"
        assert resumed_fanout[1].response == ""
        assert resumed_fanout[1].status == Sample.Status.PENDING
        assert all(seg.metadata["start_rollout_id"] == 9 for seg in completed_segments)
        assert aborted_flat.metadata["start_rollout_id"] == 9

        # The retried fan-out group must be accepted by generate_and_rm_group without ValueError.
        async def retry_fanout(_args, sample, _sampling_params):
            assert sample is resumed_fanout[1]
            return [Sample(index=2, response="fresh", response_length=1, reward=1.0, status=Sample.Status.COMPLETED)]

        async def batched_reward(_args, samples):
            assert samples == []
            return []

        monkeypatch.setattr(sglang_rollout, "generate_and_rm_group", real_generate_and_rm_group)
        monkeypatch.setattr(sglang_rollout, "load_function", lambda _path: retry_fanout)
        monkeypatch.setattr(sglang_rollout, "batched_async_rm", batched_reward)
        state.aborted = False
        state.semaphore = asyncio.Semaphore(2)
        state.generation_pacer = AsyncPacer()
        state.dp_rank_context = lambda: nullcontext(None)
        retried = await real_generate_and_rm_group(args, resumed_fanout, {"max_new_tokens": 4})
        assert retried[0] is completed_segments
        assert len(retried[1]) == 1 and retried[1][0].status == Sample.Status.COMPLETED

        # When partial_rollout is disabled, submit_generate_tasks must skip snapshotting.
        args.partial_rollout = False
        state.reset()
        monkeypatch.setattr(sglang_rollout, "generate_and_rm_group", fake_generate_and_rm_group)
        state.submit_generate_tasks([[completed_segments, flat_input]])
        assert state.pending_inputs == {}
        await asyncio.gather(*state.pendings)

    asyncio.run(exercise())


@pytest.mark.parametrize("custom", [False, True])
def test_generation_pacing_preserves_concurrency_cancellation_and_reuse(monkeypatch, custom):
    async def exercise():
        state = _generation_state()
        state.semaphore = asyncio.Semaphore(128)
        args = _streaming_args()
        args.custom_generate_function_path = "test.generate" if custom else None
        started = []
        first_batch, all_started, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()
        timers = []
        loop = asyncio.get_running_loop()
        call_later = loop.call_later

        def schedule(delay, callback, *args, **kwargs):
            if delay == 0.001:
                timers.append(callback)
            else:
                return call_later(delay, callback, *args, **kwargs)

        async def generate(_args, sample, params, evaluation=False):
            assert params == {"temperature": 0.5}
            assert evaluation == custom
            started.append(sample.index)
            if len(started) == 64:
                first_batch.set()
            if len(started) == 127:
                all_started.set()
            await finish.wait()
            sample.status = Sample.Status.COMPLETED
            return sample

        monkeypatch.setattr(loop, "call_later", schedule)
        monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)
        monkeypatch.setattr(sglang_rollout, "generate", generate)
        monkeypatch.setattr(sglang_rollout, "load_function", lambda _path: generate)

        def start(index):
            return asyncio.create_task(
                sglang_rollout.generate_and_rm(args, Sample(index=index), {"temperature": 0.5}, evaluation=custom)
            )

        tasks = [start(i) for i in range(128)]
        await asyncio.wait_for(first_batch.wait(), 1)
        assert started == list(range(64))
        assert len(timers) == 1
        assert not any(task.done() for task in tasks)
        tasks[70].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[70]
        timers.pop()()
        await asyncio.wait_for(all_started.wait(), 1)
        assert started == [i for i in range(128) if i != 70]
        assert state.active_server_generations == 127  # Starts are paced; in-flight work is not capped at 64.
        finish.set()
        await asyncio.gather(*(task for i, task in enumerate(tasks) if i != 70))
        assert (await start(128)).status == Sample.Status.COMPLETED
        assert not state.generation_pacer.pending

    asyncio.run(exercise())


def test_abort_while_waiting_for_generation_pacer_does_not_start_request(monkeypatch):
    async def exercise():
        state = _generation_state()
        args = _streaming_args()
        args.custom_generate_function_path = None
        queued, release = asyncio.Event(), asyncio.Event()
        wait = state.generation_pacer.wait

        async def wait_for_release():
            queued.set()
            await release.wait()
            await wait()

        async def unexpected_generate(*args, **kwargs):
            raise AssertionError("An aborted queued sample must not start generation")

        monkeypatch.setattr(state.generation_pacer, "wait", wait_for_release)
        monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)
        monkeypatch.setattr(sglang_rollout, "generate", unexpected_generate)
        task = asyncio.create_task(sglang_rollout.generate_and_rm(args, Sample(), {}))
        await queued.wait()
        state.aborted = True
        release.set()
        assert (await task).status == Sample.Status.ABORTED
        assert state.active_server_generations == 0

    asyncio.run(exercise())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
