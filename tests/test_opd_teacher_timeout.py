import asyncio
from argparse import Namespace

import aiohttp.web
import pytest

from slime.rollout.on_policy_distillation import reward_func
from slime.utils.types import Sample

NUM_GPUS = 0


def _request(timeout=None, *, fail=False):
    async def exercise():
        async def handle(request):
            payload = await request.json()
            assert payload["input_ids"] == [1, 2]
            assert payload["return_logprob"] is True
            await asyncio.sleep(0.1)
            return aiohttp.web.json_response({"meta_info": {"input_token_logprobs": []}})

        app = aiohttp.web.Application()
        app.router.add_post("/generate", handle)
        runner = aiohttp.web.AppRunner(app)
        await runner.setup()
        try:
            site = aiohttp.web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = runner.addresses[0][1]
            args = Namespace(rollout_temperature=1.0, rm_url=f"http://127.0.0.1:{port}/generate")
            if timeout is not None:
                args.opd_teacher_request_timeout_secs = timeout
            sample = Sample(tokens=[1, 2])
            if fail:
                with pytest.raises(asyncio.TimeoutError, match="OPD teacher request timed out"):
                    await reward_func(args, sample)
            else:
                assert await reward_func(args, sample) == {"meta_info": {"input_token_logprobs": []}}
        finally:
            await runner.cleanup()

    asyncio.run(exercise())


@pytest.mark.unit
def test_opd_teacher_short_timeout_is_enforced():
    _request(0.01, fail=True)


@pytest.mark.unit
def test_opd_teacher_longer_timeout_allows_slow_response():
    _request(2.0)


@pytest.mark.unit
def test_opd_teacher_default_remains_compatible_with_existing_callers():
    _request()


@pytest.mark.unit
@pytest.mark.parametrize("timeout", [0.0, -1.0, float("nan"), float("inf")])
def test_opd_teacher_rejects_invalid_timeout(timeout):
    args = Namespace(
        rollout_temperature=1.0,
        rm_url="http://127.0.0.1:1/generate",
        opd_teacher_request_timeout_secs=timeout,
    )
    with pytest.raises(ValueError, match="opd-teacher-request-timeout-secs"):
        asyncio.run(reward_func(args, Sample(tokens=[1, 2])))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
