import pytest
import torch

import slime.utils.routing_replay as rr

NUM_GPUS = 0


class _DummyRouter(torch.nn.Module):
    def __init__(self, should_fail: bool = False):
        super().__init__()
        self.should_fail = should_fail

    def forward(self, x):
        rr._capture_ordered_topk(x)
        if self.should_fail:
            raise RuntimeError("injected router forward failure")
        return x


@pytest.mark.unit
def test_register_ordered_topk_capture_restores_global_router_on_exception(monkeypatch):
    monkeypatch.setattr(rr, "_install_router_replay_bridge", lambda module: None)
    rr._set_ordered_topk_capture_router(None)

    router = _DummyRouter(should_fail=False)
    rr.register_ordered_topk_capture(router)

    # Normal forward captures top-k indices and resets global router to None.
    x = torch.tensor([[1, 0]])
    out = router(x)
    assert torch.equal(out, x)
    assert rr.ORDERED_TOPK_CAPTURE_ROUTER is None
    assert torch.equal(rr.consume_ordered_topk(router), x)

    # Failing forward must still restore ORDERED_TOPK_CAPTURE_ROUTER via finally.
    router.should_fail = True
    try:
        with pytest.raises(RuntimeError, match="injected router forward failure"):
            router(x)
        assert rr.ORDERED_TOPK_CAPTURE_ROUTER is None
    finally:
        rr._set_ordered_topk_capture_router(None)
