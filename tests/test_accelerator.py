from types import SimpleNamespace

import pytest

from slime.utils import accelerator

NUM_GPUS = 0


class FakeAccelerator(accelerator.Accelerator):
    name = "fake"
    device_type = "fake"
    communication_backend_name = "fake"

    def is_available(self):
        return True

    def device(self, index=None):
        return accelerator.torch.device("cpu")

    def device_name(self, index=None):
        return "cpu"

    def set_device(self, index):
        return None

    def current_device(self):
        return "cpu"

    def device_count(self):
        return 0

    def synchronize(self, device=None):
        return None

    def current_stream(self, device=None):
        return None

    def empty_cache(self):
        return None

    def mem_get_info(self, device=None):
        return 0, 0

    def memory_allocated(self, device=None):
        return 0

    def memory_reserved(self, device=None):
        return 0


@pytest.fixture(autouse=True)
def reset_accelerator_selection(monkeypatch):
    registry = accelerator._REGISTRY.copy()
    selected = accelerator._ACCELERATOR
    patch_imported = accelerator._MUSA_TITAN_IMPORTED
    bootstrap_checked = accelerator._MUSA_BOOTSTRAP_CHECKED
    npu_imported = accelerator._NPU_RUNTIME_IMPORTED
    npu_bootstrap_checked = accelerator._NPU_BOOTSTRAP_CHECKED
    supa_imported = accelerator._SUPA_RUNTIME_IMPORTED
    supa_bootstrap_checked = accelerator._SUPA_BOOTSTRAP_CHECKED
    for name in (
        "SLIME_ACCELERATOR",
        "MUSA_VISIBLE_DEVICES",
        "MUSA_TITAN_PATH",
        "CUDA_VISIBLE_DEVICES",
        "ASCEND_RT_VISIBLE_DEVICES",
        "ASCEND_HOME_PATH",
        "SUPA_VISIBLE_DEVICES",
        "BIREN_HOME",
    ):
        monkeypatch.delenv(name, raising=False)
    accelerator._REGISTRY.clear()
    accelerator.reset_accelerator()
    accelerator._MUSA_TITAN_IMPORTED = False
    accelerator._MUSA_BOOTSTRAP_CHECKED = False
    accelerator._NPU_RUNTIME_IMPORTED = False
    accelerator._NPU_BOOTSTRAP_CHECKED = False
    accelerator._SUPA_RUNTIME_IMPORTED = False
    accelerator._SUPA_BOOTSTRAP_CHECKED = False
    yield
    accelerator._REGISTRY.clear()
    accelerator._REGISTRY.update(registry)
    accelerator._ACCELERATOR = selected
    accelerator._MUSA_TITAN_IMPORTED = patch_imported
    accelerator._MUSA_BOOTSTRAP_CHECKED = bootstrap_checked
    accelerator._NPU_RUNTIME_IMPORTED = npu_imported
    accelerator._NPU_BOOTSTRAP_CHECKED = npu_bootstrap_checked
    accelerator._SUPA_RUNTIME_IMPORTED = supa_imported
    accelerator._SUPA_BOOTSTRAP_CHECKED = supa_bootstrap_checked


@pytest.mark.unit
def test_cuda_selection_does_not_bootstrap_musa(monkeypatch):
    monkeypatch.setenv("SLIME_ACCELERATOR", "cuda")
    monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(accelerator, "_cuda_available", lambda: True)
    monkeypatch.setattr(accelerator.CUDAAccelerator, "is_available", lambda self: True)
    monkeypatch.setattr(
        accelerator,
        "_import_musa_titan",
        lambda: pytest.fail("CUDA selection must not import musa_titan"),
    )

    assert accelerator.get_accelerator().name == "cuda"
    assert accelerator.process_group_backend() == "nccl"
    assert accelerator.visible_devices_env_key() == "CUDA_VISIBLE_DEVICES"


@pytest.mark.unit
def test_selected_musa_bootstraps_patch_once(monkeypatch):
    imports = []
    fake_musa = SimpleNamespace(is_available=lambda: True)

    def import_musa_titan():
        imports.append("musa_titan")
        monkeypatch.setattr(accelerator.torch, "musa", fake_musa, raising=False)
        return True

    monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(accelerator, "_import_musa_titan", import_musa_titan)

    assert imports == []
    assert accelerator.initialize_accelerator().name == "musa"
    assert accelerator.initialize_accelerator().name == "musa"
    assert imports == ["musa_titan"]


@pytest.mark.unit
def test_musa_titan_path_is_appended_once(monkeypatch, tmp_path):
    titan_path = str(tmp_path / "musa-titan")
    monkeypatch.setenv("MUSA_TITAN_PATH", titan_path)
    monkeypatch.setattr(accelerator.sys, "path", [])

    accelerator._append_musa_titan_path()
    accelerator._append_musa_titan_path()

    assert accelerator.sys.path == [titan_path]


@pytest.mark.unit
def test_import_musa_titan_prefers_apply_rl_patch(monkeypatch):
    imported = []
    callbacks = []
    module = SimpleNamespace(
        apply_rl_patch=lambda: callbacks.append("apply_rl_patch"),
        patch_after_import_torch=lambda: callbacks.append("patch_after_import_torch"),
    )

    def import_module(name):
        imported.append(name)
        return module

    monkeypatch.setattr(accelerator.importlib, "import_module", import_module)

    assert accelerator._import_musa_titan() is True
    assert imported == ["musa_titan"]
    assert callbacks == ["apply_rl_patch"]


@pytest.mark.unit
def test_import_musa_titan_falls_back_to_post_import_callback(monkeypatch):
    callbacks = []
    module = SimpleNamespace(patch_after_import_torch=lambda: callbacks.append("patch_after_import_torch"))
    monkeypatch.setattr(accelerator.importlib, "import_module", lambda name: module)

    assert accelerator._import_musa_titan() is True
    assert callbacks == ["patch_after_import_torch"]


@pytest.mark.unit
@pytest.mark.parametrize(("dependency", "expected"), [("musa_titan", False), ("torchada", True)])
def test_import_musa_titan_handles_missing_dependencies(monkeypatch, dependency, expected):
    def import_module(name):
        raise ModuleNotFoundError(f"No module named {dependency!r}", name=dependency)

    monkeypatch.setattr(accelerator.importlib, "import_module", import_module)

    if expected:
        with pytest.raises(RuntimeError, match="dependency 'torchada' is missing"):
            accelerator._import_musa_titan()
    else:
        assert accelerator._import_musa_titan() is False


@pytest.mark.unit
@pytest.mark.parametrize("has_apply_rl_patch", [True, False])
def test_musa_accelerator_post_import_torch_uses_compatible_callback(monkeypatch, has_apply_rl_patch):
    from slime.utils.accelerator import musa as musa_backend

    callbacks = []
    module = SimpleNamespace(
        apply_rl_patch=lambda: callbacks.append("apply_rl_patch"),
        patch_after_import_torch=lambda: callbacks.append("patch_after_import_torch"),
    )
    if not has_apply_rl_patch:
        del module.apply_rl_patch
    monkeypatch.setattr(musa_backend.importlib, "import_module", lambda name: module)

    accelerator.MUSAAccelerator().post_import_torch()

    assert callbacks == ["apply_rl_patch" if has_apply_rl_patch else "patch_after_import_torch"]


@pytest.mark.unit
def test_cpu_only_initialization_does_not_require_an_accelerator(monkeypatch):
    monkeypatch.setattr(accelerator, "is_musa_available", lambda: False)
    monkeypatch.setattr(accelerator, "is_npu_available", lambda: False)
    monkeypatch.setattr(accelerator, "is_supa_available", lambda: False)
    monkeypatch.setattr(accelerator, "is_gcu_available", lambda: False)
    monkeypatch.setattr(accelerator, "_cuda_available", lambda: False)

    assert accelerator.initialize_accelerator() is None


@pytest.mark.unit
def test_musa_backend_maps_devices_and_process_groups(monkeypatch):
    monkeypatch.setattr(accelerator.MUSAAccelerator, "is_available", lambda self: True)
    monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "2,5")
    accelerator.set_accelerator(accelerator.MUSAAccelerator())

    assert accelerator.visible_devices_env_key() == "MUSA_VISIBLE_DEVICES"
    assert accelerator.resolve_visible_device_id("5") == 1
    assert accelerator.process_group_backend() == "mccl"
    assert accelerator.weight_update_backend() == "cpu:gloo,musa:mccl"
    assert accelerator.process_group_backend("gloo") == "gloo"


@pytest.mark.unit
def test_cuda_visible_device_mapping(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,6")
    accelerator.set_accelerator(FakeAccelerator())

    assert accelerator.resolve_visible_device_id(4) == 0
    assert accelerator.resolve_visible_device_id(1) == 1
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES=4,6"):
        accelerator.resolve_visible_device_id(7)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa,GPU-bbbb")
    assert accelerator.resolve_visible_device_id("GPU-bbbb") == 1


@pytest.mark.unit
def test_registered_backend_can_be_selected(monkeypatch):
    class RegisteredAccelerator(FakeAccelerator):
        name = "registered"

    monkeypatch.setattr(accelerator, "is_musa_available", lambda: False)
    monkeypatch.setattr(accelerator, "_cuda_available", lambda: False)
    accelerator.register_accelerator("registered", RegisteredAccelerator, lambda: True, priority=300)

    assert accelerator.get_accelerator().name == "registered"


@pytest.mark.unit
def test_cuda_backend_uses_torch_cuda_namespace(monkeypatch):
    monkeypatch.setattr(accelerator.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(accelerator.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(accelerator.torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(accelerator.torch.cuda, "memory_allocated", lambda device=None: 123)
    backend = accelerator.CUDAAccelerator()

    assert backend.is_available()
    assert backend.device_name() == "cuda:1"
    assert backend.memory_allocated() == 123


@pytest.mark.unit
def test_routing_replay_uses_selected_backend_current_device(monkeypatch):
    from slime.utils import routing_replay

    transfers = []

    class FakeTopIndices:
        def is_pinned(self):
            return False

        def to(self, device, *, dtype, non_blocking):
            transfers.append((device, dtype, non_blocking))
            return self

    accelerator.set_accelerator(FakeAccelerator())
    monkeypatch.setattr(routing_replay.RoutingReplay, "all_routing_replays", [])
    replay = routing_replay.RoutingReplay()
    replay.top_indices_list.append(FakeTopIndices())

    replay.pop_forward()
    replay.pop_backward()
    assert transfers == [
        ("cpu", accelerator.torch.int32, False),
        ("cpu", accelerator.torch.int32, False),
    ]


@pytest.mark.unit
def test_musa_availability_handles_missing_torch_namespace(monkeypatch):
    monkeypatch.delattr(accelerator.torch, "musa", raising=False)

    assert accelerator.is_musa_available() is False


@pytest.mark.unit
def test_selected_npu_bootstraps_runtime_once(monkeypatch):
    imports = []
    fake_npu = SimpleNamespace(is_available=lambda: True)

    def import_torch_npu():
        imports.append("torch_npu")
        monkeypatch.setattr(accelerator.torch, "npu", fake_npu, raising=False)
        return True

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(accelerator, "_import_torch_npu", import_torch_npu)

    assert imports == []
    assert accelerator.initialize_accelerator().name == "npu"
    assert accelerator.initialize_accelerator().name == "npu"
    assert imports == ["torch_npu"]


@pytest.mark.unit
def test_npu_backend_maps_devices_and_process_groups(monkeypatch):
    monkeypatch.setattr(accelerator.NPUAccelerator, "is_available", lambda self: True)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2,5")
    accelerator.set_accelerator(accelerator.NPUAccelerator())

    assert accelerator.device_type() == "npu"
    assert accelerator.visible_devices_env_key() == "ASCEND_RT_VISIBLE_DEVICES"
    assert accelerator.resolve_visible_device_id("5") == 1
    assert accelerator.process_group_backend() == "hccl"
    assert accelerator.weight_update_backend() == "cpu:gloo,npu:hccl"
    assert accelerator.process_group_backend("gloo") == "gloo"
    assert accelerator.distributed_device_id() is None


@pytest.mark.unit
def test_npu_backend_is_recognized_as_accelerator_backend():
    assert accelerator.is_accelerator_backend("hccl") is True
    assert accelerator.is_accelerator_backend("cpu:gloo,npu:hccl") is True
    assert accelerator.is_accelerator_backend("gloo") is False


@pytest.mark.unit
def test_npu_availability_handles_missing_torch_namespace(monkeypatch):
    monkeypatch.delattr(accelerator.torch, "npu", raising=False)

    assert accelerator.is_npu_available() is False


@pytest.mark.unit
def test_cuda_selection_does_not_bootstrap_supa(monkeypatch):
    monkeypatch.setenv("SLIME_ACCELERATOR", "cuda")
    monkeypatch.setenv("SUPA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(accelerator, "_cuda_available", lambda: True)
    monkeypatch.setattr(accelerator.CUDAAccelerator, "is_available", lambda self: True)
    monkeypatch.setattr(
        accelerator,
        "_import_torch_supa",
        lambda: pytest.fail("CUDA selection must not import torch_supa"),
    )

    assert accelerator.get_accelerator().name == "cuda"
    assert accelerator.process_group_backend() == "nccl"
    assert accelerator.visible_devices_env_key() == "CUDA_VISIBLE_DEVICES"


@pytest.mark.unit
def test_selected_supa_bootstraps_runtime_once(monkeypatch):
    imports = []
    fake_supa = SimpleNamespace(is_available=lambda: True)

    def import_torch_supa():
        imports.append("torch_supa")
        monkeypatch.setattr(accelerator.torch, "supa", fake_supa, raising=False)
        return True

    monkeypatch.setenv("SUPA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(accelerator, "_import_torch_supa", import_torch_supa)

    assert imports == []
    assert accelerator.initialize_accelerator().name == "supa"
    assert accelerator.initialize_accelerator().name == "supa"
    assert imports == ["torch_supa"]


@pytest.mark.unit
def test_supa_backend_maps_devices_and_process_groups(monkeypatch):
    monkeypatch.setattr(accelerator.SUPAAccelerator, "is_available", lambda self: True)
    monkeypatch.setenv("SUPA_VISIBLE_DEVICES", "2,5")
    accelerator.set_accelerator(accelerator.SUPAAccelerator())

    assert accelerator.device_type() == "supa"
    assert accelerator.visible_devices_env_key() == "SUPA_VISIBLE_DEVICES"
    assert accelerator.resolve_visible_device_id("5") == 1
    assert accelerator.process_group_backend() == "bccl"
    assert accelerator.weight_update_backend() == "cpu:gloo,supa:bccl"
    assert accelerator.process_group_backend("gloo") == "gloo"
    assert accelerator.distributed_device_id() is None


@pytest.mark.unit
def test_supa_backend_is_recognized_as_accelerator_backend():
    assert accelerator.is_accelerator_backend("bccl") is True
    assert accelerator.is_accelerator_backend("cpu:gloo,supa:bccl") is True
    assert accelerator.is_accelerator_backend("gloo") is False


@pytest.mark.unit
def test_supa_availability_handles_missing_torch_namespace(monkeypatch):
    monkeypatch.delattr(accelerator.torch, "supa", raising=False)

    assert accelerator.is_supa_available() is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


@pytest.mark.unit
def test_gcu_backend_maps_devices_and_process_groups(monkeypatch):
    from slime.utils.accelerator import gcu as gcu_backend

    monkeypatch.setattr(gcu_backend, "is_gcu_available", lambda: True)
    accelerator.set_accelerator(accelerator.GCUAccelerator())

    assert accelerator.device_type() == "cuda"
    assert accelerator.process_group_backend() == "eccl"
    assert accelerator.weight_update_backend() == "eccl"
    assert accelerator.process_group_backend("gloo") == "gloo"
    assert accelerator.weight_update_backend("gloo") == "gloo"


@pytest.mark.unit
def test_gcu_backend_capabilities_skip_cuda_only_kernels():
    backend = accelerator.GCUAccelerator()

    assert backend.supports("nvml_affinity") is False
    assert backend.supports("requires_cpu_initialization") is False
    for capability in ("triton_kernels", "sglang_fp8_utils", "cuda_int4_extension", "strict_fp32_logits"):
        assert backend.supports(capability) is False


@pytest.mark.unit
def test_gcu_backend_is_selected_when_available(monkeypatch):
    from slime.utils.accelerator import gcu as gcu_backend

    monkeypatch.setenv("SLIME_ACCELERATOR", "gcu")
    monkeypatch.setattr(accelerator, "is_gcu_available", lambda: True)
    monkeypatch.setattr(gcu_backend, "is_gcu_available", lambda: True)
    monkeypatch.setattr(accelerator, "_cuda_available", lambda: False)

    assert accelerator.get_accelerator().name == "gcu"


@pytest.mark.unit
def test_gcu_availability_handles_missing_runtime(monkeypatch):
    from slime.utils.accelerator import gcu as gcu_backend

    monkeypatch.setenv("SLIME_ACCELERATOR", "gcu")
    monkeypatch.setattr(gcu_backend, "_RUNTIME_IMPORTED", False)
    monkeypatch.setattr(gcu_backend, "_RUNTIME_CHECKED", False)
    monkeypatch.setattr(gcu_backend, "_import_torch_gcu", lambda: False)

    assert gcu_backend.is_gcu_available() is False


@pytest.mark.unit
def test_gcu_bootstrap_imports_runtime_once(monkeypatch):
    from slime.utils.accelerator import gcu as gcu_backend

    imports = []
    monkeypatch.setattr(gcu_backend, "_RUNTIME_IMPORTED", False)
    monkeypatch.setattr(gcu_backend, "_RUNTIME_CHECKED", False)

    def fake_import():
        imports.append("torch_gcu")
        gcu_backend._RUNTIME_IMPORTED = True
        return True

    monkeypatch.setattr(gcu_backend, "_import_torch_gcu", fake_import)

    assert gcu_backend.bootstrap_torch_gcu() is True
    assert gcu_backend.bootstrap_torch_gcu() is True
    assert imports == ["torch_gcu"]
