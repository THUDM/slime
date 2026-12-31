"""CPU tests for the raw Megatron-to-HF GLM exporter. No Ray or SGLang server."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

NUM_GPUS = 0
BASE = "slime.backends.megatron_utils"
ROOT = Path(__file__).resolve().parents[1] / BASE.replace(".", "/")
QUANTIZER = ROOT / "megatron_to_hf/processors/quantizer_fp8.py"
CONFIG = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
DSA = ("q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "o_proj")


def key(proj, layer=3):
    return f"model.language_model.layers.{layer}.self_attn.{proj}.weight"


def load_quantizer():
    # Exercise the real dispatcher and scale naming, replacing only the GPU kernel and runtime imports.
    def cast(weight, shape):
        assert shape == [128, 128]
        return weight.to(torch.float8_e4m3fn), torch.ones(1, 1)

    services = {
        f"{BASE}.kernels.fp8_kernel": SimpleNamespace(blockwise_cast_to_fp8_triton=cast),
        f"{BASE}.sglang": SimpleNamespace(
            should_deepgemm_weight_requant_ue8m0=False, quant_weight_ue8m0=None, transform_scale_ue8m0=None
        ),
    }
    spec = importlib.util.spec_from_file_location(BASE + ".megatron_to_hf.processors.quantizer_fp8", QUANTIZER)
    q = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, services):
        spec.loader.exec_module(q)
    return q


class TestGlm53FP8Sync(unittest.TestCase):
    def setUp(self):
        self.export = load_quantizer().quantize_params_fp8
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.args = SimpleNamespace(model_name="glm5_next", hf_checkpoint=folder.name)
        self.index = Path(folder.name) / "model.safetensors.index.json"
        self.weights = {key(p): torch.full((128, 128), i + 1, dtype=torch.bfloat16) for i, p in enumerate(DSA)}
        names = [*self.weights, *(k + "_scale_inv" for k in self.weights), *(key("o_proj", i) for i in range(3))]
        self.index.write_text(json.dumps({"weight_map": dict.fromkeys(names, "shard.safetensors")}))

    def test_inferred_model_name_through_exporter(self):
        # Mount the source packages without running Megatron or HF runtime initialization.
        modules = {f"{BASE}.megatron_to_hf.processors.quantizer_fp8": load_quantizer()}
        for name, path in ((BASE, ROOT), (f"{BASE}.hf_to_megatron", ROOT / "hf_to_megatron")):
            modules[name] = ModuleType(name)
            modules[name].__path__ = [str(path)]

        # The actor passes the HF config class name separately when --model-name is omitted.
        args = SimpleNamespace(
            model_name=None, hf_checkpoint=self.args.hf_checkpoint, q_lora_rank=1536, vocab_size=154880
        )
        with patch.dict(sys.modules, modules):
            from slime.backends.megatron_utils.megatron_to_hf import convert_to_hf

            result = {}
            for proj in DSA:
                raw = f"module.module.language_model.decoder.layers.3.self_attention.{proj}.weight"
                result.update(convert_to_hf(args, "glm5nextconfig", raw, self.weights[key(proj)], CONFIG))
            raw = "module.module.language_model.decoder.layers.0.self_attention.o_proj.weight"
            kda = torch.ones(128, 128, dtype=torch.bfloat16)
            result.update(convert_to_hf(args, "glm5nextconfig", raw, kda, CONFIG))

        self.assertIsNone(args.model_name)
        self.assertIs(result.pop(key("o_proj", 0)), kda)
        self.assertEqual(set(result), set(self.weights) | {name + "_scale_inv" for name in self.weights})
        for name in self.weights:
            self.assertEqual(result[name].dtype, torch.float8_e4m3fn)

    def test_paired_projections_in_either_order(self):
        for group in (DSA[:2], DSA[1::-1], DSA[2:3], DSA[3:]):
            raw = f"module.module.language_model.decoder.layers.3.self_attention.{group[-1]}.weight"
            result = self.export(self.args, raw, [(key(p), self.weights[key(p)]) for p in group], CONFIG)
            self.assertEqual([k for k, _ in result], [name for p in group for name in (key(p), key(p) + "_scale_inv")])
            for p in group:
                weight = dict(result)[key(p)]
                self.assertEqual(weight.dtype, torch.float8_e4m3fn)
                self.assertTrue(torch.equal(weight.float(), self.weights[key(p)].float()))
                self.assertEqual(dict(result)[key(p) + "_scale_inv"].dtype, torch.float32)

    def test_kda_output_and_empty_pair(self):
        self.assertEqual(self.export(self.args, "pending", [], CONFIG), [])
        for i in range(3):
            weight = torch.ones(8, 8, dtype=torch.bfloat16)
            raw = f"module.module.decoder.layers.{i}.self_attention.o_proj.weight"
            out = self.export(self.args, raw, [(key("o_proj", i), weight)], CONFIG)
            self.assertEqual(len(out), 1)
            self.assertIs(out[0][1], weight)

    def test_glm_expert_wrapper_and_other_model(self):
        raw = "module.module.language_model.decoder.layers.3.mlp.experts.linear_fc2.weight0"
        name = "model.language_model.layers.3.mlp.experts.0.down_proj.weight"
        params = [(name, torch.ones(128, 128, dtype=torch.bfloat16))]
        self.assertEqual([n for n, _ in self.export(self.args, raw, params, CONFIG)], [name, name + "_scale_inv"])
        other = SimpleNamespace(model_name="llama", hf_checkpoint=self.args.hf_checkpoint)
        plain = raw.replace(".language_model.", ".")
        self.assertEqual([n for n, _ in self.export(other, plain, params, CONFIG)], [name, name + "_scale_inv"])
        projection = [(key("o_proj"), self.weights[key("o_proj")])]
        raw = "module.module.language_model.decoder.layers.3.self_attention.o_proj.weight"
        self.assertIs(self.export(other, raw, projection, CONFIG), projection)

    def test_checkpoint_specific_scales_and_no_index(self):
        name = key("o_proj")
        params = [(name, self.weights[name])]
        self.assertEqual(len(self.export(self.args, "proj", params, CONFIG)), 2)
        with tempfile.TemporaryDirectory() as other:
            reader = Mock(return_value=SimpleNamespace(weight_map={name: "model.safetensors"}))
            args = SimpleNamespace(model_name="glm5_next", hf_checkpoint=other)
            with patch.dict(sys.modules, {BASE + ".hf_to_megatron.common": SimpleNamespace(SafetensorReader=reader)}):
                for _ in range(2):
                    self.assertEqual(len(self.export(args, "proj", params, CONFIG)), 1)
            reader.assert_called_once_with(other)


if __name__ == "__main__":
    unittest.main()
