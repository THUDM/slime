"""Exercise the Qwen multimodal processor shipped in the slime image, without model weights."""

import asyncio
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

NUM_GPUS = 0
NATIVE = "<|vision_start|><|image_pad|><|vision_end|>"


@pytest.fixture(scope="module")
def processor(tmp_path_factory):
    from sglang.srt.multimodal.processors import qwen_vl
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs
    from tokenizers import Tokenizer, decoders, models
    from transformers import (
        PreTrainedTokenizerFast,
        Qwen2VLImageProcessor,
        Qwen3_5Config,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    # PR CI runs against a published image. Exercise the proposed patch on a
    # temporary copy, or use the installed processor if it is already patched.
    root = tmp_path_factory.mktemp("sglang")
    target = root / "python/sglang/srt/multimodal/processors/qwen_vl.py"
    target.parent.mkdir(parents=True)
    shutil.copyfile(qwen_vl.__file__, target)
    patch = Path(__file__).resolve().parents[1] / "docker/patch/latest/sglang-qwen-image-placeholder.patch"
    reverse = subprocess.run(["git", "apply", "--reverse", "--check", patch], cwd=root, capture_output=True)
    processor_class = qwen_vl.QwenVLImageProcessor
    if reverse.returncode:
        subprocess.run(["git", "apply", patch], cwd=root, check=True)
        spec = importlib.util.spec_from_file_location(qwen_vl.__name__, target)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        processor_class = module.QwenVLImageProcessor

    special = ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>"]
    vocab = {token: i for i, token in enumerate(["[UNK]", "<", "image", ">", *special])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", additional_special_tokens=special
    )
    tokenizer.add_tokens(["<", "image", ">"])
    hf = Qwen3VLProcessor(
        tokenizer=tokenizer,
        image_processor=Qwen2VLImageProcessor(patch_size=16),
        video_processor=Qwen3VLVideoProcessor(patch_size=16),
    )
    config = Qwen3_5Config(
        vision_start_token_id=vocab[special[0]],
        image_token_id=vocab[special[1]],
        vision_end_token_id=vocab[special[2]],
        video_token_id=vocab[special[3]],
    )
    args = ServerArgs(
        model_path="dummy", mm_process_config={}, mm_feature_transport="cpu", mm_preprocess_cache_size_mb=0
    )
    publish(args, role="test")
    try:
        proc = processor_class(config, args, hf, None)
        try:
            yield proc, tokenizer
        finally:
            proc.shutdown()
    finally:
        reset_context()


@pytest.mark.parametrize("as_ids", [False, True])
@pytest.mark.parametrize("text", ["<image>" + NATIVE, NATIVE + "<image>"])
def test_literal_image_text(processor, text, as_ids):
    from sglang.srt.managers.io_struct import GenerateReqInput

    proc, tokenizer = processor
    ids = tokenizer.encode(text, add_special_tokens=False)
    images = [Image.new("RGB", (64, 64))]
    request = (
        GenerateReqInput(input_ids=ids, image_data=images)
        if as_ids
        else GenerateReqInput(text=text, image_data=images)
    )
    result = asyncio.run(proc.process_mm_data_async(images, ids if as_ids else text, request))
    assert len(result.mm_items) == 1
    ((start, end),) = result.mm_items[0].offsets
    assert result.input_ids[start : end + 1] == [proc.IM_TOKEN_ID] * (end - start + 1)
    assert result.input_ids[:start] + [proc.IM_TOKEN_ID] + result.input_ids[end + 1 :] == ids
    assert proc._normalize_prompt_for_fast_path(text, 1) == text


def test_raw_generate_image_shorthand(processor):
    proc, _ = processor
    assert proc._normalize_prompt_for_fast_path("<image>", 1) == NATIVE
    assert proc._normalize_prompt_for_fast_path(NATIVE + "<image>", 2) == NATIVE * 2


def test_subclass_image_placeholder(processor, monkeypatch):
    from sglang.srt.multimodal.processors.base_processor import MultimodalSpecialTokens

    proc, tokenizer = processor
    # PaddleOCR-VL replaces the token table after Qwen's constructor returns.
    native = "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>"
    tokens = MultimodalSpecialTokens(image_token=native).build(None)
    monkeypatch.setattr(proc, "mm_tokens", tokens)
    ids = tokenizer.encode(native, add_special_tokens=False)
    assert proc._mm_tokens_for_prompt(ids, 1) is tokens
    assert proc._normalize_prompt_for_fast_path(native + "<image>", 1) == native + "<image>"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
