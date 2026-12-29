"""CPU checks for the device helper and the slot constraint used by native inference."""

import json

import pytest
import torch

from ora.inference.native import NativeOraPolicy, _SlotConstraint, _TextVocabulary
from ora.utils.device import get_default_device, resolve_device


@pytest.mark.cpu
def test_explicit_device_wins_over_auto():
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(None) == get_default_device()
    assert resolve_device("auto") == get_default_device()


@pytest.mark.cpu
def test_unavailable_accelerator_is_refused(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda")


@pytest.mark.cpu
def test_slot_constraint_allows_only_the_current_slot():
    processor = _SlotConstraint(prompt_len=3, allowed_per_slot=[[4, 5], [6]])
    scores = torch.zeros(1, 8)
    first = processor(torch.zeros(1, 3, dtype=torch.long), scores)
    assert torch.isfinite(first).nonzero()[:, 1].tolist() == [4, 5]
    second = processor(torch.zeros(1, 4, dtype=torch.long), scores)
    assert torch.isfinite(second).nonzero()[:, 1].tolist() == [6]


@pytest.mark.cpu
def test_text_vocabulary_hides_action_tokens():
    scores = _TextVocabulary(5)(torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, 8))
    assert torch.isfinite(scores).nonzero()[:, 1].tolist() == [0, 1, 2, 3, 4]


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("config", "precision"),
    [
        ({"ora_precision": "fp8"}, "fp8"),
        ({"ora_precision": "nvfp4"}, "mixed"),
        ({"quantization_config": {"quant_algo": "NVFP4_AWQ"}}, "mixed"),
        ({"quantization_config": {"quant_method": "fp8"}}, "quantized"),
    ],
)
def test_non_bf16_checkpoint_is_refused(tmp_path, monkeypatch, config, precision):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5", **config}))
    monkeypatch.setattr("ora.inference.qwen3_5_trt_chat._load_chat_cfg", _fail_if_reached)

    with pytest.raises(ValueError, match=f"BF16.*{precision}"):
        NativeOraPolicy(tmp_path, device="cpu")


@pytest.mark.cpu
def test_bf16_checkpoint_passes_the_precision_guard(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    monkeypatch.setattr("ora.inference.qwen3_5_trt_chat._load_chat_cfg", _fail_if_reached)

    with pytest.raises(RuntimeError, match="reached loader"):
        NativeOraPolicy(tmp_path, device="cpu")


def _fail_if_reached(checkpoint):
    raise RuntimeError("reached loader")
