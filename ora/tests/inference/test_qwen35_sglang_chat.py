"""Pin the image-only SGLang request and the launcher readiness contract."""

import base64
import hashlib
import io
import json
import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from ora.inference.checkpoint import _load_chat_cfg
from ora.inference.qwen3_5_chat_server import ChatServerCfg, create_app
from ora.inference.qwen3_5_sglang_chat import OraTextLogitProcessor, _image_request

pytestmark = pytest.mark.cpu


def test_multimodal_prefix_preserves_images_and_position_ids():
    adapter = SimpleNamespace(
        _hf_config=SimpleNamespace(image_token_id=4, vision_config=SimpleNamespace(spatial_merge_size=2)),
        _image_stats=((0, 0, 0), (1, 1, 1)),
    )
    ids = torch.tensor([1, 4, 2, 4, 3])
    positions = torch.tensor([[9, 10, 11, 12, 13], [9, 13, 11, 14, 13], [9, 14, 11, 15, 13]])
    prepared = {
        "input_ids": ids,
        "position_ids": positions,
        "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2]]),
        "pixel_values": torch.arange(8, dtype=torch.uint8)[:, None].expand(-1, 3),
    }
    request = _image_request(prepared, adapter, device="cpu")
    assert request["input_ids"] == ids.tolist()
    assert request["mrope_positions"] == (positions - 9).tolist()
    (image,) = request["image_data"]
    assert image["image_grid_thw"].tolist() == [[1, 2, 2], [1, 2, 2]]
    assert torch.equal(image["pixel_values"][:, 0], torch.arange(8, dtype=torch.bfloat16) / 255)


def test_action_tokens_are_masked_for_each_row():
    logits = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    masked = OraTextLogitProcessor()(logits, [{"text_vocabulary_size": 2}, {"text_vocabulary_size": 3}])
    assert masked.argmax(-1).tolist() == [1, 2]
    assert torch.isneginf(masked[0, 2:]).all() and torch.isneginf(masked[1, 3:]).all()


def test_health_identifies_server_process_and_preserves_status():
    app = create_app(SimpleNamespace(), ChatServerCfg(model_name="tiny-chat"))
    with TestClient(app) as client:
        status = {"model": "tiny-chat", "busy": False}
        assert client.get("/status").json() == status
        assert client.get("/health").json() == {**status, "pid": os.getpid()}


@pytest.mark.parametrize(
    "defect,error,message",
    [
        (None, None, None),
        ("hash", ValueError, "SHA-256"),
        ("root", ValueError, "checkpoint-root"),
        ("class", TypeError, "Qwen3_5ActionModelCfg"),
        ("arch", ValueError, "colocated model/tokenizer"),
    ],
)
def test_checkpoint_sidecar_integrity(tmp_path, defect, error, message):
    from ora.models.qwen3_5_action.config import Qwen3_5ActionModelCfg

    raw = Qwen3_5ActionModelCfg(eviction=True, action_protocol="direct_action_v1").model_dump(mode="json")
    raw["arch_source"] = "Qwen/Qwen3.5-9B" if defect == "arch" else "."
    if defect == "class":
        raw["class_path"] = "ora.models.qwen3_5.vlm_model:Qwen3_5ModelCfg"
    sidecar = tmp_path / "one_model_config.json"
    sidecar.write_text(json.dumps(raw))
    metadata = {"path": sidecar.name, "sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest()}
    if defect == "hash":
        metadata["sha256"] = "0" * 64
    elif defect == "root":
        outside = tmp_path.parent / f"{tmp_path.name}-outside.json"
        sidecar.rename(outside)
        sidecar.symlink_to(outside)
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "text_config": {}, "one_model_native_config": metadata})
    )
    with pytest.raises(error, match=message) if defect else nullcontext():
        cfg = _load_chat_cfg(tmp_path)
    if not defect:
        assert cfg.arch_source == str(tmp_path.resolve())
        assert cfg.pretrained is None
        assert cfg.eviction


def _png_part():
    with io.BytesIO() as buf:
        Image.new("RGB", (2, 2), "red").save(buf, format="PNG")
        data = base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}


def _request(content, **kwargs):
    return dict(model="qwen3.5", messages=[dict(role="user", content=content)], **kwargs)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("image", [False, True])
def test_text_and_image_requests(stream, image):
    def prepare(obs, **kwargs):
        parts = obs.messages[0]["content"]
        assert parts[-1] == {"type": "text", "text": "question"}
        if image:
            assert parts[0]["image"].getpixel((0, 0)) == (255, 0, 0)
        return {"input_ids": torch.tensor([1, 2])}

    def generate(obs, **kwargs):
        yield "answer"

    engine = SimpleNamespace(
        adapter=SimpleNamespace(prepare_text_prefix=prepare),
        stream_text_deltas=generate,
        complete_text_deltas=generate,
        last_diagnostics=dict(
            finish_reason="stop", generated_tokens=1, prefill_seconds=0, decode_seconds=0, cache_reused=False
        ),
    )
    content = [_png_part(), {"type": "text", "text": "question"}] if image else "question"
    with TestClient(create_app(engine, ChatServerCfg(max_decoded_bytes=12))) as client:
        response = client.post("/v1/chat/completions", json=_request(content, stream=stream))
        assert response.status_code == 200
        if stream:
            assert '"content": "answer"' in response.text and response.text.endswith("data: [DONE]\n\n")
        else:
            assert response.json()["choices"][0]["message"]["content"] == "answer"


@pytest.mark.parametrize(
    "payload,status",
    [
        (_request([{"type": "video_url", "video_url": {"url": "file:///clip.mp4"}}]), 400),
        (_request("text", media_io_kwargs={"video": {"num_frames": 0}}), 400),
        (_request([_png_part(), _png_part()]), 413),
    ],
)
def test_chat_rejects_video_and_oversized_images_before_inference(payload, status):
    with TestClient(create_app(SimpleNamespace(), ChatServerCfg(max_decoded_bytes=12))) as client:
        assert client.post("/v1/chat/completions", json=payload).status_code == status


def test_image_evaluation_command_parses(tmp_path, monkeypatch):
    import sys

    from scripts.eval import run_image_lmms
    from scripts.serve_qwen35_chat import parse_args

    (tmp_path / "ora_config.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", ["lmms", "--backend", "sglang", "--checkpoint", str(tmp_path)])
    command = run_image_lmms.server_command(run_image_lmms.parse_args(), tmp_path, os.environ.copy(), tmp_path)
    args = parse_args(list(map(str, command[2:])))
    assert args.checkpoint == tmp_path
    assert args.backend == "sglang"
