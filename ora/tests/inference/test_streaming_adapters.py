"""The WebSocket protocol still accepts video even though HTTP chat is image-only."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ora.inference import qwen3_5_video_chat
from ora.inference.streaming.adapters import Qwen35AdapterObservationEncoder
from ora.inference.streaming.backend import StreamingChat
from ora.robot.protocol import ChatAttachment

pytestmark = pytest.mark.cpu


def test_video_attachment_uses_remaining_context_and_sampling_options(monkeypatch):
    frames = torch.zeros((2, 3, 8, 8), dtype=torch.uint8)

    def decode(path, cfg, **kwargs):
        assert Path(path).read_bytes() == b"video"
        assert kwargs["max_fps"] == 3 and kwargs["max_resolution"] == [64, 64]
        assert kwargs["token_budget"] == 28 and kwargs["strict_video_token_budget"]
        return {"type": "video", "url": path, "frames": frames}

    def prepare(obs, *, enable_thinking):
        content = obs.messages[0]["content"]
        assert enable_thinking and content[-1]["text"] == "what happened?"
        if len(content) == 1:
            return {"input_ids": torch.arange(4)}
        assert content[0]["frames"] is frames and "url" not in content[0]
        return {"input_ids": torch.arange(12)}

    monkeypatch.setattr(qwen3_5_video_chat, "decode_chat_video", decode)
    adapter = SimpleNamespace(
        cfg=SimpleNamespace(max_token_len=64, eviction=True, video_token_estimator=lambda: None),
        processor=SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda *args, **kwargs: [1])),
        prepare_text_prefix=prepare,
    )
    encoder = Qwen35AdapterObservationEncoder(
        adapter, SimpleNamespace(state={}), camera_keys=(), embodiment_id="test", device="cpu"
    )
    upload = ChatAttachment("video", "clip.mp4", b"video", max_fps=3, max_resolution=(64, 64))
    chat = StreamingChat("what happened?", attachment=upload)
    assert encoder.prepare_media_chat(chat, prompt=None, token_budget=32)["input_ids"].numel() == 12
