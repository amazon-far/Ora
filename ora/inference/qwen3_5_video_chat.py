"""Decode assistant text and prepare video inputs for stateful chat."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import partial

import torch

from ora.data.types import Content, ReasoningContent, TextContent, VideoContent
from ora.data.video_fps import frames_in_interval, select_fps
from ora.inference.chat_video_sampling import plan_chat_video


def parse_assistant_content(raw: str) -> list[Content]:
    """Preserve an assistant's answer and complete or partial reasoning."""
    if not raw.startswith("<think>"):
        return [TextContent(type="text", text=raw)]
    reasoning, closing, answer = raw[len("<think>") :].partition("</think>")
    content: list[Content] = [ReasoningContent(type="reasoning", text=reasoning)]
    if closing:
        content.append(TextContent(type="text", text=answer))
    return content


class StableTextDecoder:
    """Emit append-only text and flush the tokenizer's canonical final output."""

    def __init__(self, tokenizer, *, thinking: bool = False) -> None:
        from tokenizers.decoders import DecodeStream

        self.tokenizer = tokenizer
        self._decoder = DecodeStream(skip_special_tokens=False)
        self._thinking = thinking
        self._ids: list[int] = []
        self._emitted = ""

    def push(self, token_id: int) -> str:
        """Return stable text for one generated token."""
        self._ids.append(token_id)
        prefix = "<think>\n" if self._thinking and len(self._ids) == 1 else ""
        text = self._decoder.step(self.tokenizer.backend_tokenizer, token_id)
        delta = prefix + ("" if text is None else text)
        self._emitted += delta
        return delta

    def finish(self) -> str:
        """Flush terminal bytes without changing text already emitted."""
        prefix = "<think>\n" if self._thinking and self._ids else ""
        final = prefix + self.tokenizer.decode(self._ids, skip_special_tokens=False)
        if not final.startswith(self._emitted):
            raise RuntimeError("incremental tokenizer output differs from canonical final decoding")
        delta = final[len(self._emitted) :]
        self._emitted = final
        return delta


def decode_chat_video(
    path: str,
    cfg,
    *,
    token_budget: int = 16_384,
    fps: float | None = None,
    max_decoded_bytes: int | None = None,
    strict_video_token_budget: bool = False,
    max_frames: int | None = None,
    max_fps: float | None = None,
    max_resolution: Sequence[int] | None = None,
    tokens_per_timestamp: int = 0,
) -> VideoContent:
    """Decode a local upload with presentation timestamps and budgeted frame sampling.

    Args:
        path: Uploaded video file.
        cfg: Model configuration providing the training video token estimator.
        token_budget: Maximum processed video vision tokens.
        fps: Optional explicit sampling rate.
        max_decoded_bytes: Optional source-resolution frame allocation limit.
        strict_video_token_budget: Uniformly sample the largest frame count whose
            processed video fits ``token_budget``.
        max_frames: Optional strict-sampling ceiling when fitting a rendered prompt.
        max_fps: Optional strict-sampling rate ceiling, with at least one frame per clip.
        max_resolution: Optional strict-sampling (width, height) box before tokenization.
        tokens_per_timestamp: Estimated timestamp and delimiter tokens per temporal patch.

    Returns:
        Bound video content with timestamps relative to the beginning of the clip.
    """
    from torchcodec.decoders import VideoDecoder

    decoder = VideoDecoder(path, device="cpu")
    meta = decoder.metadata
    duration, source_fps = meta.duration_seconds, meta.average_fps
    stream_start = meta.begin_stream_seconds
    if duration is None or not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"{path}: the video must have a finite positive duration")
    if stream_start is None or not math.isfinite(stream_start):
        raise ValueError(f"{path}: the video must have a finite stream start")
    if source_fps is None or not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError(f"{path}: the video must have a finite positive average frame rate")
    if max_frames is not None and (type(max_frames) is not int or max_frames < 1):
        raise ValueError("max_frames must be a positive integer")
    if any(cap is not None for cap in (max_frames, max_fps, max_resolution)) and not strict_video_token_budget:
        raise ValueError("video sampling caps require strict video token-budget sampling")
    if max_fps is not None and (type(max_fps) not in (int, float) or not math.isfinite(max_fps) or max_fps <= 0):
        raise ValueError("max_fps must be a positive finite number")
    resize_to = None
    if strict_video_token_budget:
        if fps is not None:
            raise ValueError("strict video token-budget sampling does not accept an explicit fps")
        plan = plan_chat_video(
            cfg.video_token_estimator(),
            stream_start=stream_start,
            duration=duration,
            source_fps=source_fps,
            width=meta.width,
            height=meta.height,
            token_budget=token_budget,
            source_frame_count=meta.num_frames,
            max_decoded_bytes=max_decoded_bytes,
            max_frames=max_frames,
            max_fps=max_fps,
            max_resolution=max_resolution,
            tokens_per_timestamp=tokens_per_timestamp,
        )
        frame_count, resize_to = plan.frames, plan.resize_to
        fps = frame_count / duration
    else:
        if fps is None:
            fps = select_fps(
                start_sec=0.0,
                end_sec=duration,
                source_fps=source_fps,
                estimate_tokens=partial(cfg.video_token_estimator().video_tokens, height=meta.height, width=meta.width),
                token_budget=token_budget,
            )
        if not math.isfinite(fps) or fps <= 0 or fps > source_fps:
            raise ValueError(f"sampling fps must be positive and at most the source fps ({source_fps}), got {fps}")
        frame_count = frames_in_interval(stream_start, stream_start + duration, fps)
    decoded_bytes = frame_count * 3 * meta.height * meta.width
    if max_decoded_bytes is not None and decoded_bytes > max_decoded_bytes:
        raise ValueError(f"video requires {decoded_bytes} decoded bytes, exceeding limit {max_decoded_bytes}")
    if strict_video_token_budget and frame_count == meta.num_frames:
        # A time computed at a frame boundary can round into the preceding frame.
        batch = decoder.get_frames_in_range(0, frame_count)
    else:
        if not strict_video_token_budget:
            times = [stream_start + index / fps for index in range(frame_count)]
        elif frame_count == 1:
            times = [stream_start + duration / 2]
        else:
            final_time = stream_start + duration - 1 / source_fps
            interval = (final_time - stream_start) / (frame_count - 1)
            times = [stream_start + index * interval for index in range(frame_count)]
        batch = decoder.get_frames_played_at(seconds=times)
    if strict_video_token_budget:
        if batch.data.shape[0] != frame_count or batch.pts_seconds.numel() != frame_count:
            raise RuntimeError(
                f"torchcodec returned {batch.data.shape[0]} frames and {batch.pts_seconds.numel()} timestamps "
                f"for {frame_count} requested frames"
            )
        actual_decoded_bytes = batch.data.numel() * batch.data.element_size()
        if max_decoded_bytes is not None and actual_decoded_bytes > max_decoded_bytes:
            raise ValueError(f"video decoded to {actual_decoded_bytes} bytes, exceeding limit {max_decoded_bytes}")
    frames = batch.data
    if resize_to is not None and tuple(frames.shape[-2:]) != resize_to:
        from torchvision.transforms.v2.functional import InterpolationMode, resize

        # Apply the input cap; the native processor owns the final grid.
        frames = resize(frames, list(resize_to), interpolation=InterpolationMode.BICUBIC, antialias=True)
    timestamps = (batch.pts_seconds - stream_start).to(torch.float32)
    # The frame displayed at the clip boundary can begin just before that boundary.
    timestamps[0].clamp_(min=0.0)
    return {
        "type": "video",
        "window": (float(stream_start), float(stream_start + duration)),
        "url": path,
        "frames": frames,
        "timestamps": timestamps,
        "fps": fps,
    }


def eviction_step_ranges(step_ids: torch.Tensor, preserved: torch.Tensor) -> list[tuple[int, int, bool]]:
    """Partition a CPU token stream into steps with homogeneous K/V lifetimes."""
    if step_ids.ndim != 1 or preserved.shape != step_ids.shape or not step_ids.numel():
        raise ValueError("eviction step IDs and preserved flags must be matching nonempty vectors")
    if step_ids.device.type != "cpu" or preserved.device.type != "cpu":
        raise ValueError("eviction step ranges must be derived from CPU metadata")
    if bool((step_ids[1:] < step_ids[:-1]).any()):
        raise ValueError("eviction steps must be nondecreasing")
    boundaries = [0, *((step_ids[1:] != step_ids[:-1]).nonzero().flatten() + 1).tolist(), step_ids.numel()]
    ranges = []
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        if not bool((preserved[start:end] == preserved[start]).all()):
            raise ValueError("native video chat requires homogeneous preserved flags within each eviction step")
        ranges.append((start, end, bool(preserved[start])))
    return ranges
