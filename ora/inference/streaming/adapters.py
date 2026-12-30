"""Checkpoint-native observation, media and action conversion for streaming servers."""

from __future__ import annotations

import io
import logging
import math
import tempfile
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from ora.data.norm_stats import EmbodimentNormStats
from ora.data.types import BaseAction, BaseObservation, ImageContent, Message, RobotStateContent, TextContent
from ora.inference.chat_video_sampling import DEFAULT_MAX_DECODED_BYTES
from ora.inference.streaming.backend import StreamingChat, StreamingObservation
from ora.inference.streaming.image_resize import install_exact_cuda_resize, resize_bicubic_antialias_uint8
from ora.models.base_adapter import FMVLAAdapter
from ora.models.qwen3_5.mrope import compute_mrope_positions
from ora.models.qwen3_vl.vision_utils import normalize_uint8_pixels


@dataclass
class PreparedTurn:
    """One turn's prompt tokens (host), relative M-RoPE positions (host) and normalized media (GPU)."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    pixel_values: torch.Tensor | None
    image_grid_thw: torch.Tensor | None
    video: dict | None = None
    reply_start_token_id: int | None = None
    prefix: tuple = ()  # media chat: the earlier K/V lifetime segments, each (PreparedTurn, kept), fed before this one


def _direct_reply_start(ids: torch.Tensor, tokenizer) -> int:
    """Leave the last token of Qwen's closed reasoning block for the forced text route."""
    suffix = tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    if ids[-len(suffix) :].tolist() != suffix:
        raise ValueError("direct reply prefix must end with the native empty reasoning block")
    return suffix[-1]


@dataclass(frozen=True)
class _ObservationLayout:
    prefix_input_ids: torch.Tensor
    suffix_input_ids: torch.Tensor
    prefix_mm_token_type_ids: torch.Tensor
    suffix_mm_token_type_ids: torch.Tensor
    image_grid_thw: torch.Tensor


class _DeviceAnchor(torch.nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.empty((), device=device), requires_grad=False)


_LOGGER = logging.getLogger(__name__)


class Qwen35AdapterObservationEncoder:
    """Reuse the Qwen3.5 action adapter's training-format lowering and tokenization."""

    def __init__(
        self,
        adapter: Any,
        norm_stats: EmbodimentNormStats,
        *,
        camera_keys: Sequence[str],
        embodiment_id: str,
        device: torch.device | str,
        enable_promptless_fast_path: bool = False,
    ) -> None:
        self._adapter = adapter
        self._state_stats = norm_stats.state
        self._camera_keys = tuple(camera_keys)
        self._embodiment_id = embodiment_id
        self._device = torch.device(device)
        self._enable_promptless_fast_path = enable_promptless_fast_path
        self._anchor = _DeviceAnchor(torch.device("cpu") if enable_promptless_fast_path else self._device)
        self._observation_layouts: OrderedDict[tuple[Any, ...], _ObservationLayout] = OrderedDict()
        # Per camera shape, the CUDA path verified identical to the CPU processor: a direct-layout route
        # (grid and patch geometry), "processor" for the processor on CUDA tensors, or "cpu".
        self._cuda_image_shapes: dict[tuple[int, ...], Any] = {}
        self._positions: OrderedDict[tuple, torch.Tensor] = OrderedDict()
        self._image_executor = (
            ThreadPoolExecutor(
                max_workers=len(self._camera_keys),
                thread_name_prefix="qwen35-image",
            )
            if enable_promptless_fast_path
            else None
        )
        # Processor kwargs depend only on static processor configuration; merging validates them anew.
        self._image_kwargs: dict[str, Any] | None = None

    def _state_text(self, observation: StreamingObservation) -> str:
        norm = FMVLAAdapter._normalize(
            observation.state,
            self._adapter.cfg.state_norm_type,
            self._state_stats,
        )
        state = self._adapter._state_tokenizer.encode(norm)
        return f"State: {state};"

    def _observation_content(self, observation: StreamingObservation) -> list:
        """Build the camera and state prefix shared by robot and uploaded-media turns."""
        if len(observation.images) != len(self._camera_keys):
            raise ValueError(
                f"observation has {len(observation.images)} images; "
                f"expected {len(self._camera_keys)} for {self._camera_keys}"
            )
        content = []
        for camera_key, image in zip(self._camera_keys, observation.images, strict=True):
            content.append(TextContent(type="text", text=f"{camera_key}: "))
            content.append(ImageContent(type="image", image=Image.fromarray(image), key=camera_key))
        if observation.proprioception_enabled:
            content.append(
                RobotStateContent(type="robot_state", state=torch.tensor(observation.state), stats=self._state_stats)
            )
        return content

    @staticmethod
    def _find_unique_span(sequence: torch.Tensor, subsequence: torch.Tensor) -> tuple[int, int] | None:
        width = subsequence.numel()
        matches = [
            start
            for start in range(sequence.numel() - width + 1)
            if torch.equal(sequence[start : start + width], subsequence)
        ]
        if len(matches) != 1:
            return None
        return matches[0], matches[0] + width

    @staticmethod
    def _observation_layout_key(observation: StreamingObservation, prompt: str | None) -> tuple[Any, ...]:
        return prompt, tuple(image.shape for image in observation.images)

    def _cache_observation_layout(
        self,
        observation: StreamingObservation,
        input_ids: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
        image_grid_thw: torch.Tensor,
        pixel_values: torch.Tensor,
        *,
        prompt: str | None,
    ) -> None:
        tokenizer = self._adapter.processor.tokenizer
        state_ids = torch.tensor(
            tokenizer.encode(self._state_text(observation), add_special_tokens=False),
            dtype=input_ids.dtype,
        )
        span = self._find_unique_span(input_ids, state_ids)
        state_marker = torch.tensor(tokenizer.encode("State:", add_special_tokens=False), dtype=input_ids.dtype)
        marker_span = self._find_unique_span(input_ids, state_marker)
        # The sensor state must be unambiguous even when the prompt quotes a different state value.
        if span is None or marker_span is None or span[0] != marker_span[0]:
            return
        start, end = span
        if torch.count_nonzero(mm_token_type_ids[start:end]).item() != 0:
            raise RuntimeError("state text overlaps multimodal token rows")
        parallel_pixels, parallel_grid = self._process_images(observation)
        if not torch.equal(parallel_pixels.to(pixel_values.device), pixel_values) or not torch.equal(
            parallel_grid, image_grid_thw
        ):
            raise RuntimeError("parallel observation image preprocessing changed processor output")
        key = self._observation_layout_key(observation, prompt)
        self._observation_layouts[key] = _ObservationLayout(
            prefix_input_ids=input_ids[:start].clone(),
            suffix_input_ids=input_ids[end:].clone(),
            prefix_mm_token_type_ids=mm_token_type_ids[:start].clone(),
            suffix_mm_token_type_ids=mm_token_type_ids[end:].clone(),
            image_grid_thw=image_grid_thw.clone(),
        )
        self._observation_layouts.move_to_end(key)
        while len(self._observation_layouts) > 8:
            self._observation_layouts.popitem(last=False)

    def _process_images(self, observation: StreamingObservation) -> tuple[torch.Tensor, torch.Tensor]:
        if self._image_executor is None:
            raise RuntimeError("observation image executor is disabled")
        processor = self._adapter.processor
        if self._image_kwargs is None:
            self._image_kwargs = processor._merge_kwargs(
                processor.valid_processor_kwargs,
                tokenizer_init_kwargs=processor.tokenizer.init_kwargs,
                return_tensors="pt",
            )["images_kwargs"]
        if self._device.type == "cuda":
            processed = [self._process_image_cuda(image) for image in observation.images]
        else:
            futures = [
                self._image_executor.submit(
                    processor.image_processor,
                    images=[Image.fromarray(image)],
                    **self._image_kwargs,
                )
                for image in observation.images
            ]
            processed = [future.result() for future in futures]
        return (
            torch.cat([item["pixel_values"] for item in processed], dim=0),
            torch.cat([item["image_grid_thw"].to(dtype=torch.long) for item in processed], dim=0),
        )

    def _process_image_cuda(self, image: np.ndarray) -> dict[str, torch.Tensor]:
        """Resize and patchify one HWC uint8 camera image on the GPU, identically to the CPU processor."""
        image_processor = self._adapter.processor.image_processor
        if not self._cuda_image_shapes:
            install_exact_cuda_resize(image_processor)
        shape = tuple(image.shape)
        route = self._cuda_image_shapes.get(shape)
        if route == "cpu" or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            return image_processor(images=[Image.fromarray(image)], **self._image_kwargs)
        # pinned staging + async copy: a pageable upload blocks this thread until the GPU (time-shared with the
        # scheduler process) runs it, which serializes concurrent robots' preparation
        staged = torch.empty(image.shape, dtype=torch.uint8, pin_memory=True)
        staged.numpy()[...] = image
        pixels = staged.to(self._device, non_blocking=True).permute(2, 0, 1)
        if isinstance(route, tuple):
            return self._patchify_cuda(pixels, *route)
        processed = image_processor(images=[pixels], device=self._device, **self._image_kwargs)
        processed = {
            "pixel_values": processed["pixel_values"],
            "image_grid_thw": processed["image_grid_thw"].to("cpu"),
        }
        if route is None:
            # Each new camera shape is checked once against the CPU processor. The direct layout replays the
            # processor's resize-and-patchify; whichever CUDA path matches exactly serves the shape from then on.
            reference = image_processor(images=[Image.fromarray(image)], **self._image_kwargs)

            def identical(candidate: dict[str, torch.Tensor]) -> bool:
                return torch.equal(candidate["pixel_values"].cpu(), reference["pixel_values"]) and torch.equal(
                    candidate["image_grid_thw"], reference["image_grid_thw"]
                )

            grid = reference["image_grid_thw"]
            direct_route = (grid.clone(), *self._patch_geometry(grid))
            if identical(self._patchify_cuda(pixels, *direct_route)):
                self._cuda_image_shapes[shape] = direct_route
            elif identical(processed):
                self._cuda_image_shapes[shape] = "processor"
            else:
                self._cuda_image_shapes[shape] = "cpu"
                _LOGGER.warning("CUDA image preprocessing differs from the CPU processor for %s; using CPU", shape)
                return reference
        return processed

    def _patch_geometry(self, grid: torch.Tensor) -> tuple[int, int, int]:
        processor = self._adapter.processor.image_processor
        patch = self._image_kwargs.get("patch_size") or processor.patch_size
        temporal = self._image_kwargs.get("temporal_patch_size") or processor.temporal_patch_size
        merge = self._image_kwargs.get("merge_size") or processor.merge_size
        return patch, temporal, merge

    @staticmethod
    def _patchify_cuda(
        pixels: torch.Tensor, grid: torch.Tensor, patch: int, temporal: int, merge: int
    ) -> dict[str, torch.Tensor]:
        """The processor's resize and patch layout for one channels-first uint8 image already on the GPU."""
        _, grid_h, grid_w = (int(value) for value in grid[0])
        resized = resize_bicubic_antialias_uint8(pixels, (grid_h * patch, grid_w * patch))
        frames = resized.unsqueeze(0).expand(temporal, -1, -1, -1)
        channels = frames.shape[1]
        patches = frames.reshape(
            1, temporal, channels, grid_h // merge, merge, patch, grid_w // merge, merge, patch
        ).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        return {
            "pixel_values": patches.reshape(grid_h * grid_w, channels * temporal * patch * patch),
            "image_grid_thw": grid,
        }

    def _finalize_prepared(self, *, input_ids_cpu, mm_token_type_ids, pixel_values, image_grid_thw_cpu):
        key = (mm_token_type_ids.numpy().tobytes(), tuple(image_grid_thw_cpu.reshape(-1).tolist()))
        pos = self._positions.get(key)
        if pos is None:
            pos = compute_mrope_positions(
                input_ids_cpu,
                mm_token_type_ids,
                image_grid_thw_cpu,
                spatial_merge_size=self._adapter._hf_config.vision_config.spatial_merge_size,
            )
            pos = (pos - pos.min()).reshape(3, -1).long()
            self._positions[key] = pos
            while len(self._positions) > 64:
                self._positions.popitem(last=False)
        mean, std = self._adapter._image_stats
        pixels = (
            None
            if not image_grid_thw_cpu.numel()
            else normalize_uint8_pixels(pixel_values.to(self._device, non_blocking=True), torch.bfloat16, mean, std)
        )
        if not image_grid_thw_cpu.numel():  # text-only chat follow-up
            return PreparedTurn(input_ids_cpu.long(), pos, None, None)
        return PreparedTurn(input_ids_cpu.long(), pos, pixels, image_grid_thw_cpu.long())

    def _prepare_observation_fast(self, observation: StreamingObservation, layout: _ObservationLayout) -> PreparedTurn:
        state_ids = torch.tensor(
            self._adapter.processor.tokenizer.encode(
                self._state_text(observation),
                add_special_tokens=False,
            ),
            dtype=torch.int32,
        )
        input_ids_cpu = torch.cat(
            (
                layout.prefix_input_ids,
                state_ids,
                layout.suffix_input_ids,
            )
        )
        mm_token_type_ids = torch.cat(
            (
                layout.prefix_mm_token_type_ids,
                torch.zeros(state_ids.numel(), dtype=layout.prefix_mm_token_type_ids.dtype),
                layout.suffix_mm_token_type_ids,
            )
        )
        pixel_values, image_grid_thw_cpu = self._process_images(observation)
        if not torch.equal(image_grid_thw_cpu, layout.image_grid_thw):
            raise ValueError("observation image preprocessing changed the cached image grid")
        return self._finalize_prepared(
            input_ids_cpu=input_ids_cpu,
            mm_token_type_ids=mm_token_type_ids,
            pixel_values=pixel_values,
            image_grid_thw_cpu=image_grid_thw_cpu,
        )

    def prepare(
        self,
        observation: StreamingObservation,
        *,
        prompt: str | None,
    ) -> PreparedTurn:
        """Lower one observation through the same adapter path used for training."""
        return self._prepare(observation, prompt=prompt)

    def prepare_chat(
        self,
        chat: StreamingChat,
        *,
        prompt: str | None,
        include_observation: bool,
    ) -> PreparedTurn:
        """Place sensors before the first authored turn; retain text-only followups."""
        return self._prepare(
            chat.observation,
            prompt=prompt,
            text=chat.text,
            include_observation=include_observation,
            enable_thinking=chat.enable_thinking,
        )

    def prepare_media_chat(self, chat: StreamingChat, *, prompt: str | None, token_budget: int) -> dict[str, Any]:
        """Decode an upload and render its checkpoint-native language prefix."""
        from ora.inference.qwen3_5_video_chat import decode_chat_video
        from ora.models.qwen3_5.text_prefix import ChatPrefixTooLong
        from ora.models.qwen3_vl_action.action_content import convert_state_content

        content = [] if chat.observation is None else self._observation_content(chat.observation)
        if chat.observation is not None:
            content = convert_state_content(
                [Message(role="user", content=content)],
                self._adapter._state_tokenizer,
                self._adapter.cfg.state_norm_type,
            )[0]["content"]
        text = f"{prompt}\n{chat.text}" if prompt else chat.text

        def prepare(media=None):
            parts = [*content, *([] if media is None else [media]), TextContent(type="text", text=text)]
            messages = [Message(role="user", content=parts)]
            observation = BaseObservation(kind="vlm", messages=messages)
            prepared = self._adapter.prepare_text_prefix(observation, enable_thinking=chat.enable_thinking)
            if not self._adapter.cfg.eviction:
                prepared["eviction_step_ids"] = torch.zeros_like(prepared["input_ids"])
                prepared["eviction_preserved"] = torch.ones_like(prepared["input_ids"], dtype=torch.bool)
            return prepared

        attachment = chat.attachment
        prepared = None
        if attachment is not None:
            if attachment.kind == "image":
                with Image.open(io.BytesIO(attachment.data)) as image:
                    if image.width * image.height * 3 > DEFAULT_MAX_DECODED_BYTES:
                        raise ValueError(f"decoded image exceeds the {DEFAULT_MAX_DECODED_BYTES}-byte media limit")
                    prepared = prepare(ImageContent(type="image", image=image.convert("RGB")))
            else:
                limit = min(token_budget, self._adapter.cfg.max_token_len)
                fixed_tokens = prepare()["input_ids"].numel()
                available = limit - fixed_tokens
                if available <= 0:
                    raise ValueError("not enough remaining context for the observation, video and prompt")
                estimator = self._adapter.cfg.video_token_estimator()
                # Qwen renders a timestamp and two delimiters for each temporal patch.
                framing = len(
                    self._adapter.processor.tokenizer.encode(
                        "<0.0 seconds><|vision_start|><|vision_end|>", add_special_tokens=False
                    )
                )
                with tempfile.TemporaryDirectory(prefix="streaming-video-") as directory:
                    path = Path(directory) / ("upload" + Path(attachment.name).suffix)
                    path.write_bytes(attachment.data)
                    options = attachment.sampling_options()
                    for attempt in range(3):
                        video = decode_chat_video(
                            str(path),
                            self._adapter.cfg,
                            token_budget=available,
                            tokens_per_timestamp=framing,
                            max_decoded_bytes=DEFAULT_MAX_DECODED_BYTES,
                            strict_video_token_budget=True,
                            **options,
                        )
                        # Bound frames and presentation timestamps own the decoded input.
                        del video["url"]
                        try:
                            prepared = prepare(video)
                            actual = prepared["input_ids"].numel()
                        except ChatPrefixTooLong as exc:
                            actual = exc.actual_tokens
                        if actual <= limit:
                            break
                        frames, _, height, width = video["frames"].shape
                        if frames == 1 or attempt == 2:
                            raise ValueError("not enough remaining context for the observation, video and prompt")
                        visual = estimator.video_tokens(frames, height, width)
                        groups = math.ceil(frames / estimator.temporal_patch_size)
                        framing = max(framing, math.ceil((actual - fixed_tokens - visual - 2) / groups))
                        # Replan from metadata using the measured overhead, then try one frame
                        # if variable presentation timestamps still disagree with the estimate.
                        options["max_frames"] = frames - 1 if attempt == 0 else 1
                        prepared = None
                        del video
        if prepared is None:
            prepared = prepare()
        if prepared["input_ids"].numel() > token_budget:
            raise ValueError("not enough remaining context for the observation, attachment and prompt")
        return prepared

    def _prepare(
        self,
        observation: StreamingObservation,
        *,
        prompt: str | None,
        text: str | None = None,
        include_observation: bool = True,
        enable_thinking: bool = True,
    ) -> PreparedTurn:
        if include_observation and len(observation.images) != len(self._camera_keys):
            raise ValueError(
                f"observation has {len(observation.images)} images; "
                f"expected {len(self._camera_keys)} for {self._camera_keys}"
            )
        cache_layout = (
            self._enable_promptless_fast_path
            and text is None
            and include_observation
            and observation.proprioception_enabled
        )
        if cache_layout:
            layout_key = self._observation_layout_key(observation, prompt)
            layout = self._observation_layouts.get(layout_key)
            if layout is not None:
                self._observation_layouts.move_to_end(layout_key)
                return self._prepare_observation_fast(observation, layout)
        content = self._observation_content(observation) if include_observation else []
        if prompt:
            content.append(TextContent(type="text", text=prompt))
        if text is not None:
            content.append(TextContent(type="text", text=f"\n{text}" if prompt else text))
        obs = BaseObservation(
            kind="vla",
            messages=[Message(role="user", content=content)],
            embodiment_id=self._embodiment_id,
        )
        obs.metadata["enable_thinking"] = enable_thinking
        model_input, _prompt_len = self._adapter._prepare_decode_inputs(
            obs,
            self._anchor,
            enable_thinking=enable_thinking,
            is_action_generation=enable_thinking,
            normalize_pixels=False,
        )
        input_ids_cpu = model_input["input_ids"].reshape(-1).to(device="cpu", dtype=torch.int32)
        mm_token_type_ids = model_input["mm_token_type_ids"].reshape(-1).to("cpu")
        reply_start = None
        if not enable_thinking:
            reply_start = _direct_reply_start(input_ids_cpu, self._adapter.processor.tokenizer)
            input_ids_cpu = input_ids_cpu[:-1]
            mm_token_type_ids = mm_token_type_ids[:-1]
        image_grid_thw = model_input["image_grid_thw"]
        pixel_values = model_input["pixel_values"]
        if include_observation:
            if image_grid_thw is None or pixel_values is None:
                raise ValueError("Qwen3.5 XDOF observation turns require image_grid_thw and pixel_values")
            image_grid_thw_cpu = image_grid_thw.to("cpu")
        else:
            if image_grid_thw is not None or pixel_values is not None:
                raise ValueError("text-only chat turns must not contain image tensors")
            image_grid_thw_cpu = torch.empty((0, 3), dtype=torch.long)
            pixel_values = torch.empty(0, dtype=torch.uint8)
        if cache_layout:
            self._cache_observation_layout(
                observation,
                input_ids_cpu,
                mm_token_type_ids,
                image_grid_thw_cpu,
                pixel_values,
                prompt=prompt,
            )
        prepared = self._finalize_prepared(
            input_ids_cpu=input_ids_cpu,
            mm_token_type_ids=mm_token_type_ids,
            pixel_values=pixel_values,
            image_grid_thw_cpu=image_grid_thw_cpu,
        )
        return replace(prepared, reply_start_token_id=reply_start) if reply_start is not None else prepared

    def close(self) -> None:
        """Release observation image preprocessing workers."""
        if self._image_executor is not None:
            self._image_executor.shutdown(wait=True)


class Qwen35AdapterActionDecoder:
    """Delegate token decoding and denormalization to the canonical action adapter."""

    def __init__(
        self,
        adapter: Any,
        norm_stats: EmbodimentNormStats,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        self._adapter = adapter
        self._action_stats = norm_stats.action
        self._adapter._action_tokenizer.configure_decode_device(device)

    def decode(self, token_ids: Sequence[int]) -> np.ndarray:
        """Decode and denormalize one complete fixed action-token schedule."""
        action = self._adapter._finalize_action(
            list(token_ids),
            self._action_stats,
            False,
        )
        if not isinstance(action, BaseAction):
            raise TypeError("action adapter returned token text when only BaseAction was requested")
        return action.actions.float().cpu().numpy().astype(np.float32, copy=False)
