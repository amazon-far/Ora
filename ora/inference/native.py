"""Native PyTorch inference for the Ora policy on CUDA, XPU or CPU.

This path loads the released BF16 checkpoint with Hugging Face ``transformers`` and
reuses the Ora adapter for prompt rendering and the FSQ codec for action decoding. It
handles one observation at a time without the attention-eviction session that the SGLang
and TensorRT-LLM engines keep, so it is meant for single-step action and text inference.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import LogitsProcessor, LogitsProcessorList

from ora.data.norm_stats import NormStatsRegistry
from ora.data.types import BaseObservation, ImageContent, Message, RobotStateContent, TextContent
from ora.inference.checkpoint import policy_precision
from ora.utils.device import resolve_device, synchronize

DEFAULT_EMBODIMENT_ID = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
DEFAULT_CAMERA_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def _require_bf16_checkpoint(checkpoint: Path) -> None:
    """Refuse quantized checkpoints that the plain PyTorch path cannot run."""
    precision = policy_precision(checkpoint)
    config = json.loads((checkpoint / "config.json").read_text())
    if precision not in (None, "bf16") or config.get("quantization_config"):
        raise ValueError(
            f"native PyTorch inference supports BF16 checkpoints only, got {precision or 'quantized'} "
            f"at {checkpoint}"
        )


class _SlotConstraint(LogitsProcessor):
    """Allow only the tokens of the current slot of a fixed schedule."""

    def __init__(self, prompt_len: int, allowed_per_slot: list[list[int]]):
        self.prompt_len = prompt_len
        self.allowed = [torch.as_tensor(slot, dtype=torch.long) for slot in allowed_per_slot]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        slot = input_ids.shape[1] - self.prompt_len
        masked = torch.full_like(scores, -torch.inf)
        allowed = self.allowed[slot].to(scores.device)
        masked[:, allowed] = scores[:, allowed]
        return masked


class _TextVocabulary(LogitsProcessor):
    """Keep generation inside the language vocabulary, before the action tokens."""

    def __init__(self, size: int):
        self.size = size

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        scores = scores.clone()
        scores[:, self.size :] = -torch.inf
        return scores


@dataclass(frozen=True)
class ActionResult:
    """One decoded action chunk and the tokens behind it."""

    actions: np.ndarray
    token_ids: list[int]
    first_token_logits: torch.Tensor
    prompt_tokens: int


class NativeOraPolicy:
    """Run an Ora checkpoint with plain PyTorch on any device PyTorch supports."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str | torch.device | None = "auto",
        dtype: torch.dtype = torch.bfloat16,
        embodiment_id: str = DEFAULT_EMBODIMENT_ID,
        camera_keys: tuple[str, ...] = DEFAULT_CAMERA_KEYS,
        attn_implementation: str = "sdpa",
    ) -> None:
        from transformers import Qwen3_5ForConditionalGeneration

        from ora.inference.qwen3_5_trt_chat import _load_chat_cfg

        self.checkpoint = Path(checkpoint).resolve(strict=True)
        _require_bf16_checkpoint(self.checkpoint)
        self.device = resolve_device(device)
        self.dtype = dtype
        self.embodiment_id = embodiment_id
        self.camera_keys = tuple(camera_keys)
        cfg = _load_chat_cfg(self.checkpoint).model_copy(update={"attn_implementation": attn_implementation})
        self.adapter = cfg.adapter_cls(cfg)
        self.norm_stats = NormStatsRegistry.from_json(str(self.checkpoint / "norm_stats.json")).get(embodiment_id)
        model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
            self.checkpoint,
            dtype=dtype,
            attn_implementation=attn_implementation,
            output_loading_info=True,
        )
        self.loading_info = {key: sorted(value) for key, value in loading.items()}
        self.model = model.to(self.device).eval()
        tokenizer = self.adapter.processor.tokenizer
        self.think_token_id = tokenizer.encode("<think>", add_special_tokens=False)[0]
        self.stop_token_id = tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
        schedule = self.adapter._action_tokenizer.generation_schedule(
            self.adapter._base_tokenizer_len, self.stop_token_id, cfg.max_action_steps
        )
        if schedule.cyclic or schedule.emits_stop:
            raise ValueError("native inference requires a fixed action-token schedule")
        self.schedule = [list(slot) for slot in schedule.allowed_ids_per_slot]
        self.adapter._action_tokenizer.configure_decode_device(
            self.device if self.device.type in ("cpu", "cuda", "xpu") else "cpu"
        )

    def plausible_state(self) -> np.ndarray:
        """Return the middle of the state range in the norm stats."""
        stats = self.norm_stats.state
        return ((np.asarray(stats["q01"]) + np.asarray(stats["q99"])) / 2).astype(np.float32)

    def build_observation(self, images: list[np.ndarray], state: np.ndarray, prompt: str) -> BaseObservation:
        """Compose the camera, state and task content the way the streaming backends do."""
        if len(images) != len(self.camera_keys):
            raise ValueError(f"expected {len(self.camera_keys)} images for {self.camera_keys}, got {len(images)}")
        content: list = []
        for key, image in zip(self.camera_keys, images, strict=True):
            content.append(TextContent(type="text", text=f"{key}: "))
            content.append(ImageContent(type="image", image=Image.fromarray(image), key=key))
        content.append(RobotStateContent(type="robot_state", state=torch.tensor(state), stats=self.norm_stats.state))
        content.append(TextContent(type="text", text=prompt))
        return BaseObservation(
            kind="vla", messages=[Message(role="user", content=content)], embodiment_id=self.embodiment_id
        )

    def _inputs(self, obs: BaseObservation, *, action: bool) -> tuple[dict, int]:
        obs.metadata["enable_thinking"] = action
        return self.adapter._prepare_decode_inputs(obs, self.model, enable_thinking=action, is_action_generation=action)

    @torch.inference_mode()
    def act(
        self,
        obs: BaseObservation,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        seed: int | None = None,
    ) -> ActionResult:
        """Decode one action chunk, forcing the action route of the assistant turn."""
        inputs, prompt_len = self._inputs(obs, action=True)
        if temperature > 0:
            generator_kwargs = {"do_sample": True, "temperature": temperature, "top_k": top_k or None}
            if seed is not None:
                torch.manual_seed(seed)
        else:
            generator_kwargs = {"do_sample": False}
        out = self.model.generate(
            **inputs,
            max_new_tokens=len(self.schedule),
            logits_processor=LogitsProcessorList([_SlotConstraint(prompt_len, self.schedule)]),
            eos_token_id=None,
            return_dict_in_generate=True,
            output_logits=True,
            **generator_kwargs,
        )
        token_ids = out.sequences[0, prompt_len:].tolist()
        first = out.logits[0][0].float().cpu()
        action = self.adapter._finalize_action(token_ids, self.norm_stats.action, False)
        return ActionResult(
            actions=action.actions.float().cpu().numpy(),
            token_ids=token_ids,
            first_token_logits=first,
            prompt_tokens=prompt_len,
        )

    @torch.inference_mode()
    def chat(self, obs: BaseObservation, *, max_new_tokens: int = 128, enable_thinking: bool = False) -> str:
        """Generate a text reply greedily, restricted to the language vocabulary."""
        inputs, prompt_len = self._inputs(obs, action=False)
        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            logits_processor=LogitsProcessorList([_TextVocabulary(self.adapter.text_vocabulary_size)]),
            eos_token_id=self.stop_token_id,
        )
        return self.adapter.processor.tokenizer.decode(out[0, prompt_len:], skip_special_tokens=False)

    def synchronize(self) -> None:
        synchronize(self.device)
