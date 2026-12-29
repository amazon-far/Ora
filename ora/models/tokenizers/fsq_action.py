"""Frozen H=5 Rot6D FSQ action tokenizer."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
from pydantic import Field, field_validator, model_validator

from ora.data.robots import XDOF_EEF_ROT6D_CHUNK_EMBODIMENT_ID, ActionSpace
from ora.models.base_module import NormType
from ora.models.tokenizers.action import (
    ActionTokenizer,
    ActionTokenizerCfg,
    GenerationSchedule,
)
from ora.models.tokenizers.fsq import FSQTokenizer, file_sha256, load_fsq_codec

_CHECKPOINT_SHA256 = "2bc25d4302ac002d12f0c47ed5865d41ff1c08f4f0d088c9ab2c15a817912f1d"
_STATISTICS_SHA256 = "77d5cc6cd859105a8c16e9835d89e9520d2646571511992f702dd88fab6c07ba"
_IDENTITY_ROT6D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
_ACTION_DIMENSION = 20
_ACTION_HORIZON = 5
_GRIPPER_INDICES = (9, 19)

_STATISTICS_CACHE: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
_STATISTICS_CACHE_LOCK = threading.Lock()


def _validate_sha256(value: str, field_name: str) -> None:
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"{field_name} must be a lowercase 64-character SHA-256 digest")


def _expected_offset() -> np.ndarray:
    offset = np.zeros(_ACTION_DIMENSION, dtype=np.float32)
    offset[3:9] = _IDENTITY_ROT6D
    offset[13:19] = _IDENTITY_ROT6D
    return offset


def _expected_gripper_mask() -> np.ndarray:
    mask = np.zeros(_ACTION_DIMENSION, dtype=np.float32)
    mask[list(_GRIPPER_INDICES)] = 1.0
    return mask


def _load_statistics(statistics_path: str, expected_sha256: str) -> tuple[np.ndarray, np.ndarray]:
    resolved = str(Path(statistics_path).resolve(strict=True))
    key = (resolved, expected_sha256)
    with _STATISTICS_CACHE_LOCK:
        cached = _STATISTICS_CACHE.get(key)
        if cached is not None:
            return cached

        actual_sha256 = file_sha256(resolved)
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"FSQ statistics SHA-256 mismatch for {resolved}: expected {expected_sha256}, got {actual_sha256}"
            )
        payload = json.loads(Path(resolved).read_text())
        if "quantiles" in payload:
            quantiles = payload["quantiles"]
            q01 = quantiles["q1"]
            q99 = quantiles["q99"]
        elif len(payload) == 1 and "action" in next(iter(payload.values())):
            action = next(iter(payload.values()))["action"]
            q01 = action["q01"]
            q99 = action["q99"]
        else:
            q01 = payload["q01"]
            q99 = payload["q99"]
        low = np.asarray(q01, dtype=np.float32)
        high = np.asarray(q99, dtype=np.float32)
        expected_shape = (_ACTION_DIMENSION,)
        if low.shape != expected_shape or high.shape != expected_shape:
            raise ValueError(
                f"FSQ statistics q01/q99 must each have shape {expected_shape}, got {low.shape}/{high.shape}"
            )
        if not np.isfinite(low).all() or not np.isfinite(high).all():
            raise ValueError("FSQ statistics q01/q99 must be finite")
        if np.any(high <= low):
            raise ValueError("FSQ statistics q99 must exceed q01 in every dimension")
        low.setflags(write=False)
        high.setflags(write=False)
        _STATISTICS_CACHE[key] = (low, high)
        return low, high


class FSQActionTokenizerCfg(ActionTokenizerCfg):
    """Configuration for the pinned H=5 Rot6D FSQ tokenizer.

    Attributes:
        checkpoint_path: Local path to the trusted ``best.pt`` checkpoint.
        statistics_path: Local path to the tokenizer's q01/q99 statistics.
        checkpoint_sha256: Expected full checkpoint digest.
        statistics_sha256: Expected full statistics-file digest.
        expected_width: Transformer width recorded in the checkpoint.
        expected_depth: Transformer encoder depth.
        expected_decoder_depth: Transformer decoder depth.
        expected_heads: Transformer attention-head count.
        expected_vocab_size: Size of the contiguous action-token vocabulary.
        expected_n_tokens: Number of action-token slots per chunk.
        expected_slot_offsets: Per-slot local-to-contiguous vocabulary offsets.
        expected_slot_sizes: Per-slot allowed vocabulary sizes.
        expected_action_start_offset_range: Inclusive action-start offsets used
            to train the tokenizer artifact.
        expected_mu_law: Mu-law companding constant the codec trained with
            (``arguments["mu_law"]``); 0 means affine normalization only.
    """

    checkpoint_path: str
    statistics_path: str
    norm_type: NormType = "quantile_regularize"
    checkpoint_sha256: str = _CHECKPOINT_SHA256
    statistics_sha256: str = _STATISTICS_SHA256
    expected_width: int = 512
    expected_depth: int = 4
    expected_decoder_depth: int = 4
    expected_heads: int = 8
    expected_vocab_size: int = 4096
    expected_n_tokens: int = 5
    expected_slot_offsets: tuple[int, ...] = (0, 0, 0, 0, 0)
    expected_slot_sizes: tuple[int, ...] = (4096, 4096, 4096, 4096, 4096)
    expected_action_start_offset_range: tuple[int, int] = (0, 0)
    expected_mu_law: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)

    tokenizer_cls: ClassVar[type]
    checkpoint_filename: ClassVar[str] = "action_tokenizer.pt"
    statistics_filename: ClassVar[str] = "action_tokenizer_stats.json"

    @property
    def emitted_action_horizon(self) -> int:
        """Number of action rows decoded from every fixed token span."""
        return _ACTION_HORIZON

    @property
    def action_horizon(self) -> int:
        """Number of physical action rows represented by one tokenized chunk."""
        return _ACTION_HORIZON

    @field_validator(
        "expected_slot_offsets",
        "expected_slot_sizes",
        "expected_action_start_offset_range",
        mode="before",
    )
    @classmethod
    def _coerce_layout_tuple(cls, value):
        return tuple(value) if isinstance(value, list) else value

    @model_validator(mode="after")
    def _validate_expected_contract(self) -> FSQActionTokenizerCfg:
        _validate_sha256(self.checkpoint_sha256, "checkpoint_sha256")
        _validate_sha256(self.statistics_sha256, "statistics_sha256")
        if self.norm_type != "quantile_regularize":
            raise ValueError("the frozen FSQ contract requires norm_type='quantile_regularize'")
        if min(self.expected_width, self.expected_depth, self.expected_decoder_depth, self.expected_heads) < 1:
            raise ValueError("expected FSQ transformer dimensions must be positive")
        if self.expected_width % self.expected_heads:
            raise ValueError("expected_width must be divisible by expected_heads")
        if self.expected_vocab_size != 4096 or self.expected_n_tokens != 5:
            raise ValueError("the frozen FSQ contract requires vocab_size=4096 and n_tokens=5")
        if self.expected_slot_offsets != (0, 0, 0, 0, 0):
            raise ValueError("the frozen FSQ contract requires five zero slot offsets")
        if self.expected_slot_sizes != (4096, 4096, 4096, 4096, 4096):
            raise ValueError("the frozen FSQ contract requires five 4096-way token slots")
        low, high = self.expected_action_start_offset_range
        if low < 0 or high < low:
            raise ValueError("expected_action_start_offset_range must satisfy 0 <= low <= high")
        if high > self.action_horizon:
            raise ValueError("expected_action_start_offset_range must not exceed action_horizon")
        return self

    def supports_action_start_offset(self, offset: int) -> bool:
        """Whether ``offset`` lies in the tokenizer artifact's training range."""
        low, high = self.expected_action_start_offset_range
        return low <= offset <= high

    def resolve_artifacts(self, checkpoint_dir: Path, config: dict[str, object]) -> dict[str, object]:
        """Resolve and validate checkpoint-relative FSQ artifact paths."""
        checkpoint_root = checkpoint_dir.resolve(strict=True)
        resolved_config = dict(config)
        for field, filename, digest_field in (
            ("checkpoint_path", self.checkpoint_filename, "checkpoint_sha256"),
            ("statistics_path", self.statistics_filename, "statistics_sha256"),
        ):
            relative = Path(str(resolved_config[field]))
            if relative != Path(filename):
                raise ValueError(f"exported FSQ {field} must reference {filename!r}")
            artifact_path = checkpoint_root / relative
            resolved = artifact_path.resolve(strict=True)
            if not resolved.is_relative_to(checkpoint_root) or artifact_path.is_symlink() or not resolved.is_file():
                raise ValueError(f"exported FSQ {field} must resolve to a regular checkpoint file")
            expected_digest = str(resolved_config[digest_field])
            actual_digest = file_sha256(resolved)
            if actual_digest != expected_digest:
                raise ValueError(
                    f"exported FSQ {field} SHA-256 mismatch: expected {expected_digest}, got {actual_digest}"
                )
            resolved_config[field] = str(resolved)
        return resolved_config


class FSQActionTokenizer(ActionTokenizer):
    """Strict wrapper around the pinned FSQ codec with CPU/CUDA FP32 decode."""

    cfg: FSQActionTokenizerCfg

    def __init__(self, cfg: FSQActionTokenizerCfg) -> None:
        super().__init__(cfg)
        self._codec: FSQTokenizer | None = None
        self._decode_codec: FSQTokenizer | None = None
        self._decode_device = torch.device("cpu")

    @property
    def codec(self) -> FSQTokenizer:
        if self._codec is None:
            codec = load_fsq_codec(self.cfg.checkpoint_path, self.cfg.checkpoint_sha256)
            self._validate_codec(codec)
            self._codec = codec
        return self._codec

    def prepare(self) -> None:
        """Load and share the read-only CPU codec before DataLoader workers fork."""
        _ = self.codec
        _ = self._artifact_statistics

    def configure_decode_device(self, device: torch.device | str) -> None:
        """Run inference-time decoding on CPU or an independent CUDA or XPU FP32 copy."""
        resolved = torch.device(device)
        if resolved.type not in {"cpu", "cuda", "xpu"}:
            raise ValueError(f"FSQ action decoding supports only CPU, CUDA or XPU, got {resolved}")
        if resolved.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA FSQ action decoding requires an available CUDA device")
        if resolved.type == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            raise RuntimeError("XPU FSQ action decoding requires an available XPU device")
        if resolved.type == "cuda" and resolved.index is None:
            resolved = torch.device("cuda", torch.cuda.current_device())
        if resolved.type == "xpu" and resolved.index is None:
            resolved = torch.device("xpu", torch.xpu.current_device())
        if resolved == self._decode_device:
            return

        if resolved.type == "cpu":
            self._decode_codec = None
        else:
            cpu_codec = self.codec
            with torch.inference_mode(), torch.device(resolved):
                decode_codec = FSQTokenizer(cpu_codec.spec)
                decode_codec.load_state_dict(cpu_codec.state_dict(), strict=True)
                decode_codec.eval().requires_grad_(False)
                decode_codec.to(device=resolved, dtype=torch.float32)
            self._decode_codec = decode_codec
        self._decode_device = resolved

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["_codec"] = None
        state["_decode_codec"] = None
        state["_decode_device"] = torch.device("cpu")
        return state

    def _validate_codec(self, codec: FSQTokenizer) -> None:
        spec = codec.spec
        expected = {
            "architecture": "h32_conv_fsq",
            "encoder_type": "transformer",
            "rotation_representation": "rot6d",
            "width": self.cfg.expected_width,
            "depth": self.cfg.expected_depth,
            "decoder_depth": self.cfg.expected_decoder_depth,
            "heads": self.cfg.expected_heads,
            "chunk_length": _ACTION_HORIZON,
            "latent_positions": 5,
            "fsq_groups": 1,
            "fsq_levels": (8, 8, 8, 8),
            "factored_gripper": False,
            "tangent_rotation": False,
            "per_step_gripper": False,
            "token_dropout": 0.0,
            "clip_value": 4.0,
            "mu_law": self.cfg.expected_mu_law,
            "action_dimension": _ACTION_DIMENSION,
            "action_start_offset_range": self.cfg.expected_action_start_offset_range,
        }
        actual = {
            "architecture": spec.architecture,
            "encoder_type": spec.encoder_type,
            "rotation_representation": spec.rotation_representation,
            "width": spec.width,
            "depth": spec.depth,
            "decoder_depth": spec.decoder_depth,
            "heads": spec.heads,
            "chunk_length": spec.chunk_length,
            "latent_positions": spec.latent_positions,
            "fsq_groups": spec.fsq_groups,
            "fsq_levels": spec.fsq_levels,
            "factored_gripper": spec.factored_gripper,
            "tangent_rotation": spec.tangent_rotation,
            "per_step_gripper": spec.per_step_gripper,
            "token_dropout": spec.token_dropout,
            "clip_value": spec.clip_value,
            "mu_law": spec.mu_law,
            "action_dimension": spec.action_dimension,
            "action_start_offset_range": spec.action_start_offset_range,
        }
        mismatches = {
            name: (actual[name], expected_value)
            for name, expected_value in expected.items()
            if actual[name] != expected_value
        }
        if mismatches:
            raise ValueError(f"FSQ checkpoint arguments do not match the frozen contract: {mismatches}")

        layout = {
            "vocab_size": codec.policy_vocabulary_size,
            "n_tokens": codec.policy_steps_per_chunk,
            "slot_offsets": codec.policy_slot_offsets,
            "slot_sizes": codec.policy_slot_sizes,
        }
        expected_layout = {
            "vocab_size": self.cfg.expected_vocab_size,
            "n_tokens": self.cfg.expected_n_tokens,
            "slot_offsets": self.cfg.expected_slot_offsets,
            "slot_sizes": self.cfg.expected_slot_sizes,
        }
        if layout != expected_layout:
            raise ValueError(f"FSQ checkpoint token layout mismatch: got {layout}, expected {expected_layout}")

    @property
    def _artifact_statistics(self) -> tuple[np.ndarray, np.ndarray]:
        return _load_statistics(self.cfg.statistics_path, self.cfg.statistics_sha256)

    @property
    def vocab_size(self) -> int:
        return self.cfg.expected_vocab_size

    @property
    def n_tokens(self) -> int:
        return self.cfg.expected_n_tokens

    @property
    def horizon(self) -> int:
        return _ACTION_HORIZON

    def encode(self, norm_actions: np.ndarray) -> list[int]:
        """Encode one normalized ``(5, 20)`` action chunk."""
        return self.encode_batch(np.asarray(norm_actions, dtype=np.float32)[None, ...])[0]

    def encode_batch(self, norm_actions: list[np.ndarray] | np.ndarray) -> list[list[int]]:
        """Encode normalized action chunks in one CPU codec call."""
        actions = np.asarray(norm_actions, dtype=np.float32)
        expected_shape = (_ACTION_HORIZON, _ACTION_DIMENSION)
        if actions.ndim != 3 or actions.shape[1:] != expected_shape:
            raise ValueError(
                f"expected FSQ action batch (B,{expected_shape[0]},{expected_shape[1]}), got {actions.shape}"
            )
        with torch.inference_mode():
            local = self.codec.encode_policy_tokens(torch.from_numpy(actions)).long()
        offsets = torch.tensor(self.cfg.expected_slot_offsets, dtype=torch.long)
        contiguous = local + offsets
        if bool(((contiguous < 0) | (contiguous >= self.vocab_size)).any()):
            raise ValueError(f"FSQ produced an ID outside [0,{self.vocab_size})")
        return contiguous.tolist()

    def decode(self, token_ids: list[int]) -> np.ndarray:
        """Decode one fixed five-token span to normalized ``(5, 20)`` actions."""
        ids = torch.as_tensor(token_ids, dtype=torch.long, device=self._decode_device)
        if ids.shape != (self.n_tokens,):
            raise ValueError(f"expected {self.n_tokens} FSQ IDs, got shape {tuple(ids.shape)}")
        offsets = torch.tensor(self.cfg.expected_slot_offsets, dtype=torch.long, device=self._decode_device)
        sizes = torch.tensor(self.cfg.expected_slot_sizes, dtype=torch.long, device=self._decode_device)
        local = ids - offsets
        if bool(((local < 0) | (local >= sizes)).any()):
            raise ValueError("FSQ token ID lies outside its fixed slot vocabulary")
        with torch.inference_mode():
            codec = self.codec if self._decode_codec is None else self._decode_codec
            decoded = codec.decode_policy_tokens(local.unsqueeze(0))[0]
        return decoded.to(device="cpu").numpy()

    def validate_norm_stats(self, stats: Mapping[str, object], norm_type: NormType) -> None:
        """Require runtime normalization metadata to match the frozen artifact."""
        if norm_type != "quantile_regularize":
            raise ValueError(f"FSQActionTokenizer requires action_norm_type='quantile_regularize', got {norm_type!r}")
        required = {"q01", "q99", "offset", "gripper_mask"}
        missing = sorted(required - set(stats))
        if missing:
            raise ValueError(f"FSQ runtime action stats are missing {missing}")

        q01 = np.asarray(stats["q01"], dtype=np.float32)
        q99 = np.asarray(stats["q99"], dtype=np.float32)
        offset = np.asarray(stats["offset"], dtype=np.float32)
        gripper_mask = np.asarray(stats["gripper_mask"], dtype=np.float32)
        expected_shape = (_ACTION_DIMENSION,)
        for name, values in (
            ("q01", q01),
            ("q99", q99),
            ("offset", offset),
            ("gripper_mask", gripper_mask),
        ):
            if values.shape != expected_shape:
                raise ValueError(f"FSQ runtime {name} must have shape {expected_shape}, got {values.shape}")

        artifact_q01, artifact_q99 = self._artifact_statistics
        if not np.array_equal(q01, artifact_q01) or not np.array_equal(q99, artifact_q99):
            raise ValueError("runtime action q01/q99 do not exactly match the pinned FSQ statistics file")
        if not np.array_equal(offset, _expected_offset()):
            raise ValueError("runtime action offset does not match the Rot6D20 identity-offset layout")
        if not np.array_equal(gripper_mask, _expected_gripper_mask()):
            raise ValueError("runtime action gripper_mask must select exactly indices 9 and 19")

    def validate_action_contract(
        self,
        *,
        embodiment_id: str | None,
        action_space: ActionSpace | None,
        actions: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
    ) -> None:
        """Require the observation-anchored XDoF Rot6D action convention."""
        if embodiment_id != XDOF_EEF_ROT6D_CHUNK_EMBODIMENT_ID:
            raise ValueError(
                f"FSQActionTokenizer requires embodiment {XDOF_EEF_ROT6D_CHUNK_EMBODIMENT_ID!r}, got {embodiment_id!r}"
            )
        if action_space != ActionSpace.REL_EEF_ROT6D:
            raise ValueError(
                f"FSQActionTokenizer requires action_space={ActionSpace.REL_EEF_ROT6D.value!r}, got {action_space!r}"
            )
        if (actions is None) != (action_mask is None):
            raise ValueError("FSQ action values and mask must be provided together")
        if actions is None:
            return
        expected_shape = (_ACTION_HORIZON, _ACTION_DIMENSION)
        if tuple(actions.shape) != expected_shape or tuple(action_mask.shape) != expected_shape:
            raise ValueError(
                f"FSQActionTokenizer requires action and mask shape {expected_shape}, "
                f"got {tuple(actions.shape)} and {tuple(action_mask.shape)}"
            )
        if action_mask.dtype is not torch.bool or not bool(action_mask.all()):
            raise ValueError("FSQActionTokenizer requires a fully valid boolean action mask")

    def generation_schedule(
        self,
        base_len: int,
        im_end_id: int,
        max_action_steps: int,
    ) -> GenerationSchedule:
        """Return the complete fixed five-slot generation schedule."""
        del im_end_id, max_action_steps
        allowed = [
            list(range(base_len + offset, base_len + offset + size))
            for offset, size in zip(
                self.cfg.expected_slot_offsets,
                self.cfg.expected_slot_sizes,
                strict=True,
            )
        ]
        return GenerationSchedule(
            allowed_ids_per_slot=allowed,
            cyclic=False,
            max_new_tokens=self.n_tokens,
            emits_stop=False,
            period=None,
        )


FSQActionTokenizerCfg.tokenizer_cls = FSQActionTokenizer
