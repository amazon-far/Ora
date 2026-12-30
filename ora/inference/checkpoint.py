"""Read Ora serving metadata, including the original combined checkpoint layout."""

import copy
import hashlib
import json
from pathlib import Path


def native_config(config: dict) -> tuple[dict, str]:
    if "ora_native_config" in config:
        return config["ora_native_config"], "ora_config.json"
    return config.get("one_model_native_config", {}), "one_model_config.json"


def stored_precision(checkpoint: Path) -> str | None:
    path = checkpoint / "config.json"
    return json.loads(path.read_text()).get("ora_precision") if path.is_file() else None


def policy_precision(checkpoint: Path) -> str | None:
    """Identify the serving mode, including NVFP4 exports that predate ora_precision."""
    config = json.loads((checkpoint / "config.json").read_text())
    if precision := config.get("ora_precision"):
        return "mixed" if precision == "nvfp4" else precision
    quantization = config.get("quantization_config") or {}
    sidecar = checkpoint / "hf_quant_config.json"
    if not quantization and sidecar.is_file():
        quantization = json.loads(sidecar.read_text()).get("quantization") or {}
    return "mixed" if quantization.get("quant_algo") == "NVFP4_AWQ" else None


def _load_chat_cfg(engine_checkpoint: Path):
    from ora.models.qwen3_5_action.config import Qwen3_5ActionModelCfg
    from ora.utils.class_path import resolve_class

    hf_config = json.loads((engine_checkpoint / "config.json").read_text())
    metadata, filename = native_config(hf_config)
    if not isinstance(metadata, dict) or metadata.get("path") != filename:
        raise ValueError("engine native config must reference its colocated Ora config")
    config_path = engine_checkpoint / metadata["path"]
    if config_path.is_symlink() or not config_path.resolve(strict=True).is_relative_to(
        engine_checkpoint.resolve(strict=True)
    ):
        raise ValueError("engine native configuration must be a regular checkpoint-root file")
    with config_path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if metadata.get("sha256") != digest:
        raise ValueError("engine native configuration SHA-256 mismatch")
    raw = json.loads(config_path.read_text())
    if raw.get("arch_source") != ".":
        raise ValueError("engine native configuration must use the colocated model/tokenizer architecture")
    cfg_cls = resolve_class(raw["class_path"])
    if not issubclass(cfg_cls, Qwen3_5ActionModelCfg):
        raise TypeError("Ora engine chat requires the engine's Qwen3_5ActionModelCfg")
    resolved = cfg_cls.resolve_checkpoint_artifacts(engine_checkpoint, copy.deepcopy(raw))
    resolved["arch_source"] = str(engine_checkpoint.resolve(strict=True))
    resolved["pretrained"] = None
    if "pretrained_backbone" in cfg_cls.model_fields:
        resolved["pretrained_backbone"] = None
    cfg = cfg_cls.model_validate(resolved)
    if hf_config.get("model_type") != "qwen3_5" or not cfg.eviction:
        raise ValueError("Ora engine chat requires a dense eviction-trained Qwen3.5 engine")
    if hf_config["text_config"].get("num_experts", 0):
        raise ValueError("Ora engine chat requires a dense Qwen3.5 engine")
    return cfg
