"""Ora text generation in an isolated SGLang recurrent session per chat request."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing
from pathlib import Path

import torch

from ora.inference.checkpoint import _load_chat_cfg
from ora.inference.qwen3_5_video_chat import StableTextDecoder
from ora.models.qwen3_vl.vision_utils import normalize_uint8_pixels
from ora.rl.rollout.sglang_serving import (
    _ENGINE_CONTEXT_HEADROOM,
    SglangServingCfg,
    configure_engine_environment,
    validate_serving_runtime,
)


class OraTextLogitProcessor:
    """Restrict the next token to the checkpoint's text vocabulary on every decode step."""

    supports_uncommitted_output_ids = True

    def __call__(self, logits, custom_param_list):
        for row, params in enumerate(custom_param_list):
            logits[row, params["text_vocabulary_size"] :] = -torch.inf
        return logits


def _image_request(prepared: dict, adapter, *, device="cuda") -> dict:
    """Keep every image placeholder and M-RoPE coordinate in the original prompt order."""
    ids = prepared["input_ids"].reshape(-1).long()
    positions = prepared["position_ids"].reshape(3, -1).long()
    image_data = None
    pixels = prepared.get("pixel_values")
    if pixels is not None:
        grid = prepared["image_grid_thw"].long()
        merge_size = adapter._hf_config.vision_config.spatial_merge_size
        image_tokens = (ids == adapter._hf_config.image_token_id).sum().item()
        if grid.prod(dim=-1).sum().item() != len(pixels) or image_tokens * merge_size**2 != len(pixels):
            raise ValueError("image placeholders and image patch grids must cover the supplied pixels")
        mean, std = adapter._image_stats
        image_data = [
            {
                "format": "processor_output",
                "input_ids": ids.tolist(),
                "pixel_values": normalize_uint8_pixels(pixels.to(device), torch.bfloat16, mean, std),
                "image_grid_thw": grid,
            }
        ]
    return {
        "input_ids": ids.tolist(),
        "mrope_positions": (positions - positions.min()).tolist(),
        "image_data": image_data,
    }


class SglangImageChat:
    """Serve canonical Ora chat prefixes through native SGLang on a single GPU."""

    def __init__(
        self,
        checkpoint: Path,
        *,
        max_input_tokens: int,
        max_context_tokens: int,
        seed: int | None = None,
        device: str = "cuda:0",
        precision: str | None = None,
    ):
        import dill

        if torch.device(device) not in (torch.device("cuda:0"), torch.device("cuda")):
            raise ValueError("select a single SGLang GPU using CUDA_VISIBLE_DEVICES and --device cuda:0")
        validate_serving_runtime()
        checkpoint = checkpoint.resolve(strict=True)
        serving = SglangServingCfg(
            max_context_tokens=max_context_tokens,
            max_total_tokens=max_context_tokens + _ENGINE_CONTEXT_HEADROOM,
            max_running_requests=1,
            chunked_prefill_size=max_context_tokens,
            random_seed=seed if seed is not None else 970,
        )
        # Variable image layouts would each retain their own ViT graph buffers.
        configure_engine_environment(vit_cuda_graph_default=False)
        major, minor = torch.cuda.get_device_capability()
        settings = serving.engine_settings(checkpoint, sm=10 * major + minor, precision=precision)
        settings.update(incremental_streaming_output=True, enable_metrics=True)
        from sglang import Engine

        cfg = _load_chat_cfg(checkpoint).model_copy(update={"max_token_len": max_input_tokens})
        self.adapter = cfg.adapter_cls(cfg)
        self.max_context_tokens = max_context_tokens
        self.last_diagnostics = {}
        self.processor = json.dumps({"callable": dill.dumps(OraTextLogitProcessor).hex()})
        self.stop_id = self.adapter._get_special_token_ids()[1]
        self.engine = Engine(**settings)

    def serve(self, app, *, host, port):
        """Run the HTTP app on the engine's event loop so its workers share the tokenizer manager."""
        import uvicorn

        server = uvicorn.Server(uvicorn.Config(app, host=host, port=port))
        try:
            self.engine.loop.run_until_complete(server.serve())
        finally:
            self.engine.shutdown()

    def reset(self):
        # Each generation owns and closes its session, including on failure.
        self.last_diagnostics = {}

    async def _generate(
        self, prepared: dict, max_new_tokens: int, temperature: float, top_k: int | None, stream: bool
    ) -> AsyncIterator[list[int]]:
        from sglang.srt.managers.io_struct import CloseSessionReqInput, OpenSessionReqInput

        request = _image_request(prepared, self.adapter)
        if len(request["input_ids"]) + max_new_tokens > self.max_context_tokens:
            raise ValueError(f"image prefix and reply exceed resident context {self.max_context_tokens}")
        session_id = uuid.uuid4().hex
        request_id = f"{session_id}:0"
        manager = self.engine.tokenizer_manager
        opened = await manager.open_session(
            OpenSessionReqInput(
                session_id=session_id, capacity_of_str_len=1 << 30, streaming=True, attention_eviction=True
            ),
            None,
        )
        if opened != session_id:
            raise RuntimeError("SGLang rejected the image chat session")
        try:
            response = await self.engine.async_generate(
                rid=request_id,
                input_ids=request["input_ids"],
                image_data=request["image_data"],
                stream=stream,
                session_params={
                    "id": session_id,
                    "mrope_positions": request["mrope_positions"],
                },
                sampling_params={
                    "max_new_tokens": max_new_tokens,
                    "temperature": temperature,
                    "top_k": top_k or -1,
                    "stop_token_ids": [self.stop_id],
                    "stop_token_ids_only": True,
                    "custom_params": {"text_vocabulary_size": self.adapter.text_vocabulary_size},
                },
                custom_logit_processor=self.processor,
            )
            if stream:
                async with aclosing(response):
                    async for out in response:
                        if tokens := out["output_ids"]:
                            yield tokens
            else:
                out = response
                if tokens := out["output_ids"]:
                    yield tokens
            meta = out["meta_info"]
            reason = meta["finish_reason"]["type"]
            if reason not in ("stop", "length") or not meta["completion_tokens"]:
                raise RuntimeError(f"SGLang ended with {reason} ({meta['completion_tokens']} tokens)")
            self.last_diagnostics["finish_reason"] = reason
            self.last_diagnostics["decode_seconds"] = meta["e2e_latency"] - meta["first_token_latency"]
        finally:
            manager.abort_request(request_id)
            await manager.close_session(CloseSessionReqInput(session_id=session_id), None)

    def complete_text_deltas(self, obs, **kwargs):
        return self._text_deltas(**kwargs, stream=False)

    def stream_text_deltas(self, obs, **kwargs):
        return self._text_deltas(**kwargs, stream=True)

    @torch.inference_mode()
    def _text_deltas(self, *, max_new_tokens, temperature, top_k, enable_thinking, model_input, stream):
        started = time.perf_counter()
        paused_seconds = 0.0
        outputs = self._generate(model_input, max_new_tokens, temperature, top_k, stream)
        self.last_diagnostics = {"generated_tokens": 0, "cache_reused": False}
        decoder = StableTextDecoder(self.adapter.processor.tokenizer, thinking=enable_thinking)
        try:
            while True:
                try:
                    tokens = asyncio.run_coroutine_threadsafe(anext(outputs), self.engine.loop).result()
                except StopAsyncIteration:
                    break
                # Flush a returned chunk as a single stable delta. Large non-streaming
                # completions then cross the synchronous HTTP bridge only once.
                pieces = []
                for token_id in tokens:
                    if token_id == self.stop_id:
                        break
                    self.last_diagnostics["generated_tokens"] += 1
                    if delta := decoder.push(token_id):
                        pieces.append(delta)
                if pieces:
                    paused = time.perf_counter()
                    yield "".join(pieces)
                    paused_seconds += time.perf_counter() - paused
            self.last_diagnostics["prefill_seconds"] = max(
                0.0, time.perf_counter() - started - paused_seconds - self.last_diagnostics["decode_seconds"]
            )
            if delta := decoder.finish():
                yield delta
        finally:
            asyncio.run_coroutine_threadsafe(outputs.aclose(), self.engine.loop).result()
