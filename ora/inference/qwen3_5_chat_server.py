"""A single-request JSON/SSE bridge for SGLang text and image chat."""

from __future__ import annotations

import base64
import binascii
import io
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Protocol

import anyio
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from ora.data.types import BaseObservation, Content, Message
from ora.inference.chat_video_sampling import DEFAULT_MAX_DECODED_BYTES

logger = logging.getLogger(__name__)


class ChatEngine(Protocol):
    """Engine contract; text iterators must support close and append stable deltas."""

    adapter: Any
    last_diagnostics: dict[str, Any]

    def stream_text_deltas(
        self,
        obs: BaseObservation,
        *,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        enable_thinking: bool,
        model_input: dict,
    ) -> Iterator[str]: ...

    def reset(self) -> None: ...


class ChatServerCfg(BaseModel):
    """Per-process identity and request limits."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(default="qwen3.5", min_length=1)
    root_path: str = ""
    max_request_bytes: int = Field(default=16 * 1024**2, gt=0)
    max_new_tokens: int = Field(default=4096, gt=0)
    max_input_tokens: int = Field(default=65_536, gt=0)
    max_decoded_bytes: int = Field(default=DEFAULT_MAX_DECODED_BYTES, gt=0)


class _WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _URL(_WireModel):
    url: str


class _Text(_WireModel):
    type: Literal["text"]
    text: str


class _Image(_WireModel):
    type: Literal["image_url"]
    image_url: _URL


class _Message(_WireModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[Annotated[_Text | _Image, Field(discriminator="type")]]

    @model_validator(mode="after")
    def validate_content(self) -> _Message:
        if self.role == "assistant" and not isinstance(self.content, str):
            raise ValueError("assistant history must contain the raw response string")
        if isinstance(self.content, list):
            if not self.content:
                raise ValueError("content must not be empty")
            if self.role != "user" and any(not isinstance(part, _Text) for part in self.content):
                raise ValueError("media is supported only in user messages")
        return self


class _TemplateKwargs(_WireModel):
    enable_thinking: bool = False


class _ChatRequest(_WireModel):
    model: str
    messages: list[_Message] = Field(min_length=1)
    stream: bool = False
    max_tokens: int = Field(default=256, gt=0)
    temperature: float = Field(default=0.0, ge=0)
    top_p: float = 1.0
    n: int = 1
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    top_k: int = Field(default=0, ge=0)
    chat_template_kwargs: _TemplateKwargs = Field(default_factory=_TemplateKwargs)

    @model_validator(mode="after")
    def validate_request(self) -> _ChatRequest:
        if self.top_p != 1.0:
            raise ValueError("top_p must be 1.0")
        if self.n != 1:
            raise ValueError("n must be the integer 1")
        if self.presence_penalty != 0.0:
            raise ValueError("presence_penalty must be 0.0")
        if self.frequency_penalty != 0.0:
            raise ValueError("frequency_penalty must be 0.0")
        if self.messages[-1].role != "user":
            raise ValueError("the conversation must end with a user message")
        return self


@dataclass(frozen=True)
class _GenerationOutcome:
    finish_reason: Literal["stop", "length"]
    generated_tokens: int


def _validate_diagnostics(diagnostics: dict[str, Any]) -> _GenerationOutcome:
    finish_reason = diagnostics["finish_reason"]
    if finish_reason not in ("stop", "length"):
        raise RuntimeError(f"engine ended without a successful finish reason: {finish_reason!r}")
    generated_tokens = diagnostics["generated_tokens"]
    if isinstance(generated_tokens, bool) or not isinstance(generated_tokens, int) or generated_tokens < 0:
        raise RuntimeError(f"engine returned invalid generated_tokens: {generated_tokens!r}")
    return _GenerationOutcome(finish_reason=finish_reason, generated_tokens=generated_tokens)


def _error(message: str, *, code: str, kind: str = "invalid_request_error") -> dict:
    return {"error": {"message": message, "type": kind, "param": None, "code": code}}


def _observation(payload: _ChatRequest, cfg: ChatServerCfg) -> BaseObservation:
    messages: list[Message] = []
    remaining_bytes = cfg.max_decoded_bytes
    for message in payload.messages:
        content: list[Content] = []
        if isinstance(message.content, str):
            if message.role == "assistant":
                from ora.inference.qwen3_5_video_chat import parse_assistant_content

                content = parse_assistant_content(message.content)
            else:
                content = [{"type": "text", "text": message.content}]
        else:
            for part in message.content:
                if isinstance(part, _Text):
                    content.append({"type": "text", "text": part.text})
                else:
                    prefix = "data:image/png;base64,"
                    if not part.image_url.url.startswith(prefix):
                        raise ValueError("image_url.url must be a PNG base64 data URL")
                    data = base64.b64decode(part.image_url.url[len(prefix) :], validate=True)
                    with Image.open(io.BytesIO(data)) as image:
                        if image.format != "PNG":
                            raise ValueError("image data must be PNG")
                        decoded_bytes = image.width * image.height * 3
                        if decoded_bytes > remaining_bytes:
                            raise HTTPException(413, "decoded media exceeds max_decoded_bytes")
                        content.append({"type": "image", "image": image.convert("RGB")})
                    remaining_bytes -= decoded_bytes
        messages.append({"role": message.role, "content": content})
    return BaseObservation(kind="vlm", messages=messages)


def create_app(engine: ChatEngine, cfg: ChatServerCfg) -> FastAPI:
    """Build an API around an already loaded engine."""
    app = FastAPI(root_path=cfg.root_path)
    lock = threading.Lock()

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            _error(str(exc.detail), code=str(exc.status_code)), status_code=exc.status_code, headers=exc.headers
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(_error(str(exc), code="invalid_request"), status_code=400)

    @app.exception_handler(Exception)
    async def server_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("chat request failed")
        return JSONResponse(_error(str(exc), kind="server_error", code="engine_error"), status_code=500)

    async def admit() -> AsyncIterator[dict]:
        if not lock.acquire(blocking=False):
            raise HTTPException(429, "model is busy", headers={"Retry-After": "1"})
        state = {"iterator": None, "needs_reset": False}
        try:
            yield state
        finally:
            # Cancellation must wait for an in-flight next() before closing the native generator.
            with anyio.CancelScope(shield=True):
                try:
                    try:
                        if state["iterator"] is not None:
                            await anyio.to_thread.run_sync(state["iterator"].close)
                    finally:
                        if state["needs_reset"]:
                            await anyio.to_thread.run_sync(engine.reset)
                finally:
                    lock.release()

    @app.get("/status")
    async def status() -> dict:
        return {"model": cfg.model_name, "busy": lock.locked()}

    @app.get("/health")
    async def health() -> dict:
        return {**await status(), "pid": os.getpid()}

    @app.get("/v1/models")
    async def models() -> dict:
        return {
            "object": "list",
            "data": [{"id": cfg.model_name, "object": "model", "created": 0, "owned_by": "ora"}],
        }

    @app.post("/v1/chat/completions")
    async def completions(request: Request, state: dict = Depends(admit, scope="request")):
        started = time.monotonic()
        try:
            content_length = request.headers.get("content-length")
            if content_length is not None and int(content_length) > cfg.max_request_bytes:
                raise HTTPException(413, "request exceeds max_request_bytes")
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > cfg.max_request_bytes:
                    raise HTTPException(413, "request exceeds max_request_bytes")
                body.extend(chunk)
            payload = _ChatRequest.model_validate(json.loads(body))
            if payload.model != cfg.model_name:
                raise HTTPException(404, f"unknown model: {payload.model}")
            if payload.max_tokens > cfg.max_new_tokens:
                raise HTTPException(413, "max_tokens exceeds max_new_tokens")
            obs = await anyio.to_thread.run_sync(_observation, payload, cfg)
            prefix = await anyio.to_thread.run_sync(
                lambda: engine.adapter.prepare_text_prefix(
                    obs, enable_thinking=payload.chat_template_kwargs.enable_thinking
                )
            )
            prompt_tokens = prefix["input_ids"].numel()
            if prompt_tokens > cfg.max_input_tokens:
                raise HTTPException(413, "chat prefix exceeds max_input_tokens")
        except Image.DecompressionBombError as exc:
            raise HTTPException(413, str(exc)) from exc
        except (ValueError, OSError, ValidationError, binascii.Error, UnidentifiedImageError) as exc:
            raise HTTPException(400, str(exc)) from exc

        state["needs_reset"] = True
        generate = engine.stream_text_deltas
        if not payload.stream:
            generate = getattr(engine, "complete_text_deltas", generate)
        iterator = generate(
            obs,
            max_new_tokens=payload.max_tokens,
            temperature=payload.temperature,
            top_k=payload.top_k,
            enable_thinking=payload.chat_template_kwargs.enable_thinking,
            model_input=prefix,
        )
        state["iterator"] = iterator
        response_id = "chatcmpl-" + uuid.uuid4().hex
        created = int(time.time())
        outcome: _GenerationOutcome | None = None

        async def text_deltas() -> AsyncIterator[str]:
            nonlocal outcome
            end = object()
            while True:
                text = await anyio.to_thread.run_sync(next, iterator, end)
                if text is end:
                    break
                yield text
            state["iterator"] = None
            await anyio.to_thread.run_sync(iterator.close)
            diagnostics = engine.last_diagnostics
            outcome = _validate_diagnostics(diagnostics)
            logger.info(
                "chat %s tokens=%s prefill=%s decode=%s cache_reused=%s elapsed=%.3f",
                response_id,
                outcome.generated_tokens,
                diagnostics["prefill_seconds"],
                diagnostics["decode_seconds"],
                diagnostics["cache_reused"],
                time.monotonic() - started,
            )

        if not payload.stream:
            content = "".join([text async for text in text_deltas()])
            if outcome is None:
                raise RuntimeError("generation ended without diagnostics")
            response = {
                "id": response_id,
                "object": "chat.completion",
                "created": created,
                "model": cfg.model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": outcome.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": outcome.generated_tokens,
                    "total_tokens": prompt_tokens + outcome.generated_tokens,
                },
            }
            state["needs_reset"] = False
            return JSONResponse(response)

        def event(delta: dict, finish_reason: str | None = None) -> str:
            return (
                "data: "
                + json.dumps(
                    {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": cfg.model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                    },
                    ensure_ascii=False,
                )
                + "\n\n"
            )

        async def stream() -> AsyncIterator[str]:
            yield event({"role": "assistant"})
            try:
                async for text in text_deltas():
                    yield event({"content": text})
                if outcome is None:
                    raise RuntimeError("generation ended without diagnostics")
                yield event({}, outcome.finish_reason)
                yield "data: [DONE]\n\n"
                state["needs_reset"] = False
            except Exception as exc:
                logger.exception("chat %s failed", response_id)
                yield "data: " + json.dumps(_error(str(exc), kind="server_error", code="engine_error")) + "\n\n"

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
