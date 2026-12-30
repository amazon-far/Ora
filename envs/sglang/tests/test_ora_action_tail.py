"""Five-slot Ora turns using the public generator, actor and pinned attention state."""

import asyncio
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch
from sglang.srt.session.attention_eviction import AttentionEvictionState

from ora.inference.streaming.backend import (
    ActionChunkEvent,
    BackendActionResult,
    BackendTextDeltaEvent,
    EpisodeContext,
    Route,
    RouteEvent,
    SessionErrorEvent,
    StreamingChat,
    StreamingObservation,
    TextDoneEvent,
)
from ora.inference.streaming.session import EpisodeSessionActor
from serving.sglang.serve import PreparedTurn, SglangBackend

HEADER, END, NL, THINK, DONE, GUARDED = 1, 2, 3, 4, 5, 10
TEXT = [THINK, 6, 7, END, NL, HEADER]
CODES = [30, 32, 34, 36, 38]
REPLACEMENT = [*CODES[:-1], 39]
APPENDED = ([], {"type": "length", "length": 0})
pytestmark = pytest.mark.asyncio


def _prepared():
    return PreparedTurn(torch.tensor([HEADER, 7]), torch.arange(2).expand(3, -1), None, None)


async def _session(backend, name="episode"):
    context = EpisodeContext(name, "instruction", "robot", "space", seed=52)
    session = await SglangBackend.open_session(backend, context)
    session.opened = True
    return session


def _obs(seq):
    return StreamingObservation(seq, 10, 2_000, (np.zeros((1, 1, 3), np.uint8),), np.zeros(1, np.float32))


def _sample(ids=CODES, fired=False):
    return ids, {"type": "length", "length": 5, "ora_guard_fired": fired}


def _five_slots(*outputs, speculation="text-only", action_tail="combined"):
    """Script engine replies but run every request through native per-session attention eviction."""
    b = SimpleNamespace(
        speculation=speculation,
        action_tail=action_tail,
        force_opening_reasoning=False,
        engine=SimpleNamespace(requests=[], server_args=SimpleNamespace(enable_deterministic_inference=True)),
        session_cfg=SimpleNamespace(max_context_tokens=64, max_text_tokens=16, newline_token_id=NL),
        adaptive_action_temperature=True,
        prevent_repeats=True,
        default_sampling=[0.0, 10, 0.05, 25],
        processor="mask",
        policy=SimpleNamespace(
            terminal_id=HEADER,
            terminal_b_id=GUARDED,
            prepare_gpu=lambda *args: _prepared(),
            protocol=SimpleNamespace(
                action_schedule=[(i, i + 1) for i in CODES],
                think_token_id=THINK,
                stop_token_id=END,
                done_token_id=DONE,
                model_dump_json=lambda: "{}",
            ),
            tokenizer=SimpleNamespace(decode=lambda *args, **kwargs: "text"),
        ),
        fsq=SimpleNamespace(),
    )
    b.fsq.decode = AsyncMock(side_effect=lambda ids: np.tile(np.asarray(ids, np.float32), (2, 4)))
    b.engine.states = defaultdict(AttentionEvictionState)
    responses = iter(outputs)

    async def generate(**request):
        b.engine.requests.append(request)
        params = request["session_params"]
        state = b.engine.states[params["id"]]
        req = state.prepare(
            request["input_ids"],
            params["mrope_positions"],
            evict_to=params.get("evict_attention_to"),
            keep_first_token_ids=params.get("evict_attention_keep_first_token_ids"),
            prefill_only=request["sampling_params"]["max_new_tokens"] == 0,
        )
        response = next(responses)
        if callable(response):
            try:
                response = await response()
            except BaseException:
                state.abort(req)
                raise
        ids, reason = response if isinstance(response, tuple) else (response, {"type": "stop"})
        # Like the pinned worker, leave only the last sampled token unconsumed.
        state.finish(
            req, input_ids=req.input_ids, output_ids=ids, consumed_len=len(req.input_ids) + max(0, len(ids) - 1)
        )
        meta = dict(
            id=request["rid"], finish_reason=reason, prompt_tokens=len(req.input_ids), completion_tokens=len(ids)
        )
        return dict(output_ids=ids, meta_info=meta)

    b.engine.async_generate = generate
    return b


async def _reason_act_twice_then_reason(speculation, action_tail):
    combined = action_tail == "combined"
    actions = (
        [_sample(), APPENDED, _sample(REPLACEMENT, fired=True), APPENDED]
        if combined
        else [[*CODES, END, NL, HEADER], [*REPLACEMENT, END, NL, GUARDED]]
    )
    b = _five_slots(TEXT, *actions, TEXT, speculation=speculation, action_tail=action_tail)
    b.force_opening_reasoning = True
    # Distinguish the prompt position from the resident length, including on the retained header turn.
    prompt = _prepared()
    prompt.position_ids = torch.tensor([[0, 1], [0, 4], [0, 1]])
    prompt.pixel_values, prompt.image_grid_thw = torch.ones(4, 3), torch.tensor([[1, 2, 2]])
    b.policy.prepare_gpu = lambda *args: prompt
    s = await _session(b)
    state = b.engine.states[s.session.session_id]
    prefix = (HEADER, 7, *TEXT[:-1])
    route, delta = [e async for e in s.infer(_obs(1))]
    assert route.route == Route.TEXT and delta.token_ids == (6, 7)
    assert s.session.pending_header and state.input_ids == (*prefix, HEADER)
    prefix_positions = tuple(axis[:-1] for axis in state.positions)

    for seq, codes in enumerate([CODES, REPLACEMENT], 2):
        before = len(b.engine.requests)
        route, result = [e async for e in s.infer(_obs(seq))]
        assert route.route == Route.ACTION and route.token_id == codes[0]
        assert isinstance(result, BackendActionResult) and result.token_ids == tuple(codes)
        np.testing.assert_array_equal(result.actions, np.tile(codes, (2, 4)))
        assert s.prev_action == codes and s.repeat_slot == (4 if seq == 2 else 3)
        assert s.next_temperature == pytest.approx(0.05 if seq == 2 else 0.15)
        assert not s.session.pending_header and s.session.next_position == 10
        assert state.committed_len == s.session.resident_tokens == len(prefix)
        assert state.positions == prefix_positions
        # Two prompt tokens, five codes and two closers per action, even when the header was pending.
        assert state.input_ids == prefix and state.physical_tokens == len(prefix) + (seq - 1) * 9
        sample, *tail = b.engine.requests[before:]
        assert sample["input_ids"] == sample["image_data"][0]["input_ids"] == ([7] if seq == 2 else [HEADER, 7])
        params = sample["sampling_params"]["custom_params"]
        assert params["guard"] == (None if seq == 2 else [4, *CODES])
        assert params.get("ora_text_only", False) is (speculation == "text-only")
        assert params.get("ora_combined", False) is combined
        if combined or speculation == "text-only":
            assert params["ora_action_ids"] == [30, 31]
        keep = sample["session_params"]["evict_attention_keep_first_token_ids"]
        assert set(keep) == ({THINK, 30, 31} if combined else {THINK})
        if combined:
            # The largest prompt coordinate is 14. The five generated codes occupy positions 15–19.
            (append,) = tail
            assert append["input_ids"] == [END, NL]
            assert append.get("image_data") is None and append.get("video_data") is None
            assert append["sampling_params"]["max_new_tokens"] == 0
            assert append["sampling_params"]["custom_params"] == {"ora_action_tail": True}
            assert append.get("custom_logit_processor") is None
            assert append["session_params"] == {
                "id": s.session.session_id,
                "evict_attention_to": len(prefix),
                "mrope_positions": [[20, 21]] * 3,
            }
        else:
            assert not tail

    route, delta = [e async for e in s.infer(_obs(4))]
    assert route.route == Route.TEXT and isinstance(delta, BackendTextDeltaEvent) and delta.token_ids == (6, 7)
    assert b.engine.requests[-1]["sampling_params"]["custom_params"]["sampling"][2] == pytest.approx(0.15)
    assert b.engine.requests[-1]["input_ids"] == [HEADER, 7]
    assert state.input_ids == (*prefix, *prefix, HEADER) and s.session.pending_header
    assert state.committed_len == s.session.resident_tokens == 14 and s.session.next_position == 20
    assert state.physical_tokens == 32 and s.turns == 4
    assert b.fsq.decode.await_count == 2
    ids = [q["rid"] for q in b.engine.requests]
    assert len(set(ids)) == len(ids) == (6 if combined else 4)
    # A state-only append must not consume a sampling seed or change the next guard draw.
    samples = [q["sampling_params"] for q in b.engine.requests if q["sampling_params"]["max_new_tokens"]]
    return [(p["sampling_seed"], p["custom_params"].get("guard_draw")) for p in samples]


@pytest.mark.parametrize("speculation", ["all", "none", "text-only"])
async def test_action_options_preserve_chunk_guard_and_history(speculation):
    legacy = await _reason_act_twice_then_reason(speculation, "legacy")
    combined = await _reason_act_twice_then_reason(speculation, "combined")
    assert combined == legacy


async def test_direct_chat_keeps_its_own_reply_boundary():
    direct = 11
    b = _five_slots([direct, 6, END, NL, HEADER], _sample(), APPENDED)
    prompt = _prepared()
    prompt.reply_start_token_id = direct
    b.policy.prepare_media = lambda *args: prompt
    s = await _session(b)
    route, delta = [e async for e in s.infer_chat(StreamingChat(text="hello", enable_thinking=False))]
    assert route.route == Route.TEXT and route.token_id == direct and delta.token_ids == (6,)
    (chat,) = b.engine.requests
    assert chat["sampling_params"]["custom_params"]["force"] == direct
    assert direct in chat["session_params"]["evict_attention_keep_first_token_ids"]
    assert s.chat_active and s.session.pending_header
    route, result = [e async for e in s.infer(_obs(1))]
    assert route.route == Route.ACTION and result.token_ids == tuple(CODES)
    assert b.engine.requests[1]["input_ids"] == [7] and not s.chat_active
    assert b.engine.states[s.session.session_id].input_ids == (HEADER, 7, direct, 6, END, NL)


@pytest.mark.parametrize("fail", [False, True])
async def test_chunk_precedes_append_and_only_its_session_waits(fail):
    started, release, published = asyncio.Event(), asyncio.Event(), asyncio.Event()
    events = []

    async def append():
        started.set()
        await release.wait()
        if fail:
            raise RuntimeError("late append failure")
        return APPENDED

    async def send(event):
        events.append(event)
        if isinstance(event, ActionChunkEvent):
            published.set()

    b = _five_slots(_sample(), append, TEXT, TEXT)
    first, other = await _session(b, "first"), await _session(b, "other")
    first.session.close = AsyncMock()
    actor = EpisodeSessionActor(first, send)
    async with asyncio.timeout(5):
        try:
            await actor.submit(_obs(1))
            await started.wait()
            await published.wait()
            route, chunk = [e for e in events if isinstance(e, (RouteEvent, ActionChunkEvent))]
            assert route.route == Route.ACTION and chunk.token_ids == tuple(CODES)
            assert actor.busy and not actor.closed
            state = b.engine.states[first.session.session_id]
            assert state.input_ids[-1] == CODES[-1] and state.committed_len == 6
            await actor.submit(_obs(2))
            route, text = [e async for e in other.infer(_obs(3))]
            assert route.route == Route.TEXT and text.token_ids == (6, 7)
            assert other.prev_action is None and other.session.pending_header
            assert [q["session_params"]["id"] for q in b.engine.requests] == [
                first.session.session_id,
                first.session.session_id,
                other.session.session_id,
            ]
            assert actor.busy
            release.set()
            await actor.wait_idle()
            assert actor.closed is fail
            assert not actor.busy
            assert len([e for e in events if isinstance(e, ActionChunkEvent)]) == 1
            assert b.fsq.decode.await_count == 1
            if fail:
                assert isinstance(events[-1], SessionErrorEvent) and "late append failure" in events[-1].message
                assert len(b.engine.requests) == 3 and state.failed
                first.session.close.assert_awaited_once()
                with pytest.raises(RuntimeError, match="closed"):
                    await actor.submit(_obs(4))
            else:
                assert isinstance(events[-1], TextDoneEvent) and events[-1].observation_seq == 2
                assert len(b.engine.requests) == 4 and state.physical_tokens == 16
                assert b.engine.requests[-1]["sampling_params"]["custom_params"]["guard"] == [4, *CODES]
                first.session.close.assert_not_awaited()
        finally:
            release.set()
            await actor.close()
    first.session.close.assert_awaited_once()


async def test_append_failure_during_fsq_prevents_publication():
    failed = asyncio.Event()

    async def append():
        failed.set()
        raise RuntimeError("early append failure")

    async def decode(ids):
        await failed.wait()
        return np.zeros((2, 20), np.float32)

    b = _five_slots(_sample(), append)
    b.fsq.decode = decode
    s = await _session(b)
    s.session.close = AsyncMock()
    events = []
    actor = EpisodeSessionActor(s, AsyncMock(side_effect=events.append))
    async with asyncio.timeout(5):
        await actor.submit(_obs(1))
        await actor.wait_idle()
    assert actor.closed
    assert not any(isinstance(e, ActionChunkEvent) for e in events)
    assert isinstance(events[-1], SessionErrorEvent) and "early append failure" in events[-1].message
    s.session.close.assert_awaited_once()


async def test_disconnect_drains_pending_append_once():
    started, release = asyncio.Event(), asyncio.Event()

    async def append():
        started.set()
        await release.wait()
        return APPENDED

    b = _five_slots(_sample(), append)
    s = await _session(b)
    stream = s.infer(_obs(1))
    async with asyncio.timeout(5):
        assert (await anext(stream)).route == Route.ACTION
        assert (await anext(stream)).token_ids == tuple(CODES)
        await started.wait()
        closing = asyncio.create_task(stream.aclose())
        await asyncio.sleep(0)
        closing.cancel()
        await asyncio.sleep(0)
        assert not closing.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await closing
    assert b.engine.states[s.session.session_id].input_ids == ()
    assert s.session._tail is None
    assert len(b.engine.requests) == 2 and b.fsq.decode.await_count == 1


async def test_inconsistent_append_acknowledgment_invalidates_session():
    b = _five_slots(_sample(), ([], {"type": "length", "length": 1}))
    s = await _session(b)
    with pytest.raises(RuntimeError, match="commit the combined action tail"):
        async for _ in s.infer(_obs(1)):
            pass
    with pytest.raises(RuntimeError, match="incomplete action session"):
        await anext(s.infer(_obs(2)))
    assert len(b.engine.requests) == 2 and b.fsq.decode.await_count == 1


@pytest.mark.parametrize(
    "invalid",
    [
        (CODES, {"type": "length", "length": 5}),
        (CODES, {"type": "length", "length": 4, "ora_guard_fired": False}),
        _sample(fired=True),
        _sample(fired=1),
        _sample([*CODES[:3], CODES[4], CODES[3]]),
        _sample(CODES[:-1]),
        _sample([*CODES, END]),
    ],
    ids=["missing-guard", "bad-length", "no-guard", "non-bool-guard", "wrong-slot", "short", "overrun"],
)
async def test_invalid_combined_completion_never_reaches_fsq(invalid):
    b = _five_slots(invalid)
    s = await _session(b)
    s.session.close = AsyncMock()
    with pytest.raises(RuntimeError):
        await anext(s.infer(_obs(1)))
    b.fsq.decode.assert_not_awaited()
    assert len(b.engine.requests) == 1
