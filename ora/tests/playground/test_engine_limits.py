"""What the playground's own clients do when an engine reaches a limit, for each engine's message.

A model server reports a full context as an error frame whose text is the engine's (the streaming server sends a
backend's exception as ``"<type>: <text>"`` with the code ``backend_error`` and closes the session). The pilot and
the suite recognise that text: the pilot sends a piloted robot home and into gravity compensation, the suite scores
the trial at once as ``token_limit``. Any other error is an infrastructure failure: no homing, and the suite's
worker runs the trial again. These tests drive ``Pilot.model_down`` and ``Suite.trial`` with the engines'
messages; the suite runs against a station and a model server that speak just enough of the two protocols.
"""

import asyncio
import json
from types import SimpleNamespace

import msgpack
import pytest
import websockets

from ora.playground import server, suite

pytestmark = pytest.mark.cpu

CONTEXT_FULL = [
    "RuntimeError: context budget exhausted: the episode must be reset",  # SGLang (serving/sglang/serve.py)
    "ValueError: not enough remaining context for a chat reply",  # FlashRT's media turns
    "ValueError: chat prefill/reply exceeds fixed K/V capacity",
    "RuntimeError: token_limit: context full",  # FlashRT (flash_rt/models/ora/program_rtx.py)
]
OTHER = [
    "RuntimeError: CUDA error: out of memory",
    "RuntimeError: text turn exceeded max_text_tokens",  # FlashRT
    "ValueError: text_top_k 80 at text temperature 0.1: this server samples text from the top 1 to 64 tokens",
]


def _error(message):
    return {"protocol_version": 6, "type": "error", "session_id": "s", "code": "backend_error", "message": message}


def test_pilot_and_suite_share_one_pattern():
    assert server.CONTEXT_LIMIT.pattern == suite.TOKEN_LIMIT.pattern
    for message in CONTEXT_FULL:
        assert suite.TOKEN_LIMIT.search(message), message
    for message in OTHER:
        assert not suite.TOKEN_LIMIT.search(message), message


class _Socket:
    def __init__(self):
        self.sent = []

    async def send(self, data):
        self.sent.append(server._unpack(data))


@pytest.mark.parametrize("message", CONTEXT_FULL + OTHER)
def test_pilot_homes_a_piloted_robot_only_at_the_context_limit(message):
    async def run():
        pilot = server.Pilot()
        pilot.on, pilot.station = True, _Socket()
        frame = await pilot.model_down(server._pack(_error(message)))
        return pilot.station.sent, server._unpack(frame)

    to_station, to_browser = asyncio.run(run())
    if message in CONTEXT_FULL:
        assert to_station == [{"type": "home", "id": "context-limit-home", "relax": True}]
        assert to_browser["context_limit"] is True and to_browser["pilot_homing"] is True
    else:
        assert to_station == []
        assert "context_limit" not in to_browser


async def _station(socket):
    """A station for one trial: the scene succeeded, every executed chunk is followed by a capture."""
    capture = {"shapes": [[2, 2, 3]] * 3, "images": [b"jpeg"] * 3, "state": b"state", "metrics": {"success": True}}
    await socket.send(msgpack.packb({"preset": "abc-sim", "sim_clock": "realtime"}))
    async for data in socket:
        m = msgpack.unpackb(data)
        if m["type"] == "reset":
            await socket.send(msgpack.packb({"type": "reply", "id": m["id"], "prompt": "do the task"}))
        elif m["type"] == "capture":
            await socket.send(msgpack.packb({"type": "reply", "id": m["id"], **capture}))
        elif m["type"] == "execute":
            if "pipeline" in m:
                await socket.send(msgpack.packb({"type": "capture", **capture}))
            reply = {"type": "reply", "id": m["id"], "metrics": capture["metrics"], "timing": {}}
            await socket.send(msgpack.packb(reply))


def _model(message, chunks_before):
    """A model server that answers ``chunks_before`` observations with an action chunk, then fails as the streaming
    server reports a backend's exception: the error frame, then close code 1011."""

    async def serve(socket):
        hello = {"type": "server_hello", "action_space_id": "space", "decode_options_override": True}
        await socket.send(msgpack.packb(hello))
        answered = 0
        async for data in socket:
            m = msgpack.unpackb(data, raw=False)
            if m["type"] != "observation":
                continue
            if answered == chunks_before:
                await socket.send(msgpack.packb(_error(message)))
                await socket.close(code=1011, reason="streaming backend error")
                return
            answered += 1
            chunk = {"type": "action_chunk", "actions": [[0.0]], "turn_id": answered}
            await socket.send(msgpack.packb({**chunk, "observation_seq": m["observation_seq"]}))

    return serve


async def _trial(tmp_path, monkeypatch, message, chunks_before):
    config = tmp_path / "suite.json"
    config.write_text(json.dumps({"tasks": [], "seeds": [], "num_chunks": 4, "request_timeout": 5}))
    monkeypatch.setattr(suite, "revisions", lambda: {"ora": None, "abc_rigor_pinned": None, "abc_rigor": None})
    runner = suite.Suite(SimpleNamespace(suite=str(config), out=str(tmp_path), record=None))
    (tmp_path / "task").mkdir()
    async with websockets.serve(_station, "127.0.0.1", 0) as station, \
            websockets.serve(_model(message, chunks_before), "127.0.0.1", 0) as model:  # fmt: skip
        ports = [s.sockets[0].getsockname()[1] for s in (station, model)]
        return await asyncio.wait_for(runner.trial(*ports, "task", 0), 20)


@pytest.mark.parametrize("chunks_before", [0, 2])
@pytest.mark.parametrize("message", CONTEXT_FULL)
def test_suite_scores_a_full_context_at_once(tmp_path, monkeypatch, message, chunks_before):
    result = asyncio.run(_trial(tmp_path, monkeypatch, message, chunks_before))
    assert result["termination_reason"] == "token_limit"
    assert (result["status"], result["success"], result["scene_success"]) == ("error", False, True)
    assert message in result["error"]
    assert result["chunks"] == chunks_before


@pytest.mark.parametrize("message", OTHER)
def test_suite_leaves_other_failures_to_its_retries(tmp_path, monkeypatch, message):
    with pytest.raises(RuntimeError, match="backend_error"):  # the worker counts an attempt and queues the trial again
        asyncio.run(_trial(tmp_path, monkeypatch, message, 1))
