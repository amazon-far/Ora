"""Warm a streaming backend before its server accepts clients.

A fresh streaming backend pays one-time setup (kernel compilation and autotuning, CUDA-graph capture, workspace and
allocator growth) inside the first turn it serves. This can leave a robot or simulator waiting at the start of
its first episode. This runs one throwaway episode on synthetic
observations of the served camera/state contract, so the first real episode opens warm. The session is closed
afterwards; nothing it produced is kept.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence

import numpy as np

from ora.inference.streaming.backend import BackendTaskDoneEvent, EpisodeContext, StreamingObservation

DEFAULT_WARMUP_PROMPT = "pick up the objects and put them in the bin"


def _plausible_state(norm_stats, state_dim: int) -> np.ndarray:
    """Mid-range state from the norm stats (keeps rotation fields valid), else zeros."""
    stats = getattr(norm_stats, "state", None) or {}
    for low, high in (("q01", "q99"), ("min", "max")):
        if low in stats and high in stats and len(stats[low]) == state_dim:
            return ((np.asarray(stats[low]) + np.asarray(stats[high])) / 2).astype(np.float32)
    if "mean" in stats and len(stats["mean"]) == state_dim:
        return np.asarray(stats["mean"], dtype=np.float32)
    return np.zeros(state_dim, dtype=np.float32)


async def warm_up_backend(
    backend,
    *,
    camera_shapes: Sequence[tuple[int, int, int]],
    state_dim: int,
    action_space_id: str,
    norm_stats,
    turns: int,
    prompt: str = DEFAULT_WARMUP_PROMPT,
) -> None:
    """Run ``turns`` observation turns (the opening plan, then whatever the model routes) and discard them.

    A turn that completes the task leaves its session terminal; the remaining turns continue in a fresh throwaway
    session, so every requested turn still runs and the server always reaches its listening state.
    """
    if turns <= 0:
        return
    started = time.monotonic()
    context = EpisodeContext(
        session_id="startup-warmup",
        prompt=prompt,
        robot_id="startup-warmup",
        action_space_id=action_space_id,
    )
    rng = np.random.default_rng(0)
    state = _plausible_state(norm_stats, state_dim)
    events: Counter[str] = Counter()
    first_turn_s = None
    session = await backend.open_session(context)
    seq = 0
    try:
        for turn in range(turns):
            observation = StreamingObservation(
                observation_seq=seq,
                capture_time_ns=time.monotonic_ns(),
                deadline_budget_ms=60_000.0,
                images=tuple(rng.integers(0, 256, size=shape, dtype=np.uint8) for shape in camera_shapes),
                state=state,
            )
            seq += 1
            turn_started = time.monotonic()
            task_done = False
            async for event in session.infer(observation):
                events[type(event).__name__] += 1
                task_done |= isinstance(event, BackendTaskDoneEvent)
            if first_turn_s is None:
                first_turn_s = time.monotonic() - turn_started
            if task_done and turn + 1 < turns:
                await session.close()
                session = await backend.open_session(context)
                seq = 0
    finally:
        await session.close()
    print(
        f"STARTUP_WARMUP turns={turns} first_turn_s={first_turn_s:.2f} total_s={time.monotonic() - started:.2f} "
        f"events={dict(events)}",
        flush=True,
    )
