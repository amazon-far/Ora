"""Outline-tiling coverage must not depend on where the raster meets the seams between pieces."""

from __future__ import annotations

import pytest

pytest.importorskip("abc_sim", reason="Requires the declared envs/abc-sim environment.")

import mujoco
import numpy as np

from ora.sim.abc.scene import AbcSceneCfg
from ora.sim.abc.tasks.reasoning_pnp.group_e.common import footprint_coverage

# The fill-gap layout in its outline's frame: welded bar, welded block, and the block that completes it.
_RECT_WH = (0.10, 0.08)
_HALVES = [(0.05, 0.02), (0.025, 0.02), (0.025, 0.02)]
_LIMITS = (0.03, 0.03, 0.01)  # the tiling tasks' uncovered, excess and overlap maxima
_CORNERS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def _outlines():
    rng = np.random.default_rng(0)
    yield (0.55, 0.0), 0.0
    for _ in range(12):
        yield (rng.uniform(0.50, 0.62), rng.uniform(-0.10, 0.10)), rng.uniform(-np.pi, np.pi)


def _fill_gap_coverage(corner, center, rect_yaw, yaw_error_deg):
    """Coverage with the completing block centred on the open corner, as the placement tiers score it."""
    sx, sy = corner
    local = np.array([[0.0, -sy * 0.02], [-sx * 0.025, sy * 0.02], [sx * 0.025, sy * 0.02]])
    c, s = np.cos(rect_yaw), np.sin(rect_yaw)
    positions = np.asarray(center) + local @ np.array([[c, s], [-s, c]])
    yaws = np.array([rect_yaw, rect_yaw, rect_yaw + np.deg2rad(yaw_error_deg)])
    return footprint_coverage(positions, yaws, _HALVES, np.asarray(center), _RECT_WH, rect_yaw=rect_yaw)


@pytest.mark.parametrize("corner", _CORNERS)
def test_exact_tiling_has_no_uncovered_excess_or_overlapping_cells(corner):
    for center, rect_yaw in _outlines():
        assert _fill_gap_coverage(corner, center, rect_yaw, 0.0) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("yaw_error_deg", [0.01, -0.01, 0.5, -0.5, 2.0, -2.0])
@pytest.mark.parametrize("corner", _CORNERS)
def test_small_yaw_error_stays_within_the_tiling_limits(corner, yaw_error_deg):
    # At 2 degrees the block shares 0.22 % of the outline's area with the welded pieces; the limit is 1 %.
    for center, rect_yaw in _outlines():
        coverage = _fill_gap_coverage(corner, center, rect_yaw, yaw_error_deg)
        assert all(value <= limit for value, limit in zip(coverage, _LIMITS, strict=True)), coverage


@pytest.mark.parametrize("corner", _CORNERS)
def test_large_yaw_error_still_exceeds_the_overlap_limit(corner):
    for center, rect_yaw in _outlines():
        assert _fill_gap_coverage(corner, center, rect_yaw, 25.0)[2] > _LIMITS[2]


def _place(env, poses, centers, yaw_error_deg):
    """Set a reference tiling spread 4 % about its outline centre, so no pieces touch, with alternating yaw errors."""
    centers = np.asarray(centers)
    for index, (joint, pose) in enumerate(poses.items()):
        pos, quat = np.array(pose["pos"]), np.array(pose["quat"])
        distances = np.linalg.norm(centers - pos[:2], axis=1)
        if distances.min() < 0.08:  # a piece of the tiling, not a distractor left in the supply
            center = centers[distances.argmin()]
            pos[:2] = center + 1.04 * (pos[:2] - center)
            yaw = 2 * np.arctan2(quat[3], quat[0]) + np.deg2rad(yaw_error_deg) * (-1) ** index
            quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        adr = env.model.joint(joint).qposadr[0]
        env.data.qpos[adr : adr + 3] = pos
        env.data.qpos[adr + 3 : adr + 7] = quat
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)


@pytest.mark.parametrize("yaw_error_deg", [0.5, -0.5])
@pytest.mark.parametrize(
    "name", ["reasoning_pnp_e_share_pieces", "reasoning_pnp_e_fill_gap", "reasoning_pnp_e_same_pieces"]
)
def test_tiling_tasks_accept_released_pieces_with_a_small_yaw_error(name, yaw_error_deg):
    cfg = AbcSceneCfg()
    env = cfg.module_cls(cfg).make_env(name, render_cameras=False)
    try:
        for seed in range(6):
            _, info = env.reset(seed=seed)
            metadata = info["randomization"].metadata
            goal = metadata["goal"]
            if name.endswith("same_pieces"):
                # The strip only counts after the square outline has been seen complete.
                _place(env, goal["prestage_reference_poses"][0], [goal["square_center"]], yaw_error_deg)
                assert not env.evaluate_task().success[0]
                centers = [goal["strip_center"]]
            elif name.endswith("share_pieces"):
                centers = [goal["region_a_center"], goal["region_b_center"]]
            else:
                centers = [goal["rect_center"]]
            _place(env, metadata["reference_poses"], centers, yaw_error_deg)
            assert env.evaluate_task().success[0], f"seed {seed}"
    finally:
        env.close()
