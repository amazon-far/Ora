"""Shared building blocks for the ``reasoning_pnp_e`` spatial/pattern task group.

These ten tasks (#011, 014-016, 021-026) are spatial-reasoning puzzles:
the robot places graspable cubes/bars into marked regions, grid cells, sequence
slots, or target outlines. Placement checks use object poses and known geometry;
release uses finger contacts. Reward reflects task progress, while success also
requires release, support, and any required prior-stage observations.

The generic engine contract (``GroupTask``, ``SuccessTracker``, ``StageLatch``,
``ReasoningStateEvaluator`` base, ``certify_structure``) comes from ``reasoning_pnp._common``.
The ``Box``/``SceneDef``/``Instance`` scene primitives come from ``group_a.layout``.
This module adds the pieces spatial/pattern tasks need:

* marker decals for regions, grids, and start/end lines,
* ``fully_inside_rect`` /
  ``fully_outside_rect``
  membership with a boundary-ambiguity band,
* ``assign_to_sites`` —
  nearest-site assignment for grid/sequence/row layouts,
* ``footprint_coverage`` —
  rasterised uncovered/excess/overlap fractions of a piece set against a target
  rectangle (for the outline-tiling tasks #014/#015/#016).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np

# Shared mechanics and construction palette.
from ora.sim.abc.tasks.reasoning_pnp._common import (
    FINGER_JOINTS,
    TABLE_TOP_Z,
    ConstructionRandomizer,
    GroupTask,
    ReasoningStateEvaluator,
    StageLatch,
    SuccessTracker,
    certify_structure,
    free_joint_adr,
    scalar_joint_adr,
)
from ora.sim.abc.tasks.reasoning_pnp._predicates import point_in_footprint
from ora.sim.abc.tasks.reasoning_pnp.group_a.common import COLORS
from ora.sim.abc.tasks.reasoning_pnp.group_a.layout import (
    Box,
    Instance,
    SceneDef,
    z_on_table,
)

__all__ = [
    "COLORS",
    "FINGER_JOINTS",
    "TABLE_TOP_Z",
    "SuccessTracker",
    "GroupTask",
    "ReasoningStateEvaluator",
    "certify_structure",
    "free_joint_adr",
    "scalar_joint_adr",
    "Box",
    "Instance",
    "SceneDef",
    "ScatterRandomizer",
    "z_on_table",
    "scene_path",
    "pose",
    "region_marker",
    "line_marker",
    "fully_inside_rect",
    "fully_outside_rect",
    "on_table",
    "assign_to_sites",
    "footprint_coverage",
    "StageLatch",
    "yaw_quat",
    "to_frame",
    "from_frame",
    "rotated_extent",
    "compiled_half",
]

_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

SUPPORT_GAP = 0.010
SUPPORT_PEN = 0.006
BOUNDARY_BAND = 0.005
WORKSPACE_FOOTPRINT_BOUNDS = (0.46, 0.67, -0.32, 0.32)
# Loose pieces have at least 15 mm lateral half-extent, keeping centers at x <= 0.65.
SUPPLY_BOUNDS = (0.46, 0.665, -0.32, 0.32)


class ScatterRandomizer(ConstructionRandomizer):
    """Apply the sampled puzzle, scatter loose supply, and certify its reference."""

    LOOSE_JOINTS: tuple[str, ...] = ()
    SAMPLED_ATTRIBUTES: tuple[str, ...] = ()
    SUPPLY_BOUNDS = SUPPLY_BOUNDS

    def supply_bounds(self, inst: Instance) -> tuple[float, float, float, float]:
        return self.SUPPLY_BOUNDS

    def loose_joints(self, inst: Instance) -> tuple[str, ...]:
        return self.LOOSE_JOINTS

    def destination_regions(self, inst: Instance) -> tuple:
        return self.regions(inst)

    def apply_scene(self, model: Any, data: Any, inst: Instance) -> None:
        """Apply this instance's markers and structured puzzle poses."""

        super().apply_scene(model, data, inst)
        for joint, value in inst.goal.get("structured_poses", {}).items():
            adr = free_joint_adr(model, joint)
            data.qpos[adr : adr + 3] = value["pos"]
            data.qpos[adr + 3 : adr + 7] = value["quat"]

    def regions(self, inst: Instance) -> tuple:
        """Return destination regions that must start empty."""

        raise NotImplementedError

    def finalize_instance(self, inst: Instance, states: dict) -> None:
        for joint, value in inst.goal.get("structured_poses", {}).items():
            states[joint] = {"pos": list(value["pos"]), "quat": list(value["quat"])}
        inst.goal["sampled_attributes"] = {key: inst.goal[key] for key in self.SAMPLED_ATTRIBUTES}


def offset(seed: int) -> np.ndarray:
    """Independent continuous translation for a rigid puzzle layout."""

    return np.random.default_rng(np.random.SeedSequence([int(seed), 241])).uniform([-0.010, -0.018], [0.010, 0.018])


def marker_poses(sites: dict[str, Any]) -> dict[str, list[float]]:
    """Build the welded marker-body positions for named sites."""

    return {f"s30e_marker_{name}": [float(p[0]), float(p[1]), TABLE_TOP_Z + 0.001] for name, p in sites.items()}


def apply_body_positions(model: Any, positions: dict[str, Any]) -> None:
    """Place welded clue bodies at their sampled positions."""

    for name, position in positions.items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise ValueError(f"missing body {name!r}")
        model.body_pos[bid] = position


def apply_colors(model: Any, colors: dict[str, str]) -> None:
    """Paint dedicated per-body materials from sampled visible identities."""

    for body, color in colors.items():
        mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"{body}_mat")
        if mid < 0:
            raise ValueError(f"missing material for body {body!r}")
        model.mat_rgba[mid] = COLORS[color]


def supported_in_workspace(
    positions: np.ndarray, half_z: float, table_z: float, yaws: np.ndarray | float = 0.0
) -> np.ndarray:
    """Require visible spare cubes to rest on the table inside the supply envelope."""

    x0, x1, y0, y1 = WORKSPACE_FOOTPRINT_BOUNDS
    extent = half_z * (np.abs(np.cos(yaws)) + np.abs(np.sin(yaws)))
    return (
        on_table(positions[..., 2], half_z, table_z)
        & (positions[..., 0] >= x0 + extent)
        & (positions[..., 0] <= x1 - extent)
        & (positions[..., 1] >= y0 + extent)
        & (positions[..., 1] <= y1 - extent)
    )


def scene_path(stem: str) -> Path:
    """Absolute path to a group scene XML (``yam_reasoning_pnp_e_<stem>_scene.xml``)."""

    return _MODELS_DIR / f"yam_reasoning_pnp_e_{stem}_scene.xml"


def pose(x: float, y: float, z: float) -> dict[str, list[float]]:
    """Identity-orientation reference pose at ``(x, y, z)``."""

    return {"pos": [float(x), float(y), float(z)], "quat": [1.0, 0.0, 0.0, 0.0]}


# ---------------------------------------------------------------------------
# Visual marker decals (visual-only; never read by scoring)
# ---------------------------------------------------------------------------


def region_marker(name: str, xy: tuple[float, float], half_xy: tuple[float, float], color: str) -> str:
    """A thin, opaque rectangular floor decal marking a region/grid/outline."""

    r, g, b, _ = COLORS[color]
    return (
        f'    <body name="s30e_marker_{name}" pos="{xy[0]:.4f} {xy[1]:.4f} {TABLE_TOP_Z + 0.001:.4f}">'
        f'<geom name="s30e_mk_{name}" type="box" '
        f'size="{half_xy[0]:.4f} {half_xy[1]:.4f} 0.001" contype="0" conaffinity="0" '
        f'rgba="{r:.3f} {g:.3f} {b:.3f} 1"/></body>\n'
    )


def line_marker(name: str, xy: tuple[float, float], *, along: str, length: float, color: str = "slate") -> str:
    """A thin, opaque line decal, oriented ``along`` the ``x`` or ``y`` axis."""

    r, g, b, _ = COLORS[color]
    if along == "x":
        hx, hy = length / 2.0, 0.003
    else:
        hx, hy = 0.003, length / 2.0
    return (
        f'    <body name="s30e_marker_{name}" pos="{xy[0]:.4f} {xy[1]:.4f} {TABLE_TOP_Z + 0.001:.4f}">'
        f'<geom name="s30e_ln_{name}" type="box" '
        f'size="{hx:.4f} {hy:.4f} 0.001" contype="0" conaffinity="0" '
        f'rgba="{r:.3f} {g:.3f} {b:.3f} 1"/></body>\n'
    )


def yaw_quat(yaw: float) -> list[float]:
    """The wxyz quaternion of a rotation by ``yaw`` radians about world +z."""

    return [float(np.cos(yaw / 2.0)), 0.0, 0.0, float(np.sin(yaw / 2.0))]


def to_frame(xy: np.ndarray, center: np.ndarray, yaw: float) -> np.ndarray:
    """Express world XY points in the frame of a region centred at ``center`` and rotated by ``yaw``."""

    d = np.asarray(xy, dtype=np.float64) - np.asarray(center, dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]), axis=-1)


def from_frame(local_xy: np.ndarray, center: np.ndarray, yaw: float) -> np.ndarray:
    """Map XY points from a region's frame (centre ``center``, rotation ``yaw``) to the world."""

    p = np.asarray(local_xy, dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    world = np.stack((c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]), axis=-1)
    return world + np.asarray(center, dtype=np.float64)


def compiled_half(model: Any, geom: str) -> tuple[float, ...]:
    """Half-extents of a compiled box geom at the 0.1 mm precision the scene XML is written with."""

    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
    if gid < 0:
        raise ValueError(f"missing geom {geom!r}")
    return tuple(round(float(v), 4) for v in model.geom_size[gid])


def rotated_extent(half_xy: tuple[float, float], yaw: float) -> tuple[float, float]:
    """World-axis half-extents of a rectangle with local half-extents ``half_xy`` rotated by ``yaw``."""

    c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
    return float(half_xy[0] * c + half_xy[1] * s), float(half_xy[0] * s + half_xy[1] * c)


# ---------------------------------------------------------------------------
# Region membership + support (pure qpos geometry)
# ---------------------------------------------------------------------------


def fully_inside_rect(
    xy: np.ndarray,
    cube_half_xy: float,
    center: np.ndarray,
    half_xy: np.ndarray,
    *,
    band: float = BOUNDARY_BAND,
) -> np.ndarray:
    """Whether an axis-aligned footprint lies wholly inside a rectangle (shrunk by ``band``)."""

    d = np.abs(np.asarray(xy, dtype=np.float64) - np.asarray(center, dtype=np.float64))
    extent = np.asarray(cube_half_xy, dtype=np.float64)
    limit = np.asarray(half_xy, dtype=np.float64) - extent[..., None] - float(band)
    return np.all(d <= limit, axis=-1)


def fully_outside_rect(
    xy: np.ndarray,
    cube_half_xy: float,
    center: np.ndarray,
    half_xy: np.ndarray,
    *,
    band: float = BOUNDARY_BAND,
) -> np.ndarray:
    """Whether a footprint lies wholly outside a rectangle (grown by ``band``)."""

    d = np.abs(np.asarray(xy, dtype=np.float64) - np.asarray(center, dtype=np.float64))
    extent = np.asarray(cube_half_xy, dtype=np.float64)
    limit = np.asarray(half_xy, dtype=np.float64) + extent[..., None] + float(band)
    return np.any(d >= limit, axis=-1)


def on_table(z: np.ndarray, half_z: float, table_z: float, *, tol: float = SUPPORT_GAP) -> np.ndarray:
    """Whether a body's bottom face sits on the table (not stacked/floating)."""

    bottom = np.asarray(z, dtype=np.float64) - float(half_z)
    gap = bottom - float(table_z)
    return (gap <= tol) & (gap >= -SUPPORT_PEN)


def assign_to_sites(xy: np.ndarray, sites: np.ndarray, *, xy_tol: float) -> tuple[list[int], int]:
    """Assign each object to its nearest site within ``xy_tol``.

    Args:
        xy: Object centres ``(n, 2)``.
        sites: Site centres ``(m, 2)``.
        xy_tol: Max centre distance to count as occupying a site.

    Returns:
        ``(per_site_count, n_unassigned)`` — occupancy count per site and the number
        of objects not within ``xy_tol`` of any site.
    """

    xy = np.asarray(xy, dtype=np.float64)
    sites = np.asarray(sites, dtype=np.float64)
    counts = [0] * sites.shape[0]
    n_unassigned = 0
    for p in xy:
        d = np.linalg.norm(sites - p, axis=1)
        j = int(np.argmin(d))
        if d[j] <= xy_tol:
            counts[j] += 1
        else:
            n_unassigned += 1
    return counts, n_unassigned


def _cell_centres(extent: float, res: float, margin: float) -> tuple[np.ndarray, float]:
    """Centres of equal raster cells that tile ``extent`` and continue through the margin.

    The cell count is a multiple of four: tiling pieces are halves and quarters
    of their outline, so every outline edge and every seam between pieces is a
    cell boundary. A sample row lying on one of those lines would count whole
    as overlap or excess as soon as a piece crossed the line by any amount.

    Returns:
        ``(centres, step)`` in the outline's frame; ``step`` is the cell size
        nearest ``res`` that divides ``extent``.
    """

    cells = 4 * max(1, round(extent / (4 * res)))
    step = extent / cells
    ring = int(np.ceil(margin / step))
    return -extent / 2 + (np.arange(-ring, cells + ring) + 0.5) * step, step


def footprint_coverage(
    positions: np.ndarray,
    yaws: np.ndarray,
    halves: list[np.ndarray],
    center: np.ndarray,
    rect_wh: tuple[float, float],
    *,
    res: float = 0.003,
    margin: float = 0.05,
    rect_yaw: float = 0.0,
) -> tuple[float, float, float]:
    """Rasterised coverage of a piece set against a target rectangle.

    The raster is laid out in the rectangle's own frame, so a rotated outline is
    scored exactly like an axis-aligned one.

    Args:
        positions: Piece centres ``(n, 3)`` (or ``(n, 2)``).
        yaws: Piece yaws ``(n,)`` in radians.
        halves: Per-piece ``(hx, hy, ...)`` half-extents.
        center: Target rectangle centre ``(2,)``.
        rect_wh: Target rectangle full ``(width, height)`` in its own frame.
        res: Nominal raster cell size (m); see ``_cell_centres``.
        margin: Extra ring sampled outside the rect (for excess).
        rect_yaw: Rotation of the rectangle about world +z (radians).

    Returns:
        ``(uncovered_frac, excess_frac, overlap_frac)`` — uncovered is the fraction
        of in-rect cells with zero coverage; excess/overlap are out-of-rect-covered
        and doubly-covered cell areas as fractions of the rect area.
    """

    w, h = float(rect_wh[0]), float(rect_wh[1])
    center = np.asarray(center, dtype=np.float64)
    xs, dx = _cell_centres(w, res, margin)
    ys, dy = _cell_centres(h, res, margin)
    gx, gy = np.meshgrid(xs, ys)
    c, s = np.cos(rect_yaw), np.sin(rect_yaw)
    sx = c * gx.ravel() - s * gy.ravel() + center[0]
    sy = s * gx.ravel() + c * gy.ravel() + center[1]
    in_rect = (np.abs(gx.ravel()) <= w / 2) & (np.abs(gy.ravel()) <= h / 2)

    counts = np.zeros(sx.shape[0], dtype=np.int32)
    for i in range(positions.shape[0]):
        inside = point_in_footprint(
            sx - positions[i, 0],
            sy - positions[i, 1],
            yaws[i],
            (float(halves[i][0]), float(halves[i][1])),
            margin_m=0.0,
        )
        counts += inside.astype(np.int32)

    rect_area = w * h
    cell_area = dx * dy
    uncovered = float(np.mean(counts[in_rect] == 0)) if in_rect.any() else 1.0
    overlap = int(np.sum(counts[in_rect] >= 2)) * cell_area / rect_area
    excess = int(np.sum((counts >= 1) & (~in_rect))) * cell_area / rect_area
    return uncovered, excess, overlap
