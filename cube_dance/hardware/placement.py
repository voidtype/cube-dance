"""Place each real fixture's pixels on the physical cube.

Everything is a :class:`Face`: one flat panel with a centre, two in-plane half
vectors and an outward normal. Corners have up to three 350 mm faces with six
strips each (four sides + an X); beams and columns have long panels with two
parallel strips. Which faces exist, which strip goes where, and all dimensions
come from ``fixture_map.toml`` -- this module only does the geometry.

The truss itself stays the 2.6 m cube of ``reference/whole_cube.scad``. Corner boxes
are 350 mm on a 300 mm truss corner, so they stand proud of it by 50 mm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import AXIS_Y, CubeConfig
from ..geometry import Corner, build_corners, build_edges
from ..led_topology import GROUP_CORNER, GROUP_EDGE
from .mapping import FixtureMapConfig, MappedFixture, corner_face

_UP = np.array([0.0, 1.0, 0.0])
_EDGE_INDEX = {(e.axis, e.fixed): e.index for e in build_edges()}


@dataclass(frozen=True)
class Face:
    """One panel. ``u``/``v`` are half extents; for a viewer outside, u = right, v = up."""

    name: str
    center: np.ndarray
    u: np.ndarray
    v: np.ndarray
    normal: np.ndarray


@dataclass(frozen=True)
class Placement:
    """A fixture's resolved geometry: per-pixel positions + normals + identity."""

    positions: np.ndarray  # (k, 3) float32, metres, centred
    normals: np.ndarray    # (k, 3) float32, outward unit
    group: int             # GROUP_EDGE / GROUP_CORNER
    element_id: int        # edge 0..11 or corner 0..7
    face: Face


def _run(p0: np.ndarray, p1: np.ndarray, k: int, pitch: float, reverse: bool) -> np.ndarray:
    """``k`` LEDs at ``pitch`` centred on p0->p1, squeezed only if they don't fit."""
    d = p1 - p0
    length = float(np.linalg.norm(d))
    half = min(pitch * (k - 1), length) / 2.0
    t = np.linspace(-half, half, k)
    if reverse:
        t = t[::-1]
    return ((p0 + p1) / 2.0 + t[:, None] * (d / length)).astype(np.float32)


def _outer_normals(corner: Corner) -> tuple[np.ndarray, np.ndarray]:
    """(left, right) vertical outward normals, for a viewer outside facing the corner."""
    sx, _, sz = corner.signs
    nx, nz = np.array([sx, 0.0, 0.0]), np.array([0.0, 0.0, sz])
    return (nz, nx) if sx * sz > 0 else (nx, nz)


def _corner_face(corner: Corner, name: str, cfg: CubeConfig, size: float) -> Face:
    left, right = _outer_normals(corner)
    normal = {"left": left, "right": right, "top": _UP * corner.signs[AXIS_Y]}[name]
    # Seen from above, "up" on the page is toward the rear of the cube.
    up = np.array([0.0, 0.0, -1.0]) if name == "top" else _UP
    box = np.array(corner.signs) * (cfg.edge_half + size / 2.0)
    return Face(name, box + normal * size / 2.0, np.cross(up, normal) * size / 2.0, up * size / 2.0, normal)


def _place_corner(mf: MappedFixture, corner: Corner, cfg: CubeConfig, conf: FixtureMapConfig) -> Placement:
    face = _corner_face(corner, corner_face(mf.raw.section), cfg, conf.panels["corner_size_m"])
    parts = mf.raw.section.split("_")
    if parts[0] == "vertical":
        part = "side"
    elif parts[2] == "diag":
        part = "diag-right" if "diag-right" in mf.raw.name else "diag-left"
    else:
        part = parts[2]

    inset = 1.0 - conf.panels["corner_strip_inset_m"] / (conf.panels["corner_size_m"] / 2.0)

    def at(c: str) -> np.ndarray:  # "tl", "tr", "br", "bl"
        return (face.center + face.u * inset * (1 if c[1] == "r" else -1)
                + face.v * inset * (1 if c[0] == "t" else -1))

    a, b = conf.corner_layout[part].split(">")
    k = mf.raw.led_count
    pts = _run(at(a), at(b), k, 1.0 / conf.panels["leds_per_m"], mf.assoc.reverse)
    return Placement(pts, np.tile(face.normal.astype(np.float32), (k, 1)), GROUP_CORNER, corner.index, face)


def _place_long(mf: MappedFixture, corners: list[Corner], cfg: CubeConfig, conf: FixtureMapConfig) -> Placement:
    spec = conf.long_strip(mf.raw)
    if spec is None:
        raise ValueError(f"{mf.raw.name}: no [[long_strip]] entry in {conf.path}")
    p, vtx = conf.panels, mf.raw.vertex
    start = corners[conf.vertices[vtx]]
    a = np.array(start.signs, dtype=float)
    mid = (cfg.edge_half + cfg.half) / 2.0           # beam centre-line offset
    depth = cfg.beam_width_m / 2.0 + p["long_standoff_m"]  # centre-line -> panel face

    if spec.face.startswith(("in-", "out-")):  # column, bottom to top
        axis, along = AXIS_Y, _UP
        left, right = _outer_normals(start)
        # Going round the column from out-left: out-right, in-left, in-right.
        normal = {"out-left": left, "out-right": right, "in-left": -left, "in-right": -right}[spec.face]
        side = np.cross(_UP, normal) * (1 if spec.line == "right" else -1)
    else:
        b = np.array(corners[conf.vertices[conf.beams[vtx]]].signs, dtype=float)
        along = (b - a) / 2.0
        axis = int(np.argmax(np.abs(along)))
        out = a * (1 - np.abs(along)) * np.array([1.0, 0.0, 1.0])
        normal = {"up": _UP, "down": -_UP, "out": out, "in": -out}[spec.face]
        side = {"in": -out, "out": out, "top": _UP, "bottom": -_UP}[spec.line]

    fixed = np.array([0.0 if d == axis else a[d] for d in range(3)])
    center = fixed * mid + normal * depth
    half_w, half_l = p["long_width_m"] / 2.0, p["long_length_m"] / 2.0
    v = np.cross(normal, along)
    face = Face(spec.face, center, along * half_l, v * half_w, normal)

    line = center + side * (half_w - p["long_strip_inset_m"])
    k = mf.raw.led_count
    pts = _run(line - face.u, line + face.u, k, 1.0 / p["leds_per_m"], mf.assoc.reverse != spec.reverse)
    edge = _EDGE_INDEX[(axis, tuple(int(a[d]) for d in range(3) if d != axis))]
    return Placement(pts, np.tile(normal.astype(np.float32), (k, 1)), GROUP_EDGE, edge, face)


def place_fixture(
    mf: MappedFixture, cfg: CubeConfig, conf: FixtureMapConfig, corners: list[Corner] | None = None
) -> Placement:
    """Resolve one addressable fixture to per-pixel positions + normals + identity."""
    corners = corners or build_corners()
    if corner_face(mf.raw.section) is not None:
        cid = mf.assoc.element_id if mf.assoc.element_id is not None else conf.vertices[mf.raw.vertex]
        return _place_corner(mf, corners[cid], cfg, conf)
    return _place_long(mf, corners, cfg, conf)
