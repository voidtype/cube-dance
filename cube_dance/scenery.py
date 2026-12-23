"""Optional non-LED scenery to make the simulation feel real: a clay ground,
surrounding bushes (it's a bush doof), and the rig from ``stage.toml`` (deck,
speaker arms, hung tops, sub stack). Rough shapes at real sizes.

Solid scenery is returned as combined (positions, normals, colors) arrays so the
whole lot draws in one call. Marker LEDs are returned separately as additive
points.
"""

from __future__ import annotations

import math

import numpy as np

from .config import CubeConfig
from .stage import load_stage
from .truss import build_arm

# Unit box: 6 faces, each (normal, 4 CCW corner sign-tuples).
_BOX_FACES = [
    ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
    ((0, 0, -1), [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)]),
    ((1, 0, 0), [(1, -1, 1), (1, -1, -1), (1, 1, -1), (1, 1, 1)]),
    ((-1, 0, 0), [(-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)]),
    ((0, 1, 0), [(-1, 1, 1), (1, 1, 1), (1, 1, -1), (-1, 1, -1)]),
    ((0, -1, 0), [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)]),
]

CLAY = (0.34, 0.23, 0.15)
SPEAKER = (0.07, 0.07, 0.08)
MARKER_BLUE = (0.12, 0.45, 1.0)
ALUMINIUM = (0.42, 0.43, 0.45)
_BOX_COLORS = {"speaker": SPEAKER, "grille": (0.13, 0.13, 0.14), "deck": (0.12, 0.10, 0.09), "strap": ALUMINIUM}


def _box(center: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    half = size / 2.0
    pos, nrm = [], []
    for normal, quad in _BOX_FACES:
        corners = [center + np.array(s) * half for s in quad]
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            pos.extend([corners[a], corners[b], corners[c]])
            nrm.extend([normal, normal, normal])
    return np.array(pos, dtype=np.float32), np.array(nrm, dtype=np.float32)


def _uv_sphere(center: np.ndarray, radius: float, rings: int = 5, sectors: int = 8):
    grid = []
    for i in range(rings + 1):
        lat = math.pi * i / rings
        for j in range(sectors + 1):
            lon = 2 * math.pi * j / sectors
            grid.append(
                np.array([math.sin(lat) * math.cos(lon), math.cos(lat), math.sin(lat) * math.sin(lon)])
            )

    def at(i, j):
        return grid[i * (sectors + 1) + j]

    pos, nrm = [], []
    for i in range(rings):
        for j in range(sectors):
            a, b, c, d = at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)
            for tri in ((a, b, c), (a, c, d)):
                for n in tri:
                    nrm.append(n)
                    pos.append(center + n * radius)
    return np.array(pos, dtype=np.float32), np.array(nrm, dtype=np.float32)


def _colored(pos: np.ndarray, nrm: np.ndarray, color) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    col = np.tile(np.array(color, dtype=np.float32), (pos.shape[0], 1))
    return pos, nrm, col


def build_ground(cfg: CubeConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The hill, as a grid of triangles."""
    hill = load_stage(cfg).hill
    a = np.linspace(-hill.extent, hill.extent, int(hill.extent * 4) + 1)
    x, z = np.meshgrid(a, a)
    grid = np.stack([x, hill.height(x, z), z], axis=-1)
    p00, p10, p11, p01 = grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]
    pos = np.stack([p00, p01, p11, p00, p11, p10], axis=2).reshape(-1, 3)
    e = 0.05
    slope = (hill.height(pos[:, 0], pos[:, 2] + e) - hill.height(pos[:, 0], pos[:, 2] - e)) / (2 * e)
    nrm = np.stack([np.zeros_like(slope), np.ones_like(slope), -slope], axis=1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return _colored(pos.astype(np.float32), nrm.astype(np.float32), CLAY)


def build_speakers(cfg: CubeConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rig from ``stage.toml``: deck, speaker arms, hung tops, subs."""
    stage = load_stage(cfg)
    parts = []
    for b in stage.boxes:
        p, n = _box(np.zeros(3), b.size)
        parts.append(_colored((p @ b.rot.T + b.center).astype(np.float32),
                              (n @ b.rot.T).astype(np.float32), _BOX_COLORS[b.kind]))
    for start, length, width in stage.arms:
        parts.append(_colored(*build_arm(start, length, width), ALUMINIUM))
    return tuple(np.concatenate(x, axis=0) for x in zip(*parts))


def build_speaker_markers(cfg: CubeConfig) -> tuple[np.ndarray, np.ndarray]:
    """A little blue LED low on the grille of each speaker."""
    pos = [b.center + b.rot @ np.array([0.0, -b.size[1] / 2 + 0.05, b.size[2] / 2 + 0.03])
           for b in load_stage(cfg).boxes if b.kind == "speaker"]
    return np.array(pos, dtype=np.float32), np.tile(np.float32(MARKER_BLUE), (len(pos), 1))


def build_bushes(cfg: CubeConfig, count: int = 44, seed: int = 7):
    rng = np.random.default_rng(seed)
    hill = load_stage(cfg).hill
    pos_all, nrm_all, col_all = [], [], []
    for _ in range(count):
        ang = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(5.6, 6.7)  # a perimeter ring at the clearing's edge
        if math.sin(ang) > -0.1:
            rad += 9.0  # leave the dancefloor and Stumpy clear, downhill of the rig
        cx, cz = rad * math.cos(ang), rad * math.sin(ang)
        floor = float(hill.height(cx, cz))
        green = np.array([rng.uniform(0.04, 0.10), rng.uniform(0.16, 0.30), rng.uniform(0.05, 0.11)])
        for _ in range(rng.integers(2, 5)):
            r = rng.uniform(0.28, 0.55)
            off = rng.uniform(-0.35, 0.35, size=2)
            center = np.array([cx + off[0], floor + r * 0.7, cz + off[1]])
            p, n = _uv_sphere(center, r)
            pos_all.append(p)
            nrm_all.append(n)
            col_all.append(np.tile(green.astype(np.float32), (p.shape[0], 1)))
    pos = np.concatenate(pos_all, axis=0)
    nrm = np.concatenate(nrm_all, axis=0)
    col = np.concatenate(col_all, axis=0)
    return pos, nrm, col


def build_solids(cfg: CubeConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combined (positions, normals, colors) for the plain-coloured scenery (not the ground)."""
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if cfg.show_speakers:
        parts.append(build_speakers(cfg))
    if cfg.show_bushes:
        parts.append(build_bushes(cfg))
    if not parts:
        empty = np.zeros((0, 3), dtype=np.float32)
        return empty, empty, empty
    pos = np.concatenate([p for p, _, _ in parts], axis=0)
    nrm = np.concatenate([n for _, n, _ in parts], axis=0)
    col = np.concatenate([c for _, _, c in parts], axis=0)
    return pos, nrm, col
