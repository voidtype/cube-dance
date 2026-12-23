"""Non-LED scenery: the sloping clearing and the rig from ``stage.toml`` (deck,
speaker arms, hung tops, stereo subs and DJ booth). Rough shapes at real sizes.

Solid scenery is returned as combined (positions, normals, colors) arrays so the
whole lot draws in one call. Marker LEDs are returned separately as additive
points.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from .config import CubeConfig
from .stage import load_stage
from .truss import build_arm, cylinder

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
_BOX_COLORS = {
    "table": (0.22, 0.23, 0.25),
    "speaker": SPEAKER,
    "grille": (0.13, 0.13, 0.14),
    "deck": (0.12, 0.10, 0.09),
    "strap": ALUMINIUM,
}


def _box(center: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    half = size / 2.0
    pos, nrm = [], []
    for normal, quad in _BOX_FACES:
        corners = [center + np.array(s) * half for s in quad]
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            pos.extend([corners[a], corners[b], corners[c]])
            nrm.extend([normal, normal, normal])
    return np.array(pos, dtype=np.float32), np.array(nrm, dtype=np.float32)


def _colored(pos: np.ndarray, nrm: np.ndarray, color) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    col = np.tile(np.array(color, dtype=np.float32), (pos.shape[0], 1))
    return pos, nrm, col


def build_ground(cfg: CubeConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The hill, as a grid of triangles."""
    hill = load_stage(cfg).hill
    a = np.unique(np.r_[np.linspace(-hill.extent, hill.extent, int(hill.extent * 4) + 1), hill.level])
    x, z = np.meshgrid(a, a)
    grid = np.stack([x, hill.height(x, z), z], axis=-1)
    p00, p10, p11, p01 = grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]
    pos = np.stack([p00, p01, p11, p00, p11, p10], axis=2).reshape(-1, 3)
    dz, dx = np.gradient(grid[:, :, 1], a, a)
    normals = np.stack([-dx, np.ones_like(dx), -dz], axis=-1)
    nrm = np.stack(
        [
            normals[:-1, :-1],
            normals[1:, :-1],
            normals[1:, 1:],
            normals[:-1, :-1],
            normals[1:, 1:],
            normals[:-1, 1:],
        ],
        axis=2,
    ).reshape(-1, 3)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return _colored(pos.astype(np.float32), nrm.astype(np.float32), CLAY)


def build_dj_gear(stage, *, interactive=False) -> np.ndarray:
    """Table-relative DJ kit, shared by both renderers. The DJ stands on the -z side."""
    table = next((b for b in stage.boxes if b.name == "DJ table"), None)
    if not table:
        return np.empty((0, 9), dtype="f4")
    origin = table.center + [0, table.size[1] / 2, 0]
    parts = []
    case, fascia, trim = (0.085, 0.095, 0.115), (0.19, 0.21, 0.24), (0.56, 0.59, 0.65)
    cyan, amber, mint = (0.05, 0.95, 1.38), (1.4, 0.51, 0.04), (0.13, 1.25, 0.51)

    def box(x, y, z, w, h, d, color, angle=0):
        p, n = _box(np.zeros(3), np.array([w, h, d]))
        if angle:
            c, s = np.cos(angle), np.sin(angle)
            rot = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
            p, n = p @ rot.T, n @ rot.T
        parts.append(_colored(p + [x, y, z], n, color))

    def dial(x, y, z, radius, h, color):
        # Lathed rim and a solid upper face, with crisp normals at the lip.
        sides = 48 if radius > 0.03 else 12
        p, n = cylinder([x, y, z], [x, y + h, z], radius, sides)
        parts.append(_colored(p, n, color))
        cap = p.reshape(-1, 6, 3)[:, [5, 2, 5]].copy()
        cap[:, 0] = (x, y + h, z)
        p = cap.reshape(-1, 3)
        parts.append(_colored(p, np.tile([0, 1, 0], (len(p), 1)), color))

    for x in (-0.374, 0, 0.374):
        box(x, 0.045, 0, 0.346, 0.09, 0.45, case)
        box(x, 0.093, 0, 0.345, 0.006, 0.448, fascia)
        box(x, 0.071, 0.226, 0.32, 0.009, 0.003, (0.036, 0.036, 0.046))
        if x == 0:
            continue
        # Jog wheel, cue and play rings, tempo slider and hot cues.
        for y, r, h, col in [
            (0.096, 0.106, 0.013, trim),
            (0.109, 0.102, 0.009, case),
            (0.118, 0.085, 0.002, fascia),
            (0.12, 0.036, 0.002, cyan),
            (0.122, 0.033, 0.001, case),
        ]:
            dial(x, y, -0.066, r, h, col)
        for z, col in [(-0.178, mint), (-0.125, amber)]:
            dial(x + 0.139, 0.096, z, 0.021, 0.006, col)
            dial(x + 0.139, 0.102, z, 0.017, 0.003, case)
        box(x - 0.14, 0.097, -0.104, 0.006, 0.002, 0.17, case)
        box(x - 0.14, 0.104, -0.094, 0.029, 0.012, 0.013, trim)
        for i in range(8):
            box(x + (i - 3.5) * 0.032, 0.099, 0.071, 0.026, 0.006, 0.012, [amber, cyan, mint, fascia][i % 4])
        # Tilt the displays back towards the performer. Waveform marks are decorative.
        tilt = -0.51
        box(x, 0.14, 0.16, 0.245, 0.022, 0.14, case, tilt)

        def screen(u, v, height, w, d, col, x=x, tilt=tilt):
            box(
                x + u,
                0.14 + height * np.cos(tilt) - v * np.sin(tilt),
                0.16 + height * np.sin(tilt) + v * np.cos(tilt),
                w,
                0.001,
                d,
                col,
                tilt,
            )

        screen(0, 0, 0.012, 0.221, 0.113, (0.04, 0.18, 0.31))
        for j in range(45):
            screen(
                (j - 22) * 0.0046,
                0,
                0.013,
                0.0033,
                0.013 + 0.035 * abs(np.sin(j * 1.7 + x) * np.cos(j * 0.4)),
                amber if j % 13 == 0 else cyan,
            )
        screen(0.04, 0.04, 0.013, 0.12, 0.005, trim)
        screen(0, 0, 0.014, 0.002, 0.088, mint)

    for i in range(4):
        x = (i - 1.5) * 0.058
        box(x, 0.097, -0.112, 0.006, 0.002, 0.1, case)
        box(x, 0.105, -0.103 + 0.024 * np.sin(i * 4), 0.034, 0.016, 0.014, trim)
        for j in range(5):
            dial(x, 0.096, -0.032 + j * 0.05, 0.012, 0.023, case)
            box(x, 0.12, -0.025 + j * 0.05, 0.002, 0.002, 0.008, trim)
        for j in range(10):
            box(x + 0.021, 0.098, -0.043 + j * 0.008, 0.005, 0.003, 0.005, mint if j < 7 else amber)
    box(0, 0.097, -0.195, 0.126, 0.002, 0.005, case)
    if not interactive:  # The web mixer draws a movable handle.
        box(0, 0.106, -0.195, 0.013, 0.018, 0.032, trim)
    data = np.vstack([np.column_stack(part) for part in parts]).astype("f4")
    data[:, :3] += origin
    return data


def build_tripods(stage) -> np.ndarray:
    """Telescoping stands with three braced legs and draped shot bags."""
    if not stage.tripods:
        return np.empty((0, 9), dtype="f4")
    parts = []
    steel, rubber = (0.29, 0.31, 0.34), (0.092, 0.096, 0.105)

    def tube(a, b, radius, color):
        parts.append(_colored(*cylinder(a, b, radius, 10), color))

    def bag(foot, direction):
        # Two filled pockets either side of the leg and a webbing handle.
        side = np.cross(direction, [0, 1, 0])
        centre = foot - 0.052 * direction
        u, v = np.meshgrid(np.linspace(-np.pi / 2, np.pi / 2, 9), np.linspace(0, 2 * np.pi, 17), indexing="ij")
        for sign in (-1, 1):
            x = 0.118 * np.sin(u)
            z = sign * 0.084 + 0.073 * np.cos(u) * np.sin(v)
            y = 0.039 + 0.065 * np.cos(u) * np.cos(v) + 0.008 * np.sin(5 * u) * np.cos(u) ** 2
            grid = centre + x[..., None] * direction + z[..., None] * side + y[..., None] * [0, 1, 0]
            grid[:, :, 1] = np.maximum(grid[:, :, 1], foot[1])
            a, b, c, d = grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]
            p = np.stack([a, b, c, a, c, d], axis=2).reshape(-1, 3, 3)
            n = np.cross(p[:, 2] - p[:, 0], p[:, 1] - p[:, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            parts.append(_colored(p.reshape(-1, 3), np.repeat(n, 3, axis=0), (0.23, 0.20, 0.18)))
        handle = [
            centre + side * t + [0, h, 0]
            for t, h in [(-0.10, 0.08), (-0.04, 0.152), (0.04, 0.152), (0.1, 0.08)]
        ]
        for a, b in pairwise(handle):
            tube(a, b, 0.011, (0.41, 0.37, 0.28))

    for stand in stage.tripods:
        base, h = stand.base, stand.height

        def at(fraction, base=base, h=h):
            return base + [0, h * fraction, 0]

        tube(at(0.15), at(0.70), 0.024, steel)
        tube(at(0.7), at(1), 0.0175, ALUMINIUM)
        for f in (0.17, 0.49, 0.70, 0.98):
            tube(at(f - 0.018), at(f + 0.018), 0.038, rubber)
        tube(at(0.70), at(0.70) + [0.085, 0, 0], 0.009, ALUMINIUM)
        for foot in stand.feet():
            direction = (foot - base) / stand.radius
            tip = foot + [0, 0.023, 0]
            tube(at(0.49), tip, 0.0175, steel)
            tube(at(0.17), 0.56 * tip + 0.44 * at(0.49), 0.009, steel)
            tube(tip - 0.072 * direction + [0, 0.067, 0], tip, 0.023, rubber)
            bag(foot, direction)
    return np.vstack([np.column_stack(part) for part in parts]).astype("f4")


def build_speakers(cfg: CubeConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rig from ``stage.toml``: deck, speaker arms, hung tops, subs."""
    stage = load_stage(cfg)
    parts = []
    for b in stage.boxes:
        p, n = _box(np.zeros(3), b.size)
        parts.append(
            _colored(
                (p @ b.rot.T + b.center).astype(np.float32),
                (n @ b.rot.T).astype(np.float32),
                _BOX_COLORS[b.kind],
            )
        )
    for mesh in (build_dj_gear(stage), build_tripods(stage)):
        parts.append(np.split(mesh, 3, axis=1))
    for start, length, width in stage.arms:
        parts.append(_colored(*build_arm(start, length, width), ALUMINIUM))
    return tuple(np.concatenate(x, axis=0) for x in zip(*parts))


def build_speaker_markers(cfg: CubeConfig) -> tuple[np.ndarray, np.ndarray]:
    """A little blue LED low on the grille of each speaker."""
    pos = [
        b.center + b.rot @ np.array([0.0, -b.size[1] / 2 + 0.05, b.size[2] / 2 + 0.03])
        for b in load_stage(cfg).boxes
        if b.kind == "speaker"
    ]
    return np.array(pos, dtype=np.float32), np.tile(np.float32(MARKER_BLUE), (len(pos), 1))


def build_solids(cfg: CubeConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combined (positions, normals, colors) for the plain-coloured scenery (not the ground)."""
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if cfg.show_speakers:
        parts.append(build_speakers(cfg))
    if not parts:
        empty = np.zeros((0, 3), dtype=np.float32)
        return empty, empty, empty
    pos = np.concatenate([p for p, _, _ in parts], axis=0)
    nrm = np.concatenate([n for _, n, _ in parts], axis=0)
    col = np.concatenate([c for _, _, c in parts], axis=0)
    return pos, nrm, col
