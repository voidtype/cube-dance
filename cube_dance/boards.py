"""Luke's extra LED boards: 15 strips of 60 WS2812Bs each, for a slow wash and strobes only.

They'll hang off WiFi, so the light is made for a slow link: a new picture 20 times a second,
nothing that needs exact timing, and never more than four flashes a second. They follow whatever
the cube shows, so every program works with them. The cube's own LEDs don't know they exist.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass

import numpy as np

from .stage import DEFAULT_STAGE, Stage

ROWS, COLS = 15, 60  # strips, LEDs on each
RATE = 20.0  # pictures a second
GAP = 0.25  # seconds between flashes, at least
JUMP = 0.35  # how much brighter the whole cube must get at once to count as a flash


@dataclass(frozen=True)
class Board:
    center: np.ndarray
    rot: np.ndarray  # columns: along the strips, across them, out of the lit face


def load_boards(stage: Stage, path=None) -> tuple[np.ndarray, dict[str, tuple[Board, ...]]]:
    """``(width and height, {spot: boards})`` from ``stage.toml``."""
    with open(path or DEFAULT_STAGE, "rb") as fh:
        data = tomllib.load(fh).get("boards")
    if not data:
        return np.zeros(2), {}
    size, spots = np.array(data["size"], dtype=float), {}
    for name, spot in data["spot"].items():
        a, away = math.radians(spot.get("tilt", 0.0)), spot.get("facing", "crowd") == "trees"
        reach = size[0] if spot.get("upright") else size[1]
        boards = []
        for side in (-1, 1):
            t = side * math.radians(spot.get("turn_out", 0.0))
            way = np.array([math.sin(t), 0.0, math.cos(t) * (-1 if away else 1)])  # where it looks, seen from above
            out = math.cos(a) * way + [0.0, math.sin(a), 0.0]  # tilt looks up
            up = np.array([0.0, math.cos(a), 0.0]) - math.sin(a) * way
            right = np.cross(up, out)
            along, across = (up, -right) if spot.get("upright") else (right, up)
            x, z = spot.get("left" if side < 0 else "right") or (side * spot["x"], spot["z"])
            y = spot.get("y")
            if y is None:  # stands on the ground
                step = np.array([-0.5, 0, 0.5])  # the ground slopes both ways
                wide = size[1] if spot.get("upright") else size[0]
                y = float(stage.hill.height(x + step[:, None] * wide, z + step * reach).max()) + reach / 2 * up[1] + 0.03
            boards.append(Board(np.array([x, y, z]), np.stack([along, across, out], axis=1)))
        spots[name] = tuple(boards)
    return size, spots


def board_mesh(size, boards) -> np.ndarray:
    """Triangles, one row per corner: x y z, u v (strips run along u), normal, lit side (0/1), board."""
    w, h, d = size[0] / 2, size[1] / 2, 0.02
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]], dtype=float)
    rows = []
    for i, b in enumerate(boards):
        for axis in range(3):
            for sign in (-1, 1):
                p = np.zeros((6, 3))
                p[:, axis] = sign
                p[:, [(axis + 1) % 3, (axis + 2) % 3]] = square
                lit = axis == 2 and sign == 1
                normal = np.tile(b.rot[:, axis] * sign, (6, 1))
                rows.append(np.column_stack([(p * [w, h, d]) @ b.rot.T + b.center, (p[:, :2] + 1) / 2,
                                             normal, np.full(6, lit), np.full(6, i)]))
    return np.concatenate(rows).astype("f4")


class BoardLook:
    """The boards' picture, made from the cube's. ``colors`` is (2 boards x 15 strips, 60 LEDs, 3)."""

    def __init__(self, positions: np.ndarray) -> None:
        x, y = positions[:, 0], positions[:, 1]
        # Each board takes the colours of its own side: one end from low on the cube, one from high.
        self._parts = [np.flatnonzero(((x < 0) == left) & ((y < 0) == low))
                       for left in (True, False) for low in (True, False)]
        self.colors = np.zeros((2 * ROWS, COLS, 3), np.float32)
        self.mean = np.zeros(3, np.float32)
        self.flashes = 0
        self._hue = np.zeros((4, 3), np.float32)
        self._hit = np.ones(3, np.float32)
        self._floor = 0.0  # how bright the cube was a moment ago
        self._since = 9.0
        self._due = self._clock = self._waited = 0.0

    def update(self, rgb: np.ndarray, dt: float, *, dark: bool = False) -> bool:
        """Look at the cube's frame. True when there's a new picture."""
        dt = min(max(dt, 0.0), 0.1)
        self._clock += dt
        self._since += dt
        self._due -= dt
        bright = float(rgb.max(axis=1).mean()) if len(rgb) else 0.0
        if bright > self._floor + JUMP and self._since >= GAP and not dark:
            mean = rgb.mean(axis=0)
            self._hit = mean / max(float(mean.max()), 1e-6)
            self._since = 0.0
            self._due = 0.0  # don't wait for the next picture
            self.flashes += 1
        self._floor = min(bright, self._floor + dt * 2.0)  # climbs slowly, so only a jump counts
        self._waited += dt
        if dark:
            self._due = 0.0
        if self._due > 0:  # the colours only matter when there's a picture to make
            return False
        blend = 1 - math.exp(-self._waited / 0.4)
        for i, part in enumerate(self._parts):
            c = rgb[part]
            power = c.max(axis=1) ** 3 * (0.15 + np.ptp(c, axis=1))  # the lit, colourful LEDs decide
            total = float(power.sum())
            hue = power @ c / total if total > 1e-9 else np.zeros(3, np.float32)
            top = float(hue.max())
            if top > 1e-6:  # blue and yellow average to grey, so bring the colour back
                hue = np.clip(hue - 0.75 * hue.min(), 0, None)
                hue *= min(1.0, 0.45 + 2.0 * bright) * min(1.0, 2 * top) / max(float(hue.max()), 1e-6)
            self._hue[i] += (hue - self._hue[i]) * blend
        self._waited = 0.0
        if dark:
            self._hue[:] = 0
            self._since = 9.0
        self._due = max(self._due + 1 / RATE, 0.5 / RATE)
        u = np.linspace(0, 1, COLS, dtype=np.float32)
        v = np.linspace(0, 1, ROWS, dtype=np.float32)[:, None]
        flash = 0.0 if self._since > 0.4 else min(1.0, math.exp(-(self._since - 0.07) / 0.06))
        for i in range(2):
            low, high = self._hue[2 * i], self._hue[2 * i + 1]
            drift = 0.5 + 0.5 * np.sin(2.4 * u + 1.1 * v + 0.45 * self._clock + 2 * i)
            wash = (low + (high - low) * drift[..., None]) * (0.42 + 0.2 * drift[..., None])
            self.colors[i * ROWS:(i + 1) * ROWS] = np.maximum(wash, self._hit * flash)
        np.clip(self.colors, 0, 1, out=self.colors)
        self.mean[:] = self.colors.mean(axis=(0, 1))
        return True
