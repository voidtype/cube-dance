"""The rig around the cube (deck, speaker arms, speakers), from ``stage.toml``.

Resolves the config into plain oriented boxes + truss runs, so the desktop
renderer and the web preview draw the same thing.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import CubeConfig

STUMP_MODEL = Path(__file__).resolve().parent / "assets" / "stumpy.glb"
GROUND_IMAGE = Path(__file__).resolve().parent / "assets" / "ground.jpg"  # 2 m tile
DEFAULT_STAGE = Path(__file__).resolve().parent / "stage.toml"


@dataclass(frozen=True)
class Box:
    """A box: ``size`` along its own axes, ``rot`` columns are those axes in the world."""

    name: str
    kind: str          # "speaker" | "grille" | "deck" | "strap"
    center: np.ndarray
    size: np.ndarray
    rot: np.ndarray    # (3, 3); a speaker's grille is on its local +z side
    model: str = ""


@dataclass(frozen=True)
class Hill:
    """Ground height: level under the rig, falling toward the crowd, rising behind."""

    base: float
    grade: tuple[float, float] = (0.0, 0.0)
    wavelength: float = 9.0
    level: tuple[float, float] = (0.0, 0.0)
    extent: float = 8.0

    def height(self, x, z) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        mean, swing = sum(self.grade) / 2, (self.grade[1] - self.grade[0]) / 2
        k = 2 * math.pi / self.wavelength
        # The slope is mean + swing * cos(k d) at distance d from the pad, so it stays in range.
        fall = lambda d: mean * d + swing * np.sin(k * d) / k
        return (self.base - fall(np.maximum(z - self.level[1], 0)) + fall(np.maximum(self.level[0] - z, 0))
                + 0.0 * np.asarray(x, dtype=float))


@dataclass(frozen=True)
class Stage:
    ground_y: float
    boxes: tuple[Box, ...]
    arms: tuple[tuple[np.ndarray, float, float], ...]  # (start, length, width), along +z
    hill: Hill
    stump: dict | None = None


def load_stage(cfg: CubeConfig | None = None, path: str | Path | None = None) -> Stage:
    cfg = cfg or CubeConfig()
    with open(path or DEFAULT_STAGE, "rb") as fh:
        data = tomllib.load(fh)
    ground = -cfg.half - float(data.get("ground_drop", 0.0))
    boxes: list[Box] = []

    deck = data.get("deck")
    if deck:
        w, d = deck["size"]
        t = deck["thickness"]
        boxes.append(Box("stage", "deck", np.array([0.0, deck["top"] - t / 2, 0.0]),
                         np.array([w, t, d]), np.eye(3)))

    for s in data.get("speaker", []):
        size = np.array(data["models"][s["model"]]["size"], dtype=float)
        a = math.radians(s.get("tilt", 0.0))
        rot = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        face = np.array(s["crowd_face"], dtype=float)
        if s.get("ground"):
            face[1] += ground
        center = face - rot[:, 2] * size[2] / 2
        if "hang_from" in s:
            top = center + rot[:, 1] * size[1] / 2
            drop = s["hang_from"] - top[1]
            boxes.append(Box(s["name"] + " strap", "strap", top + [0, drop / 2, 0],
                             np.array([0.06, drop, 0.06]), np.eye(3)))
        if s.get("facing", "crowd") == "stage":
            rot = rot @ np.diag([-1.0, 1.0, -1.0])  # half a turn about its vertical
        boxes.append(Box(s["name"], "speaker", center, size, rot, s["model"]))
        # The cover: a full steel grille, so no drivers are visible.
        cover = np.array([size[0] * 0.95, size[1] * 0.96, 0.02])
        boxes.append(Box(s["name"] + " cover", "grille", center + rot[:, 2] * (size[2] / 2 + 0.01),
                         cover, rot, s["model"]))

    arms = tuple((np.array(m["from"], dtype=float), float(m["length"]), float(m["width"]))
                 for m in data.get("arm", []))
    g = data.get("ground", {})
    hill = Hill(ground, **{k: tuple(v) if isinstance(v, list) else v for k, v in g.items()})
    return Stage(ground, tuple(boxes), arms, hill, data.get("stump"))
