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
    kind: str          # "speaker" | "grille" | "deck" | "strap" | "table"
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
    bank: float = 0.0

    def height(self, x, z) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        mean, swing = sum(self.grade) / 2, (self.grade[1] - self.grade[0]) / 2
        k = 2 * math.pi / self.wavelength
        # The slope is mean + swing * cos(k d) at distance d from the pad, so it stays in range.
        fall = lambda d: mean * d + swing * np.sin(k * d) / k
        x = np.asarray(x, dtype=float)
        uphill = np.maximum(self.level[0] - z, 0)
        # Uneven banks above the stage and at the edges. Keep a clear, level
        # pad under the entire truss and subs, even on the outer corners.
        edge = np.clip((np.abs(x) - 3) / 9 + uphill / 8, 0, 1)
        relief = 0.48 + 0.54 * np.sin(0.41*x + 0.24*z) + 0.24 * np.sin(0.8*z - 0.3*x)
        return (self.base - fall(np.maximum(z - self.level[1], 0)) + fall(uphill)
                + self.bank * edge**2 * (3 - 2*edge) * relief)


@dataclass(frozen=True)
class Tripod:
    base: np.ndarray
    height: float
    radius: float

    def feet(self):
        for angle in (0, 2*math.pi/3, -2*math.pi/3):
            yield self.base + self.radius * np.array([
                np.sign(self.base[0]) * math.cos(angle), 0., math.sin(angle)
            ])


@dataclass(frozen=True)
class Stage:
    ground_y: float
    boxes: tuple[Box, ...]
    arms: tuple[tuple[np.ndarray, float, float, np.ndarray], ...]  # (start, length, width, direction)
    hill: Hill
    stump: dict | None = None
    tripods: tuple[Tripod, ...] = ()
    sky: dict | None = None
    board: dict | None = None  # the Set Times notice
    boards: bool = False  # Luke's extra LED boards, see boards.py

    @property
    def sub_footprints(self):
        """Centres and half-extents of the two ground shadows, in x,z metres."""
        subs = [b for b in self.boxes if b.kind == "speaker" and b.model == "KS118"
                and abs(b.center[1] - b.size[1]/2 - self.ground_y) < .001]
        footprints = [(*b.center[[0,2]], *(b.size[[0,2]]/2)) for b in subs]
        return (footprints + [(0.,0.,0.,0.)]*2)[:2]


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

    def cabinet(name, model, center, size, rot):
        boxes.append(Box(name, "speaker", center, size, rot, model))
        cover = np.array([size[0] * 0.95, size[1] * 0.96, 0.02])
        grille = center + rot[:, 2] * (size[2] / 2 + 0.01)
        boxes.append(Box(name + " cover", "grille", grille, cover, rot, model))

    g = data.get("ground", {})
    hill = Hill(ground, **{k: tuple(v) if isinstance(v, list) else v for k, v in g.items()})
    tripods = []
    booth = data.get("booth")
    if booth and deck:
        floor, z = deck["top"], booth["z"]
        w, h, d = booth["size"]
        top = np.array([0., floor + h - .025, z])
        boxes.append(Box("DJ table", "table", top, np.array([w, .05, d]), np.eye(3)))
        model = booth["foldback"]
        size = np.array(data["models"][model]["size"])
        for side, label in [(-1, "left"), (1, "right")]:
            for end in (-1, 1):
                leg = np.array([side * (w/2 - .075), floor + (h-.05)/2, z + end * (d/2 - .06)])
                boxes.append(Box(f"{label} leg {end}", "table", leg, np.array([.05, h-.05, .05]), np.eye(3)))
            x, mz = side * booth["foldback_x"], booth["foldback_z"]
            mount = booth["mount_height"]
            name = f"{model} foldback {label}"
            base = np.array([x, hill.height(x, mz), mz])
            tripods.append(Tripod(base, mount, booth["tripod_radius"]))
            center = base + [0, mount + size[1]/2, 0]
            rot = np.array([[0, 0, -side], [0, 1, 0], [side, 0, 0]], dtype=float)
            cabinet(name, model, center, size, rot)

    for s in data.get("speaker", []):
        size = np.array(data["models"][s["model"]]["size"], dtype=float)
        a = math.radians(s.get("tilt", 0.0))
        rot = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        face = np.array(s["crowd_face"], dtype=float)
        t = -math.copysign(math.radians(s.get("turn_in", 0.0)), face[0])  # toward the middle of the crowd
        rot = np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]]) @ rot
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
        cabinet(s["name"], s["model"], center, size, rot)

    arms = tuple((np.array(m["from"], dtype=float), float(m["length"]), float(m["width"]), np.array(m["out"], dtype=float))
                 for m in data.get("arm", []))
    return Stage(ground, tuple(boxes), arms, hill, data.get("stump"), tuple(tripods), data.get("sky"), data.get("board"),
                 "boards" in data)
