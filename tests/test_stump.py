"""Stumpy and the hill it stands on."""

import numpy as np
import pytest

from cube_dance.config import CubeConfig
from cube_dance.stage import load_stage
from cube_dance.stump import load_stump, read_glb


def _merged(batches):
    return np.concatenate([b.positions for b in batches])


def test_model_is_the_measured_size():
    batches = read_glb()
    trunk = next(b for b in batches if "trunk" in b.names and b.image is not None)
    feet = trunk.positions[trunk.positions[:, 1] < 0.12]
    wide, _, deep = np.ptp(feet, axis=0)
    assert wide == pytest.approx(1.9, abs=0.05)      # Evan: about 1.9 m across...
    assert deep == pytest.approx(1.9, abs=0.1)       # ...and as deep as it is wide
    names = [n for b in batches for n in b.names]
    assert len({n for n in names if n.startswith("eye_")}) == 10
    assert len({n for n in names if n.startswith("float_") and "cord" not in n}) == 11
    assert len({n for n in names if n.startswith("pennant_")}) == 8


def test_soil_faces_up():
    soil = next(b for b in load_stump(CubeConfig()) if b.names == ("ground_patch",))
    assert (soil.normals[:, 1] > 0).all()


def test_hill_falls_4_to_7_percent_away_from_the_speakers():
    stage = load_stage(CubeConfig())
    z = np.linspace(2.3, 15, 400)
    slope = -np.gradient(stage.hill.height(0, z), z)
    assert slope.min() > 0.039 and slope.max() < 0.071
    assert slope.mean() == pytest.approx(0.055, abs=0.004)
    assert stage.hill.height(0, 0) == pytest.approx(stage.ground_y)


def test_stump_stands_on_the_hill_stage_left():
    stage = load_stage(CubeConfig())
    pos = _merged(load_stump(CubeConfig()))
    trunk = pos[np.hypot(pos[:, 0] - 10.0, pos[:, 2] - 7.25) < 0.6]
    assert len(trunk)                                 # +x is stage left, 5 m past the speakers
    ground = stage.hill.height(pos[:, 0], pos[:, 2])
    near = np.hypot(pos[:, 0] - 10.0, pos[:, 2] - 7.25) < 1.0
    assert abs((pos[near, 1] - ground[near]).min()) < 0.1
