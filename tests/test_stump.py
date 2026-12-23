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


def test_hill_falls_8_to_13_percent_away_from_the_speakers():
    stage = load_stage(CubeConfig())
    z = np.linspace(2.3, 15, 400)
    slope = -np.gradient(stage.hill.height(0, z), z)
    assert slope.min() > 0.079 and slope.max() < 0.131
    assert slope.mean() == pytest.approx(0.105, abs=0.004)
    assert stage.hill.height(0, 0) == pytest.approx(stage.ground_y)


def test_stump_stands_on_the_hill_stage_left():
    stage = load_stage(CubeConfig())
    pos = _merged(load_stump(CubeConfig()))
    trunk = pos[np.hypot(pos[:, 0] - 10.0, pos[:, 2] - 7.25) < 0.6]
    assert len(trunk)                                 # +x is stage left, 5 m past the speakers
    ground = stage.hill.height(pos[:, 0], pos[:, 2])
    near = np.hypot(pos[:, 0] - 10.0, pos[:, 2] - 7.25) < 1.0
    assert abs((pos[near, 1] - ground[near]).min()) < 0.1


def test_stage_pad_is_flat_and_woodland_banks_have_relief():
    from cube_dance.scenery import build_ground

    stage = load_stage()
    x, z = np.meshgrid(np.linspace(-1.4, 1.4, 11), np.linspace(-2, 2.25, 11))
    np.testing.assert_allclose(stage.hill.height(x, z), stage.ground_y)
    assert np.ptp(stage.hill.height(np.linspace(-12, 12, 100), -9)) > 0.5
    pos, normals, _ = build_ground(CubeConfig())
    assert np.isfinite(pos).all()
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
    assert np.max(np.abs(normals[:, 0])) > 0.1


def test_deadwood_is_grounded_and_separate_from_the_rig():
    from cube_dance.deadwood import deadwood
    stage = load_stage()
    mesh = deadwood(stage.hill)
    assert mesh.shape[1] == 10 and len(mesh) % 3 == 0
    assert np.isfinite(mesh).all()
    assert np.max(mesh[:, 2]) < -2
    timber = mesh[(mesh[:, 9] == 1) & (mesh[:, 0] > 0)]
    above = timber[:, 1] - stage.hill.height(timber[:, 0], timber[:, 2])
    assert above.min() < 0 and above.max() > 0.6
    assert timber[above > 0.7, 4].mean() > 0


def test_watagans_midnight_sky_is_fixed_to_the_compass():
    from cube_dance.sky import star_field

    sky = load_stage().sky
    stars = star_field(sky)
    assert len(stars) > 4000 and (stars[:, 1] > 0).all()
    np.testing.assert_allclose(np.linalg.norm(stars[:, :3], axis=1), 1., atol=1e-6)
    # Sirius and Canopus are high on opposite sides of the zenith.
    assert stars[0, 3] == pytest.approx(-1.46)
    assert 68 < np.degrees(np.arcsin(stars[0, 1])) < 70
    assert stars[0, 2] < 0 < stars[1, 2]
    reversed_view = star_field({**sky, "crowd_bearing": sky["crowd_bearing"] + 180})
    np.testing.assert_allclose(reversed_view[:, :3], stars[:, :3]*[-1, 1, -1], atol=1e-6)


def test_stump_lamps_move_with_model_and_beams_clear_the_crowd():
    from dataclasses import replace
    from cube_dance.stump_lights import lights

    stage = load_stage()
    solid, beams = lights(stage)
    for mesh in (solid, beams):
        assert np.isfinite(mesh).all() and len(mesh) % 3 == 0
    assert (solid[:, 6:] > 1).any()
    distant = beams[beams[:, 6] > .99, :3]
    assert distant[:, 0].max() > stage.stump["position"][0] + 10
    assert distant[:, 1].max() > 5
    moved = replace(stage, stump={**stage.stump, "position": [11., 7.25], "faces": [1., 6.]})
    # Cable paths follow the local terrain. Only the fixtures translate rigidly.
    lit = (solid[:, 6:] > 1).any(axis=1)
    np.testing.assert_allclose(lights(moved)[0][lit, 0], solid[lit, 0]+1, atol=1e-5)
    assert all(len(m)==0 for m in lights(replace(stage, stump=None)))
