import numpy as np
import pytest

from cube_dance import songkit as kit
from cube_dance.hardware.model import build_hardware_model
from cube_dance.program import Cube
from cube_dance.songcheck import check

CUBE = Cube(build_hardware_model())


def test_solids_are_negative_inside_and_measure_metres():
    p = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [2, 0, 0]], np.float32)
    assert np.allclose(kit.ball(p, 0.5), [-0.5, 0.5, 0.5, 1.5])
    assert np.allclose(kit.slab(p, 0.1), [-0.1, 0.9, -0.1, -0.1])
    assert np.allclose(kit.box(p, 0.5, 0.5, 0.5), [-0.5, 0.5, 0.5, 1.5])
    assert np.allclose(kit.tube(p, 0.5), [-0.5, -0.5, 0.5, 1.5])
    assert np.allclose(kit.donut(p, 1.0, 0.2)[2:], [-0.2, 0.8])
    assert kit.cone(p)[1] < 0 < kit.cone(p)[2]
    assert np.allclose(kit.inside(np.array([-1, 0, 1])), [1, 0.5, 0])
    assert np.allclose(kit.skin(np.array([-1, 0, 1])), [0, 1, 0])


def test_turning_a_solid_keeps_distances():
    p = kit.turned(CUBE.xyz, 0.4, 1.1, -0.7, at=(0.2, -0.3, 0.5))
    assert np.allclose(np.linalg.norm(p, axis=1), np.linalg.norm(CUBE.xyz - [0.2, -0.3, 0.5], axis=1), atol=1e-4)
    # A quarter turn forwards stands the sheet on its side.
    side = kit.turned(np.array([[0, 0, 1.0]]), pitch=np.pi / 2)
    assert abs(side[0, 1]) == pytest.approx(1.0, abs=1e-6)


def test_walkers_stay_on_the_frame_and_light_only_their_spot():
    dots = kit.Walkers(CUBE, 5)
    for _ in range(300):
        before = dots.at
        dots.move(0.03)
        assert (np.linalg.norm(dots.at - before, axis=1) < 0.2).all()
        # On an edge, at least two of the three coordinates are those of a corner.
        assert (np.isclose(abs(dots.at), abs(dots.corner[0]), atol=1e-6).sum(axis=1) >= 2).all()
    light = dots.light(0.2)
    far = np.linalg.norm(CUBE.xyz[:, None] - dots.at[None], axis=2) > 0.2
    assert light.shape == (CUBE.n, 5) and light.max() > 0.9
    assert (light[far] == 0).all()
    assert dots.light(np.linspace(0.05, 0.4, 5)).shape == light.shape


PROGRAM = '''API = 1
SONG = {"title": "Test", "bpm": 128}
def render(f, rgb): rgb += %s
'''


@pytest.mark.parametrize("code, error", [
    ("f.audio.bass", ""), ("0", "never lights up"), ("nothing", "nothing"),
])
def test_songcheck_finds_programs_that_fail(tmp_path, code, error):
    file = tmp_path / "test.py"
    file.write_text(PROGRAM % code, encoding="utf-8")
    found = check(file, seconds=2.0)["error"]
    assert (error in found) if error else found == ""
