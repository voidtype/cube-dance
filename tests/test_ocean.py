"""Exercise the ocean example with known inputs and the actual LED map."""
from pathlib import Path

import numpy as np

from cube_dance.program import Cube
from web.bridge import Bridge


def test_swells_track_the_posts_and_the_audio():
    bridge = Bridge()
    source = (Path(__file__).resolve().parents[1] / "examples/ocean.py").read_text(encoding="utf-8")
    assert bridge.load_code(source)["ok"]
    cube = Cube(bridge.model)
    y = cube.xyz01[:, 1]

    def sample(t, bass=0, treble=0):
        bridge.feat[1:4] = [bass, 0, treble]
        bridge.step(t)
        assert np.all(np.isfinite(bridge.out))
        return bridge.out.copy()

    def crests(rgb):
        levels = []
        for corner in (0, 1, 4, 5):
            post, _ = cube.route(corner, corner | 2)
            peak = post[rgb[post, 0].argmax()]
            assert rgb[peak, 0] > .25
            levels.append(y[peak])
        return np.array(levels)

    still = sample(0)
    assert not still[y > .93].any()
    assert still[y < .07, 2].mean() > .1
    assert np.ptp(crests(still)) > .15
    for frame in range(1, 61):
        moving = sample(frame / 60)
    assert np.max(np.abs(crests(still) - crests(moving))) > .1
    foam = sample(1, treble=1)
    assert (foam[:, 0] > .2).sum() > (moving[:, 0] > .2).sum()
    for frame in range(1, 9):
        lifted = sample(1 + frame/60, bass=1)
    assert crests(lifted).mean() > crests(moving).mean() + .05
