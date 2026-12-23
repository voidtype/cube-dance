"""The panel shader's strip table must put every LED dot where the model has the LED."""

import numpy as np

from cube_dance.hardware.model import build_hardware_model
from cube_dance.panel_mesh import PanelMesh


def test_dots_land_on_the_leds():
    m = build_hardware_model()
    mesh = PanelMesh(m)
    seen = np.zeros(m.n, int)
    for p, table in zip(m.panels, mesh.strips):
        eu, ev = p["u"] / np.linalg.norm(p["u"]), p["v"] / np.linalg.norm(p["v"])
        for ends, (first, count, _, _) in zip(table[::2], table[1::2]):
            first, count = int(first), int(count)
            if not count:
                continue
            t = np.linspace(0, 1, count)[:, None]
            local = ends[:2] * (1 - t) + ends[2:] * t
            at = p["center"] + local[:, :1] * eu + local[:, 1:] * ev
            assert np.abs(at - m.positions[first:first + count]).max() < 0.002
            seen[first:first + count] += 1
    assert (seen == 1).all()


def test_each_corner_face_has_one_soft_diagonal():
    m = build_hardware_model()
    blur = PanelMesh(m).strips[:, 1::2, 2].sum(axis=1)
    assert [b for b, p in zip(blur, m.panels) if p["kind"] == "corner"] == [1.0] * 18
    assert not any(b for b, p in zip(blur, m.panels) if p["kind"] == "long")


def test_average_is_per_panel():
    m = build_hardware_model()
    mesh = PanelMesh(m)
    led = np.zeros((m.n, 3), np.float32)
    s, k = m.panels[3]["spans"][0]
    led[s:s + k] = 1.0
    mean = mesh.average(led)
    assert mean[3, 0] == k / sum(c for _, c in m.panels[3]["spans"])
    assert not np.delete(mean, 3, axis=0).any()
