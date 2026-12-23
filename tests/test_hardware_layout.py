"""The physical cube (cladding, strip positions) and the configurable DMX output."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from cube_dance.config import CubeConfig
from cube_dance.hardware.dmx import DmxLayout, DmxSink
from cube_dance.hardware.mapping import DEFAULT_CONFIG, build_mapping, pixel_addresses, validate
from cube_dance.hardware.model import build_hardware_model
from cube_dance.stage import load_stage


def _variant(tmp_path, *edits):
    text = DEFAULT_CONFIG.read_text()
    for old, new in edits:
        assert old in text, old
        text = text.replace(old, new)
    p = tmp_path / "map.toml"
    p.write_text(text)
    return build_mapping(config_path=p)


def _errors(m):
    return [i.message for i in validate(m) if i.severity == "error"]


@pytest.fixture(scope="module")
def model():
    return build_hardware_model()


def test_led_counts_match_the_real_cube(model):
    corner = [p for p in model.panels if p["kind"] == "corner"]
    long = [p for p in model.panels if p["kind"] == "long"]
    assert len(corner) == 18 and len(long) == 40
    for p in corner:
        assert sorted(k for _, k in p["spans"]) == [18, 18, 18, 18, 25, 25]
    for p in long:
        assert [k for _, k in p["spans"]] == [113, 113]
    assert model.n == 18 * 122 + 80 * 113 == 11236


def test_only_rear_top_corners_have_three_faces(model):
    faces = {}
    for p in model.panels:
        if p["kind"] == "corner":
            faces.setdefault(tuple(np.sign(p["center"]).astype(int)), []).append(p["normal"])
    assert len(faces) == 8
    for (x, y, z), normals in faces.items():
        assert len(normals) == (3 if y > 0 and z < 0 else 2)
        assert not any(n[1] < 0 for n in normals)            # nothing faces the ground
        if y > 0 and z > 0:
            assert not any(n[2] > 0 for n in normals)        # speaker arm side is bare
        for n in normals:
            assert np.dot(n, (x, y, z)) > 0                  # all face outward


def test_long_panel_cladding(model):
    count = Counter()
    for p in model.panels:
        if p["kind"] != "long":
            continue
        c, n = p["center"], p["normal"]
        where = "column" if abs(c[1]) < 0.5 else "top" if c[1] > 0 else "bottom"
        count[where] += 1
        if where == "bottom":  # up or outward only
            assert n[1] > 0 or np.dot(n, c * [1, 0, 1]) > 0
    assert count == {"column": 16, "top": 16, "bottom": 8}


def test_strips_do_not_overlap_and_sit_on_their_panel(model):
    assert len(np.unique(np.round(model.positions, 3), axis=0)) >= model.n - 18  # the X may share its centre
    for p in model.panels:
        for s, k in p["spans"]:
            d = model.positions[s:s + k] - p["center"]
            assert np.allclose(d @ p["normal"], 0, atol=1e-5)
            assert np.all(np.abs(d @ p["u"]) <= p["u"] @ p["u"] + 1e-6)
            assert np.all(np.abs(d @ p["v"]) <= p["v"] @ p["v"] + 1e-6)


def test_corner_diagonals_are_the_25s(model):
    for name, (s, k) in model.fixture_slices.items():
        if k in (18, 25):
            length = np.linalg.norm(model.positions[s + k - 1] - model.positions[s])
            assert length == pytest.approx((k - 1) / 60, abs=1e-3), name


# --- output -------------------------------------------------------------------
def test_chain_addressing_reproduces_the_mad(tmp_path):
    """With every fixture present at 119, one packed chain IS Luke's addressing."""
    full = [("led_count = 113", "led_count = 119"),
            ('clad = ["left", "top"]', 'clad = ["left", "right", "top"]'),
            ('clad = ["right", "top"]', 'clad = ["left", "right", "top"]')]
    file = _variant(tmp_path, *full)
    chain = _variant(tmp_path, *full, ('addressing = "file"', 'addressing = "chain"'))
    assert _errors(file) == _errors(chain) == []
    a = {f.raw.name: pixel_addresses(f, False) for f in file.addressable}
    b = {f.raw.name: pixel_addresses(f, False) for f in chain.addressable}
    assert len(a) == 200 and a == b


def test_rgbw_grb_and_multiple_outputs(tmp_path):
    m = _variant(
        tmp_path, ('addressing = "file"', 'addressing = "chain"'),
        ('color_order = "RGB"\n', 'color_order = "GRBW"\n'), ('white = "off"', 'white = "min"'),
        ('universe = 0\nchannel = 1\nfixtures = ["*"]',
         'universe = 5\nchannel = 1\nfixtures = ["*-1"]\n[[output.chain]]\nuniverse = 100\nfixtures = ["*"]'))
    assert _errors(m) == []
    sink = DmxSink(m, "127.0.0.1")
    colors = np.tile(np.float32([1.0, 0.0, 0.0]), (sink.n_leds, 1))
    first = m.output_order()[0]
    assert first.raw.name == "Left-1" and first.raw.artnet.universe == 5
    colors[0] = [1.0, 0.6, 0.2]
    g = lambda v: int(v ** 2.2 * 255 + 0.5)
    assert list(sink._payloads(colors)[5][:8]) == [g(0.6), 255, g(0.2), g(0.2), 0, 255, 0, 0]
    assert 100 in sink.layout.universes and not sink.layout.straddling


def test_rgbw_at_file_addresses_is_reported(tmp_path):
    m = _variant(tmp_path, ('color_order = "RGB"\n', 'color_order = "RGBW"\n'))
    assert any("overlaps" in e for e in _errors(m))


def test_fixture_missing_from_every_chain_is_reported(tmp_path):
    m = _variant(tmp_path, ('addressing = "file"', 'addressing = "chain"'), ('fixtures = ["*"]', 'fixtures = ["*-1"]'))
    assert any("no [[output.chain]]" in e for e in _errors(m))


def test_fixture_overrides(tmp_path):
    m = _variant(tmp_path, ("[[fixture]]\nname = \"HTop-Top-inside-8\"",
        '[[fixture]]\nname = "Column-1"\nuniverse = 200\nstart_channel = 7\nled_count = 50\ncolor_order = "BGR"\n\n'
        '[[fixture]]\nname = "HTop-Top-inside-8"'))
    f = next(f for f in m.addressable if f.raw.name == "Column-1")
    assert (f.raw.artnet.universe, f.raw.artnet.start_channel, f.raw.led_count, f.color_order) == (200, 7, 50, "BGR")
    assert _errors(m) == [] and 200 in DmxLayout(m).universes


def test_bad_color_order_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="color_order"):
        _variant(tmp_path, ('color_order = "RGB"\n', 'color_order = "RGX"\n'))


# --- stage ----------------------------------------------------------------------
def test_stage_layout():
    cfg = CubeConfig()
    st = load_stage(cfg)
    speakers = [b for b in st.boxes if b.kind == "speaker"]
    tops = [b for b in speakers if b.model == "KW153"]
    subs = [b for b in speakers if b.model == "KS118"]
    assert len(tops) == 2 and len(subs) == 4 and len(st.arms) == 2
    crowd = lambda b: b.center[2] + abs(b.rot[2, 2]) * b.size[2] / 2
    assert np.ptp([crowd(b) for b in speakers]) < 1e-6           # all in one plane
    assert all(b.rot[1, 2] < 0 < b.rot[2, 2] for b in tops)      # tilted down at the crowd
    assert sorted(np.sign(b.rot[2, 2]) for b in subs) == [-1, -1, 1, 1]  # cardioid pairs
    assert min(b.center[1] - b.size[1] / 2 for b in subs) == pytest.approx(st.ground_y)
