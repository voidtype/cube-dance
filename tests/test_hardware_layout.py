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
    text = DEFAULT_CONFIG.read_text(encoding="utf-8")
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
            assert not any(n[0] * x > 0 for n in normals)    # speaker arm side is bare
            assert any(n[2] > 0 for n in normals)            # and the crowd sees a panel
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
    tops = [b for b in speakers if b.model == "KW153" and b.rot[2, 2] > 0]
    subs = [b for b in speakers if b.model == "KS118"]
    assert len(tops) == 2 and len(subs) == 2 and len(st.arms) == 2
    crowd = lambda b: b.center[2] + abs(b.rot[2, 2]) * b.size[2] / 2
    assert np.ptp([crowd(b) for b in subs]) < 1e-6
    assert all(b.rot[1, 2] < 0 < b.rot[2, 2] for b in tops)      # tilted down at the crowd
    for top, (start, length, width, out) in zip(tops, st.arms):
        reach = np.abs(top.rot) @ top.size / 2
        side = np.sign(top.center[0])
        assert side * out[0] == 1 and top.rot[0, 2] * side < 0    # beside the cube, turned in
        assert side * top.center[0] - reach[0] > cfg.half + 0.3   # clear of it
        assert side * top.center[0] < side * start[0] + length    # and still under the arm
        assert top.center[1] + reach[1] < start[1] - width / 2 + 1e-6
        assert abs(top.center[2] - start[2]) < width / 2
    assert 0 < np.ptp([b.center[0] for b in subs]) - subs[0].size[0] < 0.1  # nearly touching
    assert subs[0].center[0] < 0 < subs[1].center[0]
    deck, table = (next(b for b in st.boxes if b.name == n) for n in ("stage", "DJ table"))
    legs = [b for b in st.boxes if " leg " in b.name]
    for sub in subs:
        np.testing.assert_allclose(sub.rot[:, 2], [0, 0, 1])
        low, high = sub.center - sub.size / 2, sub.center + sub.size / 2
        assert low[1] == pytest.approx(deck.center[1] + deck.size[1] / 2)  # standing on the deck
        assert high[1] < table.center[1] - table.size[1] / 2 - 0.1         # under the table
        assert low[2] > table.center[2] - table.size[2] / 2                # clear of the DJ's feet
        assert high[2] < deck.center[2] + deck.size[2] / 2                 # and not over the edge
        for leg in legs:
            assert ((leg.center + leg.size / 2 < low) | (leg.center - leg.size / 2 > high)).any()
    assert not np.any(st.sub_footprints)  # none on the ground


def test_decks_sit_on_level_table_inside_cube():
    from cube_dance.scenery import build_dj_gear

    stage = load_stage()
    boxes = {b.name: b for b in stage.boxes}
    deck, table = boxes["stage"], boxes["DJ table"]
    floor = deck.center[1] + deck.size[1] / 2
    top = table.center[1] + table.size[1] / 2
    legs = [b for b in stage.boxes if " leg " in b.name]
    assert len(legs) == 4
    for leg in legs:
        assert leg.center[1] - leg.size[1]/2 == pytest.approx(floor)
        assert leg.center[1] + leg.size[1]/2 == pytest.approx(top - table.size[1])
    gear = build_dj_gear(stage)
    assert np.isfinite(gear).all()
    assert gear[:, 1].min() == pytest.approx(top)
    assert np.all(np.abs(gear[:, [0, 2]] - table.center[[0, 2]]) < table.size[[0, 2]]/2)


def test_weighted_tripods_stand_on_ground_clear_of_cube():
    from cube_dance.scenery import build_tripods

    stage = load_stage()
    monitors = [b for b in stage.boxes if b.kind == "speaker" and "foldback" in b.name]
    assert len(monitors) == len(stage.tripods) == 2
    for speaker, stand in zip(monitors, stage.tripods):
        assert speaker.model == "KW153"
        assert speaker.rot[0, 2] * speaker.center[0] < 0
        np.testing.assert_allclose(stand.base[[0, 2]], speaker.center[[0, 2]])
        assert stand.base[1] == pytest.approx(stage.ground_y)
        assert stand.base[1] + stand.height == pytest.approx(speaker.center[1] - speaker.size[1]/2)
        feet = np.array(list(stand.feet()))
        assert len(feet) == 3
        np.testing.assert_allclose(feet[:, 1], stage.hill.height(feet[:, 0], feet[:, 2]))
    mesh = build_tripods(stage)
    assert np.isfinite(mesh).all()
    assert np.min(np.abs(mesh[:, 0])) > 1.35  # includes bags, feet, braces and uprights
    assert mesh[:, 1].min() == pytest.approx(stage.ground_y)


@pytest.mark.parametrize("interactive", [False, True])
def test_player_and_mixer_envelopes(interactive):
    from cube_dance.booth import LAYOUT
    from cube_dance.scenery import build_dj_gear
    from cube_dance.stage import load_stage

    stage = load_stage()
    table = next(b for b in stage.boxes if b.name == "DJ table")
    origin = table.center + [0, table.size[1] / 2, 0]
    xyz = (build_dj_gear(stage, interactive=interactive)[:, :3] - origin) * 1000
    for centre in LAYOUT["centres"]:
        player = xyz[abs(-xyz[:, 0] - centre) < 165]
        np.testing.assert_allclose(np.ptp(player, axis=0), [329, 118, 453], atol=.001)
        # Raised glass must clear the metal housing along the full display.
        face = player[abs(player[:, 0] + centre) < 101]
        band = face[abs(face[:, 2] - LAYOUT["screenZ"]) < 55]
        height = LAYOUT["screenH"] + (band[:, 2] - LAYOUT["screenZ"]) * np.tan(LAYOUT["tilt"])
        if interactive:
            assert np.all(band[:, 1] < height + 1.)
    mixer = xyz[abs(xyz[:, 0]) < 204]
    np.testing.assert_allclose(np.ptp(mixer, axis=0), [407.4, 107.9, 458.3], atol=.001)
