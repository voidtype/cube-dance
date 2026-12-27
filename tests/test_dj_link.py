"""Operator display tests using Beat Link Trigger's params.json format."""

import io
import json
import threading
import time

import pytest
from PIL import Image

from cube_dance import dj_link
from cube_dance.cli import build_parser
from cube_dance.render.now_playing import draw_panel


def player(**changes):
    return {
        "is-playing": True, "is-on-air": True, "is-track-loaded": True,
        "tempo": 126.75, "track-bpm": 125, "time-played": {"raw-milliseconds": 1500},
        "track": {"title": "Night Swim", "artist": "Glass Avenue", "duration": 240},
        **changes,
    }


def test_crossfade_and_unload():
    data = {"mixers": {"33": {"name": "DJM"}}, "players": {
        "2": player(**{"time-remaining": {"raw-milliseconds": 4000}}),
        "1": player(), "3": player(**{"is-track-loaded": False}),
    }}
    first, second = dj_link.parse_params(data).decks
    assert [first.number, second.number] == [1, 2]
    assert first.on_air and second.on_air
    assert first.title == "Night Swim" and first.artist == "Glass Avenue"
    assert (first.bpm, first.elapsed, first.remaining) == (126.75, 1.5, 238.5)
    assert second.remaining == 4
    data["players"]["1"]["is-on-air"] = False
    first, second = dj_link.parse_params(data).decks
    assert first.on_air is False and first.state == "PLAYING"
    assert second.on_air


def test_playing_and_master_are_not_evidence_of_mixer_routing():
    p = player(**{"is-on-air": False, "is-tempo-master": True, "track": None})
    deck, = dj_link.parse_params({"players": {"1": p}}).decks
    assert deck.on_air is None and deck.title == "Unknown track"
    del p["is-on-air"]
    deck, = dj_link.parse_params({"players": {"1": p}, "mixers": {"33": {}}}).decks
    assert deck.on_air is None


def test_blt_offline_samples_and_partial_metadata():
    p = {"address": "127.0.0.1", "track": {"title": "Acid\n" + "é" * 400},
         "is-paused": True, "is-on-air": True}
    snapshot = dj_link.parse_params({"players": {"2": p}})
    assert snapshot.simulated
    deck, = snapshot.decks
    assert deck.state == "PAUSED" and deck.on_air
    assert "\n" not in deck.title and deck.elapsed is deck.remaining is deck.bpm is None
    assert draw_panel(snapshot).mode == "RGBA"
    assert not dj_link.parse_params({}).decks


def test_waveform_and_missing_waveforms(monkeypatch):
    def get(port, path):
        assert port == 17081
        if path == "/params.json":
            return json.dumps({"players": {str(i): player() for i in range(1, 4)}}).encode()
        if path == "/wave-preview/3?width=408&height=56":
            raise TimeoutError()
        buf = io.BytesIO()
        Image.new("RGBA", (100, 20), "cyan" if path.startswith("/wave-preview/1?") else None).save(buf, "PNG")
        return buf.getvalue()

    monkeypatch.setattr(dj_link, "_get", get)
    snapshot = dj_link.read_overlay(17081)
    a, b, c = snapshot.decks
    assert a.waveform.size == dj_link.WAVE_SIZE
    assert b.waveform is c.waveform is None
    assert draw_panel(snapshot).getpixel((20, 120)) == (0, 255, 255, 255)


@pytest.mark.parametrize("raw", [b"not json", b"null", b'{"players":null}'])
def test_invalid_feed_clears_tracks(monkeypatch, raw):
    monkeypatch.setattr(dj_link, "_get", lambda *args: raw)
    snapshot = dj_link.read_overlay(17081)
    assert not snapshot.decks and "17081" in snapshot.status


def test_monitor_does_not_block_or_leave_stale_tracks(monkeypatch):
    started = threading.Event()
    unblock = threading.Event()

    def read(port):
        started.set()
        unblock.wait(2)
        return dj_link.Snapshot()

    monkeypatch.setattr(dj_link, "_read_status", read)
    monitor = dj_link.LinkMonitor(17081)
    try:
        assert started.wait(1)
        assert "Connecting" in monitor.current().status
        monitor._latest = (time.monotonic() - 3, dj_link.demo_snapshot(0))
        assert not monitor.current().decks
    finally:
        unblock.set()
        monitor.close()
    assert not monitor._worker.is_alive()
    assert not monitor._images.is_alive()


def test_cli_and_demo():
    parser = build_parser()
    assert parser.parse_args([]).dj_link is None
    assert parser.parse_args(["--live", "--dj-link"]).dj_link == 17081
    assert parser.parse_args(["--dj-link", "9999"]).dj_link == 9999
    assert parser.parse_args(["--demo", "--dj-link-demo"]).dj_link_demo
    with pytest.raises(SystemExit):
        parser.parse_args(["--dj-link", "--dj-link-demo"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--dj-link", "0"])
    assert [d.on_air for d in dj_link.demo_snapshot(4).decks] == [True, False]
    assert [d.on_air for d in dj_link.demo_snapshot(20).decks] == [False, True]


def test_lumi_announces_simulation_and_explicit_channel_flags():
    p = player(**{"name": "LUMI-SIM-1", "is-on-air": False, "is-tempo-master": True,
                  "beat-within-bar": 3, "address": "192.168.65.2"})
    snapshot = dj_link.parse_params({"players": {"1": p}})
    deck, = snapshot.decks
    assert snapshot.simulated and deck.master and deck.beat == 3
    assert deck.on_air is False
    assert draw_panel(snapshot).mode == "RGBA"
    p["beat-within-bar"] = 255
    assert dj_link.parse_params({"players": {"1": p}}).decks[0].beat is None


def test_slow_waveform_does_not_delay_status(monkeypatch):
    requested = threading.Event()
    release = threading.Event()
    advanced = threading.Event()

    def status(port):
        if requested.is_set():
            advanced.set()
        return dj_link.parse_params({"players": {"1": player()}})

    def image(port, number, *, detail=False):
        requested.set()
        release.wait(2)
        return None

    monkeypatch.setattr(dj_link, "_read_status", status)
    monkeypatch.setattr(dj_link, "_waveform", image)
    monitor = dj_link.LinkMonitor(17081)
    try:
        assert requested.wait(1)
        assert advanced.wait(1)
        assert monitor.current().decks[0].on_air
    finally:
        release.set()
        monitor.close()


def test_waveform_clicks_are_independent_and_use_logical_coordinates():
    from types import SimpleNamespace
    from cube_dance.app import CubeWindow
    from cube_dance.render.hud import HudOverlay

    # Two rows in a 440x316 panel. Test 2x Retina and a window smaller than the HUD.
    hud = HudOverlay.__new__(HudOverlay)
    hud._tex, hud._img_w, hud._img_h = True, 440, 316
    wnd = SimpleNamespace(size=(800, 500), buffer_size=(1600, 1000), mouse_exclusivity=False)
    state = SimpleNamespace(_left=1, wnd=wnd, link_hud=hud, show_controls=False, clean=False,
                            _link_snapshot=dj_link.parse_params({"players": {"3": player(), "5": player()}}),
                            _zoomed=frozenset(), _wave_pressed=False, _buttons=set(), decks_big=True, _link_drawn=True)

    def click(x, y):
        CubeWindow.on_mouse_press_event(state, x, y, 1)
        CubeWindow.on_mouse_release_event(state, x, y, 1)

    click(100, 365)  # outside the waveform
    assert not state._zoomed
    click(100, 406)
    assert state._zoomed == {3}
    click(100, 476)
    assert state._zoomed == {3, 5}
    click(100, 406)
    assert state._zoomed == {5}
    wnd.size = wnd.buffer_size = (244, 200)
    click(100, 170)
    assert not state._zoomed and not state._buttons
    click(100, 40)  # the heading closes it, and a click on the strip opens it again
    assert not state.decks_big
    state._link_drawn = False
    click(100, 170)
    assert state.decks_big and not state._zoomed


def test_the_strip_has_one_short_line_for_each_deck():
    from cube_dance.render.now_playing import draw_strip

    two = dj_link.parse_params({"players": {"3": player(), "5": player()}})
    assert draw_strip(two).size == (440, 56) and draw_panel(two).height > 300
    assert draw_strip(dj_link.parse_params({"players": {}})).size == (440, 32)
    for draw in (draw_strip, draw_panel):  # a tag on just the deck whose song has its own look
        amber = lambda img: sum(n for n, c in img.getcolors(1 << 20) if c[:3] == (255, 176, 32))
        assert amber(draw(two)) == 0 < amber(draw(two, {5})) < amber(draw(two, {3, 5}))


def test_network_waveform_toggle_and_track_change(monkeypatch):
    paths = []
    def fetch(port, path):
        paths.append(path)
        buf = io.BytesIO()
        color = "orange" if "wave-detail" in path else "blue"
        Image.new("RGBA", dj_link.WAVE_SIZE, color).save(buf, "PNG")
        return buf.getvalue()

    snapshot = dj_link.parse_params({"players": {"3": player(), "5": player()}})
    monkeypatch.setattr(dj_link, "_read_status", lambda port: snapshot)
    monkeypatch.setattr(dj_link, "_get", fetch)
    monitor = dj_link.LinkMonitor(17081)
    def wait_for_views(zoomed, expected):
        until = time.monotonic() + 2
        while time.monotonic() < until:
            decks = monitor.current(frozenset(zoomed)).decks
            if [d.waveform.getpixel((0, 0))[:3] for d in decks if d.waveform] == expected:
                return
            time.sleep(.01)
        pytest.fail(f"missing views {expected}, got requests {paths}")

    try:
        preview, detail = (0, 0, 255), (255, 165, 0)
        wait_for_views([], [preview, preview])
        wait_for_views([5], [preview, detail])
        assert "/wave-detail/5?width=408&height=56&scale=1" in paths
        assert not any("wave-detail/3" in path for path in paths)
        wait_for_views([], [preview, preview])
        changed = dj_link.parse_params({"players": {"3": player(**{"track-source-player": 2})}})
        assert changed.decks[0].wave_key(False) != snapshot.decks[0].wave_key(False)
    finally:
        monitor.close()


def test_live_launcher_never_starts_the_simulator(monkeypatch):
    import sys
    from tools.prolink_lab import run
    from types import SimpleNamespace

    class Files:
        def __truediv__(self, name):
            assert name == "jdk/bin/java"
            return self

        def is_file(self):
            return True

    monkeypatch.setattr(run, "BASE", Files())
    monkeypatch.setattr(run, "JAR", Files())
    calls = []
    def receiver(stack, guest=None):
        assert guest is None
        return SimpleNamespace(poll=lambda: None)
    def status():
        if not calls:
            calls.append("first")
            raise ConnectionRefusedError
        return {}
    monkeypatch.setattr(run, "params", status)
    monkeypatch.setattr(run, "start_receiver", receiver)
    monkeypatch.setattr(run.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(sys, "argv", ["run", "--live", "--input-device", "Volt 1"])
    run.main()
    assert calls[1][1:] == ["-m", "cube_dance", "--dj-link", "--live", "--input-mono",
                            "--input-device", "Volt 1"]


def test_track_tags_and_raw_phrase_boundaries_follow_seeks():
    track = {"genre": "Electronica", "key": "6A", "album": "Annual", "label": "RAM",
             "year": 2014, "mood": "HIGH",
             "phrases": [None, {"ms": False, "label": "Bad"}, {"ms": 17, "label": "Intro 2"},
                         {"ms": 16552, "label": "Up 1"}, {"ms": 88276, "label": "Chorus 2"}]}

    def info_at(ms):
        p = player(track=track, **{"time-played": {"raw-milliseconds": ms}, "is-on-air": False})
        return dj_link.parse_params({"players": {"1": p}}).decks[0].info

    assert info_at(16552) == dj_link.TrackInfo("Electronica", "6A", "Annual", "RAM", "2014",
                                              "HIGH", "Up 1", "Chorus 2", 88276, 16552)
    assert info_at(88276).phrase == "Chorus 2" and info_at(90000).next_ms is None
    assert info_at(16551).phrase == "Intro 2"
    assert info_at(0).phrase == "" and info_at(0).next_ms == 17
    assert info_at(None).phrase == "" and info_at(None).next_ms is None
    track.clear()
    track.update(id=1002, genre=False, year=0, phrases="unknown")
    assert info_at(20000) is None


def test_extra_tags_keep_second_deck_zoom_target_aligned():
    from cube_dance.render.now_playing import waveform_at

    track = {"album": "Album" * 100, "genre": "Funk" * 100, "date": "2014-12-01"}
    snapshot = dj_link.parse_params({"players": {"1": player(track=track), "3": player()}})
    assert snapshot.decks[0].info.date == "2014-12-01"
    assert snapshot.decks[1].info is None
    panel = draw_panel(snapshot)
    assert panel.size == (440, 436)
    assert waveform_at(snapshot, 100, 120) == 1
    assert waveform_at(snapshot, 100, 195) is None
    assert waveform_at(snapshot, 100, 255) is None
    assert waveform_at(snapshot, 100, 320) == 3


def test_heard_deck_reports_its_tempo_with_the_pitch_fader():
    import time
    from types import SimpleNamespace

    from cube_dance.dj_link import Deck, DirectLinkMonitor, LinkMonitor, Snapshot

    now = time.monotonic()
    player = SimpleNamespace(is_playing=True, is_on_air=True, tempo=131.2, track_bpm=128.0, beat_fresh=lambda t: True,
                             live_beat_phase=lambda t: 0.25, status_fresh=lambda t, s: True)
    snap = SimpleNamespace(players={2: player}, on_air_known=True, active_player=2, stale_timeout=2.0)
    m = DirectLinkMonitor.__new__(DirectLinkMonitor)
    m._following, m._rx = None, SimpleNamespace(snapshot=lambda: snap)
    assert m.active_tempo() == (131.2, 0.25, 128.0)
    player.beat_fresh = lambda t: False
    assert m.active_tempo() == (131.2, None, 128.0)
    player.is_on_air = False
    assert m.active_tempo() is None

    blt = LinkMonitor.__new__(LinkMonitor)
    blt._following = None
    blt._latest = now, Snapshot(decks=(Deck(number=1, title="A", artist="", state="PLAYING", on_air=True, bpm=126.5, elapsed=1.0, remaining=9.0),))
    assert blt.active_tempo() == (126.5, None)
    blt._latest = now - 5, blt._latest[1]
    assert blt.active_tempo() is None


def test_pressing_master_on_air_moves_the_lights_to_that_deck():
    from types import SimpleNamespace

    from cube_dance.dj_link import DirectLinkMonitor

    def deck():
        return SimpleNamespace(is_playing=True, is_on_air=True, status_fresh=lambda t, s: True)

    one, two = deck(), deck()
    snap = SimpleNamespace(players={1: one, 2: two}, on_air_known=True, active_player=1, stale_timeout=2.0, master=1)
    m = DirectLinkMonitor.__new__(DirectLinkMonitor)
    m._rx = SimpleNamespace(snapshot=lambda: snap)
    m._track_key, m._loaded = (lambda snap, p: "song"), {1: "song", 2: "song"}
    m._cached = SimpleNamespace(decks=[SimpleNamespace(number=1), SimpleNamespace(number=2)])

    def both(last=1):  # the show and the beat must follow the same deck
        m._heard_player()
        look = m.on_air_deck(prefer=last)[0].number
        assert look == m._following
        return look

    two.is_on_air = False
    assert both() == 1
    two.is_on_air = True  # mixing in: stay with the old song
    assert both() == 1
    snap.master = 2
    assert both() == 2 and both() == 2  # MASTER pressed: now, not when the old one's fader closes
    snap.master = None  # nobody, for a moment, while it's handed over
    assert both() == 2
    snap.master = 1
    assert both(2) == 1  # and back
    two.is_on_air = False
    snap.master = 2  # made master in the headphones
    assert both() == 1
    two.is_on_air = True
    assert both() == 1  # it was no signal then, so it isn't one now
    one.is_playing, snap.active_player = False, 2
    assert both() == 2
