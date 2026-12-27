"""Tests for lazy waveform lookahead helpers and tolerant track-attached controls."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from cube_dance.cli import build_parser
from cube_dance.control.state import ControlState
from cube_dance.dj_link_db import WaveformData
from cube_dance.hardware.model import build_hardware_model
from cube_dance.lookahead import (
    TrackLookahead,
    WaveformEnvelope,
    drop_in,
    is_drop,
    is_quiet,
    is_riser,
)
from cube_dance.track_controls import (
    TrackControlStore,
    TrackControls,
    TrackSignature,
    normalize_field,
    score_track_match,
    waveform_shape_signature,
)
from cube_dance.visuals.base import Features
from cube_dance.visuals.engine.mixer import DeckMixer


def _make_structured_arrays(rate_hz: float = 150.0, gain: float = 1.0):
    """30 s synthetic track: 0-10s quiet, 10-18s riser, 18-30s heavy bass drop."""
    n = int(30 * rate_hz)
    energy = np.zeros(n, dtype=np.float32)
    bass = np.zeros(n, dtype=np.float32)
    high = np.zeros(n, dtype=np.float32)
    i10 = int(10 * rate_hz)
    i18 = int(18 * rate_hz)
    # 0..10s: quiet breakdown
    energy[:i10] = 0.12
    bass[:i10] = 0.05
    high[:i10] = 0.10
    # 10..18s: riser (energy and highs climb steadily, bass stays restrained)
    ramp = np.linspace(0.15, 0.58, i18 - i10, dtype=np.float32)
    energy[i10:i18] = ramp
    bass[i10:i18] = 0.14
    high[i10:i18] = np.linspace(0.15, 0.85, i18 - i10, dtype=np.float32)
    # 18..30s: heavy drop
    energy[i18:] = 0.95
    bass[i18:] = 0.95
    high[i18:] = 0.65
    return energy * gain, bass * gain, high * gain


def _encode_pwv5_detail(energy: np.ndarray, bass: np.ndarray, high: np.ndarray) -> WaveformData:
    buf = bytearray()
    for e, b, h in zip(energy, bass, high):
        height = max(0, min(31, int(round(float(e) * 31))))
        r = max(0, min(7, int(round(float(b) * 7))))
        bl = max(0, min(7, int(round(float(h) * 7))))
        g = max(0, min(7, int(round(float(e) * 5))))
        word = (r << 13) | (bl << 10) | (g << 7) | (height << 2)
        buf.extend(struct.pack(">H", word))
    return WaveformData(bytes(buf), is_color=True, is_detail=True)


def test_lookahead_is_strictly_lazy():
    calls = 0

    def build():
        nonlocal calls
        calls += 1
        e, b, h = _make_structured_arrays()
        return WaveformEnvelope.from_arrays(e, b, h, rate_hz=150.0)

    lk = TrackLookahead(build, playhead_s=2.0, bpm=128.0)
    # Constructing TrackLookahead does zero work
    assert calls == 0
    assert lk.is_quiet() is True
    assert calls == 1
    # Subsequent queries reuse the cached envelope
    assert lk.is_riser() is False
    assert lk.is_drop(ahead_s=4.0) is False
    assert calls == 1


@pytest.mark.parametrize("gain", [1.0, 0.15])
def test_quiet_riser_and_drop_are_volume_invariant(gain):
    e, b, h = _make_structured_arrays(gain=gain)
    env = WaveformEnvelope.from_arrays(e, b, h, rate_hz=150.0)

    # Quiet breakdown at t=2s
    assert env.is_quiet(2.0, window_s=4.0) is True
    assert env.is_riser(2.0, window_s=6.0) is False
    assert env.is_drop(2.0, ahead_s=4.0) is False

    # Riser at t=10s..16s
    assert env.is_riser(10.0, window_s=6.0) is True
    assert env.is_quiet(11.0, window_s=4.0) is False

    # Drop at t=18s detected 3s ahead from t=15s
    assert env.is_drop(15.0, ahead_s=4.0) is True
    eta = env.drop_in(15.0, max_ahead_s=8.0)
    assert eta is not None and 2.5 <= eta <= 3.5

    # Well inside the sustained drop (t=23s), no new drop or quiet ahead
    assert env.is_quiet(23.0, window_s=4.0) is False
    assert env.is_drop(23.0, ahead_s=4.0) is False


def test_pwv5_waveform_lookahead_and_program_frame_helpers():
    e, b, h = _make_structured_arrays(rate_hz=150.0)
    wf = _encode_pwv5_detail(e, b, h)
    env = WaveformEnvelope.from_waveform(wf)
    assert env is not None
    assert env.is_quiet(2.0) is True
    assert env.is_riser(10.0) is True
    assert env.is_drop(15.0, ahead_s=4.0) is True

    # Program API Frame exposes lazy is_quiet / is_riser / is_drop / drop_in
    model = build_hardware_model()
    mx = DeckMixer(model)
    code = (
        "API = 1\n"
        "def render(f, rgb):\n"
        "    if f.is_drop(4.0):\n"
        "        rgb[:] = (1.0, 0.0, 0.0)\n"
        "    elif f.is_riser():\n"
        "        rgb[:] = (0.0, 1.0, 0.0)\n"
        "    elif f.is_quiet():\n"
        "        rgb[:] = (0.0, 0.0, 0.5)\n"
        "    else:\n"
        "        rgb[:] = (0.1, 0.1, 0.1)\n"
    )
    mx.load_code(0, code, "lookahead_demo")

    # No lookahead attached -> safe False fallback
    mx.update(model, 0.0, Features())
    assert np.allclose(model.colors[0], [0.085, 0.085, 0.085], atol=1e-3)

    # Quiet at t=2s -> blue
    lk_q = TrackLookahead(lambda: env, playhead_s=2.0, bpm=128.0)
    assert is_quiet(lk_q) and not is_drop(lk_q)
    mx.update(model, 0.02, Features(lookahead=lk_q))
    assert model.colors[0, 2] > model.colors[0, 0]

    # Riser at t=10.5s -> green (drop is 7.5s away, outside 4s window)
    lk_r = TrackLookahead(lambda: env, playhead_s=10.5, bpm=128.0)
    assert is_riser(lk_r) and not is_drop(lk_r, ahead_s=4.0)
    mx.update(model, 0.04, Features(lookahead=lk_r))
    assert model.colors[0, 1] > model.colors[0, 0]

    # Drop coming in 3s at t=15s -> red
    lk_d = TrackLookahead(lambda: env, playhead_s=15.0, bpm=128.0)
    assert is_drop(lk_d, ahead_s=4.0) and drop_in(lk_d, max_ahead_s=8.0) == pytest.approx(3.0, abs=0.5)
    mx.update(model, 0.06, Features(lookahead=lk_d))
    assert model.colors[0, 0] > model.colors[0, 1]


def test_tolerant_track_controls_matching_across_versions_and_volumes(tmp_path):
    e_loud, b_loud, h_loud = _make_structured_arrays(gain=1.0)
    e_quiet, b_quiet, h_quiet = _make_structured_arrays(gain=0.2)
    env_loud = WaveformEnvelope.from_arrays(e_loud, b_loud, h_loud, rate_hz=150.0)
    env_quiet = WaveformEnvelope.from_arrays(e_quiet, b_quiet, h_quiet, rate_hz=150.0)

    # Completely different song contour (starts loud, ends quiet)
    e_other = np.concatenate([np.full(2250, 0.9, np.float32), np.full(2250, 0.1, np.float32)])
    env_other = WaveformEnvelope.from_arrays(e_other, rate_hz=150.0)

    assert normalize_field("04 - Night Swim (Extended Mix) [Master v3] (-3dB).flac") == "night swim"

    store_path = tmp_path / "track_controls.json"
    store = TrackControlStore(store_path)
    sig = TrackSignature(
        title="Night Swim (Extended Mix) [Master v3].flac",
        artist="Glass Avenue",
        bpm=128.0,
        duration_s=30.0,
        shape=waveform_shape_signature(env_loud),
    )
    ctrls = TrackControls(
        presets=("plasma", "matrix", "deep", "atlas"),
        faders=(0.9, 0.35, 0.0, 0.0),
        deck_knobs={"0": (0.8, 0.2, 0.6, 0.5)},
        buttons={"SYNC": True, "REVERSE": False},
        focus_deck=0,
        notes="Cyan build then red drop",
    )
    store.bind(sig, ctrls)

    # Reload from disk to verify JSON persistence
    reloaded = TrackControlStore(store_path)

    # 1. Different file edit, version tag, format, volume & DJ pitch (+3.5%)
    hit = reloaded.match(
        title="04 - Night Swim (Radio Edit) -3dB.wav",
        artist="Glass Avenue",
        bpm=132.5,
        duration_s=28.0,
        waveform=env_quiet,
    )
    assert hit is not None and hit[1] >= 0.90

    # 2. Combined "Artist - Title" with blank artist tag and remaster suffix
    hit2 = reloaded.match(
        title="Glass Avenue - Night Swim (2024 Remaster) (320kbps).mp3",
        artist="",
        bpm=128.0,
    )
    assert hit2 is not None and hit2[1] >= 0.90

    # 3. Untagged file at 20% volume matched purely by volume-invariant waveform shape
    hit3 = reloaded.match(title="", artist="", bpm=129.0, waveform=env_quiet)
    assert hit3 is not None and hit3[1] >= 0.80

    # 4. Completely unrelated track must NOT match
    miss = reloaded.match(title="Solaris", artist="Voidtype", bpm=174.0, waveform=env_other)
    assert miss is None


def test_capture_and_apply_live_track_controls_and_cli(tmp_path):
    model = build_hardware_model()
    mx = DeckMixer(model)
    ctrl = ControlState()
    mx.set_deck_preset(0, "plasma")
    mx.set_deck_preset(1, "matrix")
    ctrl.faders = [0.75, 0.4, 0.0, 0.0]
    mx.volumes = list(ctrl.faders)
    mx.set_knob(0, 0, 0.82)
    ctrl.buttons["SYNC"] = True
    ctrl.focus_deck = 1

    store = TrackControlStore(tmp_path / "bindings.json")
    binding = store.capture_live("Night Swim (Original Mix)", "Glass Avenue", mx, ctrl, bpm=128.0)

    # Reset mixer & controls to different values, then recall from matched version
    mx2 = DeckMixer(model)
    ctrl2 = ControlState()
    mx2.set_deck_preset(0, "atlas")
    ctrl2.faders = [0.1, 0.0, 0.0, 0.0]
    ctrl2.buttons["SYNC"] = False

    found = store.match("Night Swim (Club Edit).wav", "Glass Avenue", bpm=130.0)
    assert found is not None and found[0].key == binding.key
    TrackControlStore.apply_to_live(found[0], mx2, ctrl2)
    assert mx2.preset_name[0] == "plasma"
    assert mx2.preset_name[1] == "matrix"
    assert ctrl2.faders[0] == pytest.approx(0.75)
    assert ctrl2.faders[1] == pytest.approx(0.4)
    assert mx2.knob_vals(0)[0] == pytest.approx(0.82)
    assert ctrl2.buttons["SYNC"] is True
    assert ctrl2.focus_deck == 1

    # CLI flag parses cleanly
    ns = build_parser().parse_args(["--live", "--dj-link-udp", "--track-controls", str(tmp_path / "bindings.json")])
    assert ns.track_controls == str(tmp_path / "bindings.json")


@pytest.mark.parametrize("onset", [90.0, 90.1, 90.37])
def test_drop_time_holds_still_as_the_playhead_moves(onset):
    t = np.arange(200 * 150) / 150
    env = WaveformEnvelope.from_arrays(np.where((t > 60) & (t < onset), .2, .9), rate_hz=150)
    found = [now + env.drop_in(now, 16) for now in np.arange(76, onset, .037)]
    assert max(found) - min(found) <= .001
    assert found[0] == pytest.approx(onset, abs=.03)


def test_drop_in_gives_the_next_drop_not_the_biggest():
    t = np.arange(60 * 150) / 150
    e = np.select([t < 10, t < 16, t < 26], [.4, .8, .05], .9)
    assert WaveformEnvelope.from_arrays(e, rate_hz=150).drop_in(5, 40) == pytest.approx(5, abs=.05)


@pytest.mark.parametrize("a, b", [
    (("Part 1", "Luke"), ("Part 2", "Luke")),
    (("Deep Blue", "Luke"), ("Deep Red", "Luke")),
    (("Sunrise", "Luke"), ("Sunset", "Luke")),
    (("Strobe", "Luke"), ("Strobe (Someone Remix)", "Luke")),
    (("Hold Me Close", "Luke"), ("Hold Me Close", "Other Person")),
    (("Hold Me Close", "The Birds"), ("Hold Me Close", "The Fish")),
])
def test_other_songs_do_not_match(a, b):
    store = TrackControlStore()
    store.bind(TrackSignature(*a, bpm=174.), TrackControls())
    assert store.match(*b, bpm=174.) is None
    assert store.match(*a, bpm=174.) is not None


def _monitor(**changes):
    """Deck 3 with a loaded waveform, on a monitor whose network is faked."""
    import time
    from types import SimpleNamespace

    from cube_dance.dj_link import Deck, DirectLinkMonitor, Snapshot
    from cube_dance.dj_link_udp import LinkSnapshot, PlayerState

    now = time.monotonic()
    fields = dict(number=3, address="10.0.0.3", is_playing=True, is_on_air=True, track_source_player=3,
                  track_source_slot=3, track_type=1, rekordbox_id=7, last_seen=now, status_at=now)
    m = DirectLinkMonitor.__new__(DirectLinkMonitor)
    m._meta = None
    m._env_cache = {}
    m._loaded = {3: ("10.0.0.3", 3, 1, 7)}
    m._bundles = {3: SimpleNamespace(detail=WaveformData(b"\xff\xff" * 3000, True, True), preview=None, meta=None)}
    m._cached = Snapshot(decks=(Deck(
        number=3, title="Night Swim", artist="Luke", state="PLAYING", on_air=True, bpm=174.,
        elapsed=2., remaining=18.),))

    def show(on_air_known=True, others=(), **over):
        deck = PlayerState(**{**fields, **changes, **over})
        players = {3: deck, **{p.number: p for p in others}}
        snap = LinkSnapshot(players=players, master=None, active_player=3, packet_count=1,
                            last_packet_at=now, stale=False, errors={}, on_air_known=on_air_known)
        m._rx = SimpleNamespace(snapshot=lambda: snap)
        return m

    return show, PlayerState, fields


def test_headphone_preview_and_stopped_decks_change_nothing():
    show, _, _ = _monitor()
    assert show().on_air_deck() and show().active_lookahead()
    for over in ({"is_on_air": False}, {"is_playing": False}):
        assert show(**over).on_air_deck() is None
        assert show(**over).active_lookahead() is None
    assert show(status_at=0.).on_air_deck() is None
    # Without a mixer nothing says what is on air: no recall, but lookahead still works.
    assert show(on_air_known=False, is_on_air=False).on_air_deck() is None
    assert show(on_air_known=False, is_on_air=False).active_lookahead()


@pytest.mark.parametrize("swap", [{"rekordbox_id": 8}, {"track_source_slot": 2}, {"address": "10.0.0.9"}, {"track_type": 2}])
def test_new_track_never_uses_the_previous_waveform(swap):
    show, _, _ = _monitor()
    assert show(**swap).active_lookahead() is None
    assert show(**swap).on_air_deck() is None


def test_recall_stays_with_its_deck_and_repeats_after_leaving_the_air():
    from types import SimpleNamespace

    from cube_dance.app import CubeWindow
    from cube_dance.profiles import Profiles

    show, PlayerState, fields = _monitor()
    model = build_hardware_model()
    app = SimpleNamespace(visual=DeckMixer(model), controls=ControlState(), track_controls=TrackControlStore(),
                          profiles=Profiles("/nonexistent"), _use_profile_controls=lambda: None, autopilot=True, _fading={}, _take_channels=lambda deck: None,
                          _nameless_at=None, _auto_pick=None, _library=None,
                          _last_recalled_track=None, _auto_track=None, _song_look=None, _auto_look=None, genre_looks=False, songs=None, _reset_pickup=lambda: None, _say=print,
                          f1=SimpleNamespace(mark_dirty=lambda: None), link=show(),
                          audio=SimpleNamespace(sound_live=True))
    app._on_air_track = lambda: CubeWindow._on_air_track(app)
    app._load_song_program = lambda *a: False
    recall = lambda: CubeWindow._maybe_recall_track_controls(app)
    app.controls.faders[0] = .7
    CubeWindow._bind_active_track_controls(app)
    app.controls.faders[0] = .2
    recall()
    assert app.controls.faders[0] == .2  # saving isn't a recall
    app.link = show(others=[PlayerState(**{**fields, "number": 1})])
    recall()
    assert app.controls.faders[0] == .2  # deck 1 joining the mix doesn't take over
    app.link = show(is_on_air=False)
    recall()
    assert app.controls.faders[0] == .2
    app.link = show()
    app.audio.sound_live = False
    recall()
    assert app.controls.faders[0] == .2  # the decks can't take over from a silent input
    app.audio.sound_live = True
    recall()
    assert app.controls.faders[0] == .7
    app.controls.faders[0] = .3
    recall()
    assert app.controls.faders[0] == .3  # once per play
def test_genre_fallback_bindings_and_song_precedence(tmp_path):
    path = tmp_path / "controls.json"
    store = TrackControlStore(path)
    dnb_ctrls = TrackControls(presets=("strobe", "inferno", "matrix", "deep"), faders=(0.95, 0.2, 0.0, 0.0))
    house_ctrls = TrackControls(presets=("aurora", "clouds", "deep", "atlas"), faders=(0.8, 0.0, 0.0, 0.0))
    song_ctrls = TrackControls(presets=("plasma", "snake", "deep", "atlas"), faders=(0.85, 0.5, 0.0, 0.0))

    store.bind_genre("Drum & Bass", dnb_ctrls)
    store.bind_genre("House", house_ctrls)
    store.bind(TrackSignature(title="Solaris", artist="Voidtype", bpm=174.0), song_ctrls)

    reloaded = TrackControlStore(path)
    # Unbound DnB track matches genre shorthand & subgenre tolerantly
    hit_dnb = reloaded.match(title="Brand New Dubplate", artist="Unknown", genre="Liquid DnB", bpm=174.0)
    assert hit_dnb is not None and hit_dnb[0].kind == "genre" and hit_dnb[0].controls.presets[0] == "strobe"

    hit_dnb2 = reloaded.match(title="Roller", artist="DJ X", genre="D&B", bpm=172.0)
    assert hit_dnb2 is not None and hit_dnb2[0].kind == "genre" and hit_dnb2[0].controls.presets[0] == "strobe"

    # Subgenre "Tech House" falls back to "House"
    hit_house = reloaded.match(title="Groove Tool", artist="DJ Y", genre="Tech House", bpm=126.0)
    assert hit_house is not None and hit_house[0].kind == "genre" and hit_house[0].controls.presets[0] == "aurora"

    # Specific song binding ALWAYS beats the genre fallback
    hit_song = reloaded.match(title="Solaris (VIP Mix).wav", artist="Voidtype", genre="Drum & Bass", bpm=174.0)
    assert hit_song is not None and hit_song[0].kind == "track" and hit_song[0].controls.presets[0] == "plasma"

    # Unrelated genre returns None
    assert reloaded.match(title="Waltz", artist="Chopin", genre="Classical", bpm=90.0) is None


@pytest.mark.parametrize("track, bound, same", [
    ("Trap", "Rap", False), ("Deep House", "Tech House", False), ("Bass", "Drum & Bass", False),
    ("Warehouse", "House", False), ("Hard Techno", "Hard Trance", False),
    ("Liquid D&B", "DnB", True), ("Psytrance", "Trance", True), ("Psy-Trance", "psy", True),
])
def test_genre_matches_whole_words_only(track, bound, same):
    store = TrackControlStore()
    store.bind_genre(bound, TrackControls())
    assert (store.match(genre=track) is not None) is same


def test_missing_genre_saves_nothing_and_a_song_beats_its_genre(capsys):
    from types import SimpleNamespace

    from cube_dance.app import CubeWindow

    info = SimpleNamespace(genre="")
    deck = SimpleNamespace(number=3, source="USB", title="Night Swim", artist="Luke", bpm=174.,
                           elapsed=1., remaining=9., info=info)
    app = SimpleNamespace(visual=DeckMixer(build_hardware_model()), controls=ControlState(),
                          track_controls=TrackControlStore(), _last_recalled_track=None, _say=print,
                          link=SimpleNamespace(on_air_deck=lambda prefer=None: (deck, None)))
    app._on_air_track = lambda: CubeWindow._on_air_track(app)
    app._load_song_program = lambda *a: False
    CubeWindow._bind_active_track_controls(app, as_genre=True)
    assert not app.track_controls.has_any() and "no genre" in capsys.readouterr().out
    info.genre = "Jungle"
    CubeWindow._bind_active_track_controls(app, as_genre=True)
    CubeWindow._bind_active_track_controls(app)
    match = lambda title: app.track_controls.match(title, "Luke", genre="Jungle")[0].kind
    assert (match("Night Swim"), match("Another Tune")) == ("track", "genre")


def test_silent_or_lost_input_switches_deck_help_off_until_sound_returns():
    from types import SimpleNamespace

    from cube_dance.audio.source import AudioSource

    end, loud = 0, .3
    rng = np.random.default_rng(1)

    def latest_window(n):
        return end, (rng.normal(0, loud, (n, 2))).astype(np.float32)

    source = AudioSource(SimpleNamespace(sr=48000, is_live=True, channels=2, duration=0., latest_window=latest_window))
    assert not source.sound_live  # nothing heard yet

    def run(seconds, volume, arriving=True):
        nonlocal end, loud
        loud = volume
        states = []
        for _ in range(round(seconds * 60)):
            end += 800 if arriving else 0
            source.features(1 / 60)
            states.append(source.sound_live)
        return states

    assert all(run(3, .3))
    assert all(run(4, .1))  # a breakdown is still sound
    assert all(run(1, 0.))  # so is a one second gap before a drop
    assert all(run(1, .3))
    assert not run(3, 0.)[-1]
    assert run(1, .3)[0]  # back at once
    assert not run(3, .3, arriving=False)[-1]  # an unplugged input repeating its last samples
