import time
from types import SimpleNamespace

import numpy as np
import pytest

from cube_dance import presets
from cube_dance.app import CubeWindow
from cube_dance.control import ControlState
from cube_dance.hardware.live import LedOutput
from cube_dance.hardware.model import build_hardware_model
from cube_dance.hardware.sacn import make_sacn_sink
from cube_dance.songmatch import SongPrograms
from cube_dance.profiles import Profiles
from cube_dance.track_controls import TrackControlStore
from cube_dance.visuals.engine.mixer import DeckMixer

MODEL = build_hardware_model()
SHOW = '''API = 1
SONG = {"title": "%s", "artist": "%s", "seconds": 200}
def setup(cube): return {}
def render(f, rgb): rgb += 0.5
'''


class Wire:
    """Stands in for the network: remembers what was sent, or has no cable."""

    def __init__(self):
        self.sent, self.unplugged = [], False

    def sendto(self, data, where):
        if self.unplugged:
            raise OSError("Network is unreachable")
        self.sent.append(data)


def _until(done, seconds=5.0):
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end
        time.sleep(0.005)


def test_leds_keep_getting_the_last_frame_and_survive_an_unplugged_cable():
    wire, said = Wire(), []
    sink = make_sacn_sink("10.0.0.9", universe_offset=1, sock=wire)
    assert sink.n_leds == MODEL.n
    out = LedOutput(sink, fps=200, say=said.append)
    assert not wire.sent  # nothing until there's a picture
    out.show(np.ones((MODEL.n, 3), np.float32))
    _until(lambda: out.frames >= 3)  # shown once, sent again and again: the window can stall
    assert max(wire.sent[0][126:]) == 255
    wire.unplugged = True
    _until(lambda: out.error)
    wire.unplugged = False
    before = out.frames
    _until(lambda: out.frames > before)
    out.close()
    assert len(said) == 2 and "still trying" in said[0] and "again" in said[1]
    assert max(wire.sent[-1][126:]) == 0  # dark at the end


@pytest.fixture
def night(tmp_path):
    """The app without its window, playing whatever ``play`` says is on air."""
    for name, artist in (("Night Swim", "Luke"), ("Copper Wire", "Vera")):
        (tmp_path / f"{name.replace(' ', '_').lower()}.py").write_text(SHOW % (name, artist))
    now = SimpleNamespace(track=None)
    app = SimpleNamespace(visual=DeckMixer(MODEL), controls=ControlState(), track_controls=TrackControlStore(),
                          profiles=Profiles("/nonexistent"), _use_profile_controls=lambda: None, autopilot=True, _fading={}, _take_channels=lambda deck: None,
                          _nameless_at=None, _auto_pick=None,
                          _last_recalled_track=None, _auto_track=None, _song_look=None, _auto_look=None, _last_focus=0, genre_looks=True,
                          songs=SongPrograms(tmp_path), f1=SimpleNamespace(mark_dirty=lambda: None),
                          audio=SimpleNamespace(sound_live=True), _on_air_track=lambda: now.track, _reset_pickup=lambda: None, _say=lambda text: said.append(text), said=(said := []))
    app._library = app.songs
    for name in ("_look_file", "_show_look", "_show_song_program", "_song_library", "_load_song_program", "_after_auto_load", "_maybe_recall_track_controls"):
        setattr(app, name, lambda *a, _n=name: getattr(CubeWindow, _n)(app, *a))

    def frame():
        """What _apply_perf_controls does with the preset encoder on every frame."""
        focus = app.controls.focus_deck
        if app.controls.p % len(presets.PRESET_ORDER) != app.visual.preset_index[focus]:
            app.visual.set_deck_preset(focus, presets.PRESET_ORDER[app.controls.p])

    def play(title, artist="", genre=""):
        now.track = None if title is None else ((title, artist, genre), dict(
            title=title, artist=artist, genre=genre, bpm=None, duration_s=200, waveform=None))
        app._maybe_recall_track_controls()
        frame()
        return app.visual.preset_name[0]

    app.play = play
    return app


def test_a_look_picked_for_a_song_outlives_the_next_frame(night):
    assert night.play("Any", "Body", "Techno") == "piston"
    assert night.play("Night Swim", "Luke") == "night_swim"
    night.controls.p = presets.PRESET_ORDER.index("punchy")  # someone turns the encoder
    assert night.play("Night Swim", "Luke") == "punchy"
    assert night.play(None) == "punchy"
    assert night.play("Night Swim", "Luke") == "punchy"  # a gap in the same song leaves their pick alone
    assert night.play("Copper Wire", "Vera") == "copper_wire"  # but the next song gets its own
    assert [text.split(" has")[0] for text in night.said] == ["MAPPED: Night Swim", "MAPPED: Copper Wire"]  # and says so


def test_a_songs_show_does_not_run_on_through_an_unknown_song(night):
    night.play("Night Swim", "Luke")
    assert night.play("", "") == "night_swim"  # tags still on their way
    assert night.play("Something Else", "Nobody") == "circuit"  # a new song always changes the look
    night.genre_looks = False
    night.play("Night Swim", "Luke")
    assert night.play("Something Else", "Nobody") == "deep"
    night.controls.p = presets.PRESET_ORDER.index("snake")
    assert night.play("Another One", "Nobody") == "snake"  # picked by hand, so it stays


def test_a_song_loads_where_it_can_be_seen(night):
    night.controls.focus_deck, night._last_focus = 2, 2
    night.controls.faders[:] = [1.0, 0.0, 0.0, 0.0]
    night.play("Night Swim", "Luke")
    assert night.visual.preset_name[0] == "night_swim"


def test_controls_saved_over_a_songs_show_bring_that_show_back(night):
    night.play("Night Swim", "Luke")
    CubeWindow._bind_active_track_controls(night)
    night.play("Copper Wire", "Vera")
    assert night.play("Night Swim", "Luke") == "night_swim"


def test_a_new_song_replaces_the_last_one_wherever_it_is_showing(night):
    night.play("Night Swim", "Luke")
    night.controls.faders[0], night.controls.faders[1] = 0.85, 0.3
    night.controls.focus_deck = 1  # touching a fader moves the focus
    night.play("Copper Wire", "Vera")
    assert night.visual.preset_name[0] == "copper_wire" and night.visual.preset_name[1] != "copper_wire"
    night.play("Something Else", "Nobody")
    assert night.visual.preset_name[0] == "circuit"


def test_a_saved_genre_look_does_not_undo_changes_after_a_gap(night):
    night.play("Any", "Body", "House")
    CubeWindow._bind_active_track_controls(night, as_genre=True)
    night.play("Other", "Body", "House")
    night.controls.faders[0], night.controls.buttons["CAPTURE"] = 0.4, True
    night.play(None)
    night.play("Other", "Body", "House")
    assert night.controls.faders[0] == 0.4 and night.controls.buttons["CAPTURE"]


def test_sacn_skips_the_reserved_universe_unless_told_not_to():
    def universes(**k):
        wire = Wire()
        make_sacn_sink("10.0.0.9", sock=wire, **k).send_frame(np.ones((MODEL.n, 3), np.float32))
        return [int.from_bytes(p[113:115], "big") for p in wire.sent]

    assert universes(universe_offset=None) == list(range(1, 72))
    assert universes(universe_offset=0)[0] == 0


def test_one_refused_packet_does_not_cost_the_rest_of_the_frame():
    class Full(Wire):
        def sendto(self, data, where):
            if data[113:115] == b"\0\x05":
                raise OSError("No buffer space available")
            super().sendto(data, where)

    wire = Full()
    with pytest.raises(OSError):
        make_sacn_sink("10.0.0.9", universe_offset=1, sock=wire).send_frame(np.ones((MODEL.n, 3), np.float32))
    assert len(wire.sent) == 70


def test_the_power_limit_dims_only_what_goes_over():
    amps = lambda sink, level: sum(sum(p[126:]) for p in sink.pack(np.full((MODEL.n, 3), level, np.float32)).values()) / 255 * 0.02
    free, tight = (make_sacn_sink("10.0.0.9", max_amps=a, sock=Wire()) for a in (0, 150))
    assert amps(free, 1.0) > 600
    assert 140 < amps(tight, 1.0) <= 150
    assert amps(tight, 0.3) == amps(free, 0.3)


def test_ctrl_c_or_a_crash_still_turns_the_cube_off(tmp_path):
    import subprocess
    import sys

    code = f"""
import sys, time, numpy as np
from cube_dance.hardware.live import LedOutput
from cube_dance.hardware.sacn import make_sacn_sink
class Wire:
    last = None
    def sendto(self, data, where): Wire.last = max(data[126:]); open({str(tmp_path / 'last')!r}, 'w').write(str(Wire.last))
sink = make_sacn_sink('10.0.0.9', sock=Wire())
out = LedOutput(sink); out.show(np.ones((sink.n_leds, 3), np.float32))
while not out.frames: time.sleep(0.01)
raise RuntimeError('the window broke')
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert "the window broke" in done.stderr
    assert (tmp_path / "last").read_text() == "0"


def test_a_bad_sample_from_the_sound_card_does_not_stick():
    from cube_dance.audio.live import LiveAudioInput

    live = LiveAudioInput(sr=48000)
    block = np.zeros((64, live.channels), np.float32)
    block[3], block[4], block[5] = np.nan, np.inf, 1e30
    live._write(block, captured=True)
    heard = live.latest_window(64)[1]
    assert np.isfinite(heard).all() and np.abs(heard).max() <= 4


def test_moving_effects_keep_their_pace_late_in_the_night():
    from cube_dance.visuals.engine.effects2 import Tunnel

    def change(start):
        e, frames = Tunnel(MODEL), []
        for i in range(30):
            ctx = SimpleNamespace(t=start + i / 60, dt=1 / 60, energy=0.5 + 0.1 * (i % 2), evo_hue=0.0, sat=lambda s: s)
            frames.append(np.zeros((MODEL.n, 3), np.float32))
            e.apply(ctx, frames[-1])
        return np.abs(np.diff(frames, axis=0)).mean()

    assert change(30000.0) == pytest.approx(change(0.0), rel=0.05)
