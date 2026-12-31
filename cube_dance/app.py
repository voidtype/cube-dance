"""Interactive native viewer (moderngl-window).

Wires the cube model, placeholder pattern, scene, and cameras into a real-time
render loop with two navigation modes (orbit / fly) and an on-screen help HUD.

The lights come first. They have a loop of their own (``_keep_time``), and the
window only shows the latest picture it made.
"""

from __future__ import annotations

import contextlib
import dataclasses
import faulthandler
import functools
import gc
import math
import os
import sys
import threading
import time
import traceback
from pathlib import Path

import moderngl_window as mglw

from .awake import screen_on
from .audio import AudioSource
from .audio.mix import DeckMix, MixSource
from .config import CubeConfig
from .control import ControlMap, ControlState
from .control.f1_usb import F1Usb
from .control.midi import MidiInput
from .dj_link import DirectLinkMonitor, LinkMonitor, Snapshot, demo_snapshot
from .songmatch import SongProgram, SongPrograms
from .profiles import Profiles
from .track_controls import TrackControlStore
from .hardware.live import LedOutput
from .hardware.model import build_hardware_model
from .hardware.strip_map import strip_map_for
from .led_topology import build_model
from .mapper import Mapper
from .recording import SessionRecorder
from .render.camera import FlyCamera, OrbitCamera
from .render.hud import HudOverlay
from .render.mapper import MapButtons, ray
from .render.menu import Menu
from .render.now_playing import draw_panel, draw_strip, strip_text, waveform_at
from .render.profiles import ProfilePanel
from .render.scene import CubeScene
from .render.virtual_f1 import VirtualF1
from .visuals import Features, PlaceholderVisual, VuMeter
from .visuals.engine.mixer import DeckMixer
from .show import RaveShow, build_show
from .visuals.params import VisualParams
from .window import true_size
from . import presets


SONGS = Path(__file__).resolve().parents[1] / "songs"  # searched when no --song-programs folder is given
HANG = 6.0  # seconds without a new picture before it's worth starting again
MASTER_FPS = 40  # pictures a second for the lights, whatever the window manages. All are sent, evenly spaced


def _fmt_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


def _status_lines(mode: str, paused: bool, audio_line: str | None = None,
                  mouse_capture: bool = False) -> list[str]:
    """What's playing and how to look around. Everything else is in the menu."""
    if mode == "orbit":
        move = "Drag to turn | Shift/right-drag slide | Scroll zoom"
    else:
        look = "mouse look (M frees the cursor)" if mouse_capture else "drag to look"
        move = f"WASD move | {look} | Space/E up | Ctrl/Q down | Shift fast"
    return [audio_line or ("PATTERN PAUSED" if paused else "Cube Dance"), move]


def leave_full_screen(wnd) -> bool:
    """Go back to a window. False if it already was one."""
    if getattr(wnd, "fullscreen", False):  # F11
        wnd.fullscreen = False
        return True
    mac = getattr(getattr(wnd, "_window", None), "_nswindow", None)  # the green button on a Mac
    if mac is not None and mac.styleMask() & 1 << 14:
        mac.toggleFullScreen_(None)
        return True
    return False


def _shared(event):
    """For what the window's events change while the master is reading it."""
    @functools.wraps(event)
    def held(self, *args):
        with getattr(self, "_lock", None) or contextlib.nullcontext():
            return self._safely("window", event, self, *args) if hasattr(self, "_safely") else event(self, *args)
    return held


class CubeWindow(mglw.WindowConfig):
    gl_version = (3, 3)
    title = "Cube Dance — Phase 0"
    window_size = (1280, 800)
    aspect_ratio = None
    resizable = True
    vsync = True
    samples = 4

    config_overrides: dict = {}
    audio_file = None  # set by the CLI (an AudioFile) to drive a VU meter
    mute: bool = False
    loop: bool = False
    visual_choice: str = "auto"
    preset: str = "deep"
    show_name: str | None = None  # autonomous show to run (e.g. "dustlight")
    show_minutes: float = 2.5  # compress the whole night into this many minutes (loops)
    record_auto: bool = False
    record_fps: int = 30
    record_dir: str = "recordings"
    dj_link_port: int | None = None
    dj_link_demo: bool = False
    dj_link_udp: bool = False
    dj_link_announce: bool = False
    dj_link_bind: str = ""
    track_controls_path: str | None = None
    autopilot: bool = True  # picks the look for each song by itself
    clear_channels: bool = True  # and turns channels 2, 3 and 4 down when it does
    _fading: dict = {}  # channels it's turning down, and where it left each fader
    genre_looks: bool = False
    song_programs: str | None = None
    match_tolerance: float = 0.5
    profile: str | None = None
    profiles_folder: str | None = None
    map_config: str | None = None
    boards: str = ""  # where the extra LED boards go: a spot in stage.toml, "off", or "" for the usual one
    led_watch = None
    led_sink = None  # set by the CLI (a DmxSink) to drive the real cube
    initial_zoom: frozenset[int] = frozenset()
    # The window and the master share the controls: whoever changes them holds the lock
    _lock = threading.RLock()
    _stop = threading.Event()
    _master = None
    _troubles: dict = {}  # what isn't working, and why
    _told: dict = {}  # when each was last printed
    _draw_at = 0.0  # when the window last started a picture
    _beat_at = 0.0  # when the master last finished a picture
    _hud_stale = False
    _record_next = False
    menu = None
    map_strips: bool = False  # start in mapping mode
    strips = None  # which real strip is where, if this is the real cube
    mapper = None  # while in mapping mode
    _map_press = None  # where the mouse went down, to tell a click from a drag
    _quit_at = float("-inf")  # when Quit was last clicked in the menu
    _quit_next = False
    clean = False  # nothing on screen but the cube, and anything that has gone wrong

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        true_size(self.wnd)
        self._lock, self._stop = threading.RLock(), threading.Event()

        valid = {f.name for f in dataclasses.fields(CubeConfig)}
        overrides = {k: v for k, v in self.config_overrides.items() if k in valid and v is not None}
        self.cfg = CubeConfig(**overrides)
        # The real cube, unless a density flag asks for the old idealised one.
        dense = {"edge_leds_per_m", "corner_leds_per_m"} & set(overrides)
        self.model = build_model(self.cfg) if dense else build_hardware_model(config_path=self.map_config, cfg=self.cfg)
        self.leds = None
        self.wnd.exit_key = None  # the window library would quit on the first Esc
        self._esc_at = float("-inf")
        self._hud_on = False
        if self.led_sink is not None:
            if self.led_sink.n_leds != self.model.n:
                raise SystemExit(f"The LED map has {self.led_sink.n_leds} lights and this cube has {self.model.n}.")
            self.leds = LedOutput(self.led_sink, watch=self.led_watch)
        if not dense:
            self.strips = strip_map_for(self.model)
            if self.strips.problem:
                print(f"[map] {self.strips.problem}")
            if self.strips.places:
                print(f"[map] {len(self.strips.places)} of {len(self.strips.names)} strips are where mapping mode put them")
            self._use_strips()
        self.map_buttons = MapButtons(self.ctx)
        self.scene = CubeScene(self.ctx, self.model)
        if self.scene.boards and type(self).boards:
            self.scene.boards.spot = type(self).boards
        self.hud = HudOverlay(self.ctx)

        # Audio source + visual selection: VU meter when audio is loaded, else
        # the Phase 0 placeholder pattern.
        # F1 control surface: state + mapping + (optional) MIDI + virtual panel.
        self.controls = ControlState()
        self.control_map = ControlMap()
        self.vparams = VisualParams()
        self.aparams = None
        self.f1 = VirtualF1(self.ctx)
        self.show_controls = False
        self.midi = MidiInput(self.controls)
        self.midi.start()
        self.f1_usb = F1Usb(self.controls)
        self.f1_usb.start()

        self.mix_panel = None
        self._mix_pressed = False
        self.audio: AudioSource | None = None
        choice = type(self).visual_choice
        self._last_focus = 0
        self._last_feedback = -1.
        self._f1_snapshot = None
        self._last_error = None
        self._knob_engaged = [False] * len(self.controls.knobs)  # soft-takeover per knob
        self._knob_ref = list(self.controls.knobs)
        if type(self).audio_file is not None:
            feed = type(self).audio_file
            if isinstance(feed, DeckMix):
                from .render.mixer import MixPanel

                self.mix_panel = MixPanel(self.ctx, feed)
                self.audio = MixSource(feed, mute=type(self).mute)
            else:
                self.audio = AudioSource(feed, mute=type(self).mute, loop=type(self).loop)
            self.aparams = self.audio.processor.p
            if choice == "vu":
                self.visual, self.visual_name = VuMeter(self.model), "vu"
            else:  # auto / spectrum -> 4-deck preset mixer
                deck_presets = list(presets.PRESET_ORDER)[:4]
                if type(self).preset in presets.PRESET_ORDER:
                    deck_presets[0] = type(self).preset  # --preset seeds deck 1
                self.visual = DeckMixer(
                    self.model, n_buckets=self.audio.analyzer.n_buckets,
                    vparams=self.vparams, deck_presets=deck_presets,
                )
                if Path(type(self).preset).is_absolute():
                    path = Path(type(self).preset)
                    self.visual.load_code(0,path.read_text(encoding="utf-8"),path.stem)
                self.controls.p = self.visual.preset_index[0]
                self.controls.p_mod = len(presets.PRESET_ORDER)
                self.visual_name = "mixer"
            self.audio.start()
        else:
            self.visual, self.visual_name = PlaceholderVisual(), "placeholder"

        # Autonomous show (--set): a director that performs a whole night by
        # crossfading the mixer decks. Suspended while the F1 panel is open so
        # the operator can take over, then resumes from its frozen clock.
        self.show = None
        self._show_time = 0.0
        self._show_act = ""
        if type(self).show_name and isinstance(self.visual, DeckMixer):
            try:
                self.show = build_show(self.visual, type(self).show_name, type(self).show_minutes)
                print(f"Show: {type(self).show_name!r} — {len(self.show.acts)} acts over "
                      f"{type(self).show_minutes:g} min (press C to open the F1 panel and take over)")
            except ValueError as exc:
                print(f"[show] {exc}")

        self.recorder = SessionRecorder(
            self.audio, loop=type(self).loop, fps=type(self).record_fps, outdir=type(self).record_dir
        )

        fovy = 45.0
        radius = self.cfg.half * math.sqrt(3.0)
        fit = radius / math.sin(math.radians(fovy / 2.0)) * 1.15
        self.orbit = OrbitCamera(
            distance=fit, fovy_deg=fovy, azimuth_deg=25, elevation_deg=2,
            min_distance=self.cfg.half, max_distance=self.cfg.side_m * 8.0
        )
        self.fly = FlyCamera(fovy_deg=fovy)
        self.fly.set_from_orbit(self.orbit)
        self.mode = "fly"  # WASD by default
        # Never grab the cursor on launch — drag-to-look is the default in fly
        # mode. Free-look (cursor capture) is opt-in via the M key.
        self._mouse_capture = False
        self._apply_mouse_capture()

        w, h = self.wnd.buffer_size
        self._set_aspect(w, h)

        self._left = getattr(getattr(self.wnd, "mouse", None), "left", 1)
        self._mouse = (0.0, 0.0)
        self._buttons: set[int] = set()
        self._keys_down: set = set()
        self._shift = False
        self._ctrl = False
        self._pattern_time = 0.0
        self.paused = False
        self.show_help = True
        self._title_accum = 0.0
        self._hud_accum = 0.0
        if self.dj_link_udp:
            self.link = DirectLinkMonitor(
                bind_address=self.dj_link_bind, announce=self.dj_link_announce
            )
        elif self.dj_link_port:
            self.link = LinkMonitor(self.dj_link_port)
        else:
            self.link = None
        self.link_hud = HudOverlay(self.ctx) if self.link or self.dj_link_demo else None
        self._link_refresh = 0.0
        self._link_snapshot = None
        self._zoomed = self.initial_zoom
        self.decks_big = bool(self.initial_zoom)  # waveforms and tags, or one line for each deck
        self._link_drawn = None
        self._link_mapped = frozenset()  # decks whose song has a look of its own
        self._mapped = {}
        self._wave_pressed = False
        self.profiles = Profiles(self.profiles_folder, self.profile)
        for problem in (self.profiles.problem, *self.profiles.current.problems):
            if problem:
                print(f"[profile] {problem}")
        print(f"[profile] {self.profiles.current.name}")
        self._controls_from = None
        self._use_profile_controls()
        self.songs = None
        if self.song_programs or self.genre_looks:
            self.songs = SongPrograms(self.song_programs, tolerance=self.match_tolerance)
            for problem in self.songs.problems:
                print(f"[songs] skipped {problem}")
            if self.song_programs:
                print(f"[songs] {len(self.songs.programs)} programs ready")
        self._last_recalled_track = None
        self._auto_track = None  # the last track a program was picked for
        self._song_look = None  # (deck, program) picked for a song by name
        self._auto_look = None  # (deck, program) last picked for any song or genre
        self._auto_pick = None  # (track, look) last taken from a profile's order
        self._nameless_at = None  # when a song without any details came on
        self._joined = None
        self._library = self.songs if self.song_programs else None  # what F searches
        if isinstance(self.visual, DeckMixer):
            self._song_library()  # now, as reading 300 files mid-show would freeze the lights
        self._search = None  # what's been typed while the song search is open
        self._search_at = 0
        self._search_skip = False
        self.search_hud = HudOverlay(self.ctx, font_size=24)
        self.profile_panel = ProfilePanel(self.ctx, self.profiles, self._song_library, self._playing, self._try_look)
        self.menu = Menu(self.ctx, self._menu_rows, self._menu_do)
        self._picture = self.model.colors.copy(), 0.0  # the master's latest: the lights, and when
        self._link_now = Snapshot(status="Connecting to Pro DJ Link")
        self._strip_shown = None
        self._notice = ("", 0.0)  # (text, when to take it down)
        self._browse_at = float("-inf")

        if type(self).map_strips:
            self._toggle_mapping()
        self._draw_hud()
        print(f"Cube Dance — visual: {self.visual_name}")
        print("\n".join(_status_lines(self.mode, self.paused, self._audio_line(), self._mouse_capture)))
        print("Click Menu for the rest. H shows it if it's hidden.")
        print(f"Cube model: {self.model.n} LED pixels "
              f"({int(self.model.edge_mask.sum())} edge, {int(self.model.corner_mask.sum())} corner)")

        if type(self).record_auto:
            self._toggle_recording()
        # What only some shows need, or the first of them would stop the lights while it loads
        import scipy.spatial  # noqa: F401

        from . import songkit  # noqa: F401

        self._master = threading.Thread(target=self._keep_time, name="cube-master", daemon=True)
        self._beat_at = time.perf_counter()
        self._master.start()
        if os.environ.get("CUBE_DANCE_RESTARTS"):  # only when something will start it again
            threading.Thread(target=self._watch_master, name="cube-watch", daemon=True).start()
        if self.link is not None and isinstance(self.visual, DeckMixer):
            threading.Thread(target=self._get_ready, name="cube-ready", daemon=True).start()
        # The library is a million small things that never go away. Looking through them again
        # and again to free memory stops everything for a moment, so leave them out of it.
        gc.collect()
        gc.freeze()

    # --- Helpers -------------------------------------------------------------
    def _set_aspect(self, w: int, h: int) -> None:
        a = w / max(h, 1)
        self.orbit.aspect = a
        self.fly.aspect = a

    def _cam(self):
        return self.orbit if self.mode == "orbit" else self.fly

    def _alert(self) -> str | None:
        """Why the cube is dark, shown even when the help is hidden."""
        if self.audio is None:
            return None
        if self.controls.buttons.get("CAPTURE"):
            return "BLACKOUT   0 brings the lights back"
        feed = self.audio.audio
        if (self.mix_panel is None and getattr(self.audio, "_is_live", False)
                and feed.active and not feed.error and not self.audio.sound_live):
            return f"NO SOUND, or too quiet, from {feed.name[:40]}   check cable, --input-device, microphone permission"
        return None

    def _audio_line(self) -> str | None:
        if self.audio is None:
            return None
        tag = self.visual_name
        if isinstance(self.visual, DeckMixer):
            f = int(self.controls.focus_deck) % self.visual.n_decks
            tag = f"mixer · deck {f + 1}:{self.visual.preset_name[f]}"
        if self.show is not None:
            steer = "  (F1: you steer)" if self.show_controls else ""
            tag = f"♪ DUSTLIGHT · {self._show_act or self.show.act_at(self._show_time).name}{steer}"
        if self.mix_panel:
            mix = self.mix_panel.mix
            if mix.error:
                return f"Audio output error  {mix.error[:80]}"
            state = "Muted" if self.audio.mute else "Stereo" if mix.active else "Opening output"
            return f"{state} mix   · {tag}"
        if getattr(self.audio, "_is_live", False):
            feed = self.audio.audio
            if feed.error:
                return f"● RETRYING INPUT   {feed.error[:74]}"
            if not feed.active:
                return f"● OPENING AUDIO   · {tag}"
            if feed.overflows:
                tag = f"{feed.overflows} input overflows · {tag}"
            return f"● LIVE   {_fmt_time(self.audio.position)}   · {feed.name[:40]} · {tag}"
        if self.audio.error:
            return f"RETRYING OUTPUT   {self.audio.error[:72]}"
        state = "PLAYING" if self.audio.playing else "PAUSED"
        return (
            f"{_fmt_time(self.audio.position)} / {_fmt_time(self.audio.duration)}  [{state}]  · {tag}"
        )

    def _rec_line(self) -> str | None:
        if not self.recorder.is_recording:
            return None
        return f"● REC  {_fmt_time(self.recorder.elapsed)}   (V to stop)"

    def _refresh_hud(self) -> None:
        """Have the window redraw its text. Any thread may ask."""
        self._hud_stale = True

    def _draw_hud(self) -> None:
        rec = self._rec_line()
        if self.show_help and not self.clean:
            lines = _status_lines(self.mode, self.paused, self._audio_line(), self._mouse_capture)
            if self.show_controls:
                lines = lines[:1]  # there's no flying while the panel is up, and it needs the room
        else:
            lines = []  # help hidden, but still surface the REC indicator
        troubles = self._troubles
        stuck = f"● TROUBLE WITH THE {next(iter(troubles)).upper()}   {next(iter(troubles.values()))[:60]}" if troubles else None
        leds = f"● LEDS NOT SENDING   {self.leds.error[:60]}" if self.leds is not None and self.leds.error else None
        if self.mapper is not None:
            lines = self.mapper.lines()
            if self.leds is None:
                lines.insert(1, "NO CUBE CONNECTED, so nothing lights up on it. Start with --sacn.")
        notice = self._notice[0] if time.monotonic() < self._notice[1] else None
        lines = [line for line in (stuck, leds, self._alert(), rec, notice) if line] + lines
        if self._search is not None:
            self.search_hud.set_text([line for line in (stuck, leds, self._alert(), rec) if line] + self._search_lines())
        self._hud_on = bool(lines)
        self.hud.set_text(lines)

    def _toggle_recording(self) -> None:
        if self.recorder.is_recording:
            path = self.recorder.stop()
            if path:
                print(f"[rec] saved {path}")
            elif self.recorder.error:
                print(f"[rec] error: {self.recorder.error}")
        else:
            w, h = self.wnd.fbo.size
            self.recorder.start(w, h)
            if self.recorder.error:
                print(f"[rec] could not start: {self.recorder.error}")
            else:
                print(f"[rec] recording -> {self.recorder._final}")
        self._refresh_hud()

    def _apply_mouse_capture(self) -> None:
        """Capture (hide/lock) the cursor only when the user opted into free-look
        (M) AND is fly-looking with no panel up. Off otherwise, so the app never
        steals the mouse — you keep a normal cursor and drag to look around."""
        want = self._mouse_capture and self.mode == "fly" and not self.show_controls
        try:
            self.wnd.mouse_exclusivity = bool(want)
        except Exception:
            pass

    def _toggle_mouse_capture(self) -> None:
        self._mouse_capture = not self._mouse_capture
        self._apply_mouse_capture()
        self._refresh_hud()

    def _toggle_mode(self) -> None:
        if self.mode == "orbit":
            self.fly.set_from_orbit(self.orbit)
            self.mode = "fly"
        else:
            self.orbit.set_from_eye_forward(self.fly.position, self.fly.forward())
            self.mode = "orbit"
        self._apply_mouse_capture()
        self._refresh_hud()

    def _reset_pickup(self) -> None:
        """Disengage all knobs (soft takeover): they must cross the new deck's values."""
        self._knob_engaged = [False] * len(self.controls.knobs)
        self._knob_ref = list(self.controls.knobs)

    def _apply_perf_controls(self, features, dt: float = 0.0) -> None:
        """Route the F1 surface to the mixer: deck volumes, the selected deck's
        preset (encoder) + knob params, and pad triggers (quantised on QUANT)."""
        mx = self.visual
        if not isinstance(mx, DeckMixer):
            return
        c = self.controls
        order = list(presets.PRESET_ORDER)
        n = len(order)
        c.p_mod = n  # encoder wraps modulo the preset count (clean wrap in both directions)
        self._fade_channels(dt)
        mx.volumes = list(c.faders)
        focus = int(c.focus_deck) % mx.n_decks

        changed_focus = focus != self._last_focus
        if changed_focus:
            c.p = mx.preset_index[focus]  # display tracks the selected deck
            self._last_focus = focus
            self.f1.mark_dirty()
        target = c.p % n
        if target != c.p:
            c.p = target  # keep the 7-seg display in [0, n-1]
        preset_changed = target != mx.preset_index[focus]
        if preset_changed:
            mx.set_deck_preset(focus, order[target])
            self.f1.mark_dirty()
            print(f"[deck {focus + 1}] {order[target]}")
        # Soft takeover (pickup): switching decks must NOT snap a deck's params to the
        # knob positions (a real F1's knobs can't move). Each deck holds its own values;
        # a knob re-engages only once it crosses the deck's stored value, then drives it.
        if changed_focus or preset_changed or c.knobs_found:
            c.knobs_found = False
            self._reset_pickup()

        browse = bool(c.buttons.get("BROWSE"))  # BROWSE press -> reset deck knobs to preset defaults
        if browse:
            mx.reset_knobs(focus)
            print(f"[deck {focus + 1}] knobs back to normal")
            self._reset_pickup()
            self.f1.mark_dirty()
            now = time.monotonic()
            if now - self._browse_at < 0.6:  # twice: the whole look goes back to the song's own
                self._browse_at = float("-inf")
                self._back_to_song()
            else:
                self._browse_at = now
        c.buttons["BROWSE"] = False

        targets = mx.knob_vals(focus)
        for i in range(min(len(c.knobs), len(mx.knob_labels(focus)))):
            cur, tgt = c.knobs[i], targets[i]
            if not self._knob_engaged[i]:  # engage when the knob reaches/crosses the value
                moved = abs(cur - self._knob_ref[i]) > 1e-3
                crossed = (self._knob_ref[i] - tgt) * (cur - tgt) <= 0.0
                if abs(cur - tgt) <= 0.02 or (moved and crossed):
                    self._knob_engaged[i] = True
                    self.f1.mark_dirty()
            if self._knob_engaged[i]:
                mx.set_knob(focus, i, cur)

        c.dispatch(mx.surface)

    def _take_channels(self, deck: int) -> None:
        """Turn the other channels down, so the look autopilot has just picked is all there is, and point the knobs at it."""
        if not (self.autopilot and self.clear_channels):
            return
        c = self.controls
        if c.faders[deck] <= 0.005:
            c.faders[deck] = 0.85  # or there would be nothing to see
        self._fading = {i: c.faders[i] for i in range(self.visual.n_decks) if i != deck and c.faders[i] > 0}
        c.focus_deck = deck
        self.f1.mark_dirty()

    def _fade_channels(self, dt: float) -> None:
        """Turn channels down over a second. A fader that somebody moves is theirs."""
        if not self._fading:
            return
        faders = self.controls.faders
        self._fading = {i: v for i, v in self._fading.items() if abs(faders[i] - v) < 1e-6}
        for i, v in list(self._fading.items()):
            faders[i] = self._fading[i] = max(0.0, v - dt)
            if not faders[i]:
                del self._fading[i]
        self.f1.mark_dirty()

    def _toggle_autopilot(self) -> None:
        self.autopilot = not self.autopilot
        if self.autopilot:  # start with the song that's on
            self._last_recalled_track = self._auto_track = None
        else:
            self._fading = {}
        self._say("Autopilot on: each song gets its own look, on channel 1" if self.autopilot else "Autopilot off: pick the looks yourself")

    def _bump_focus_preset(self) -> None:
        """Keyboard `N`: advance the selected deck's preset (same as the encoder)."""
        if isinstance(self.visual, DeckMixer):
            self.controls.p = (self.controls.p + 1) % len(presets.PRESET_ORDER)
            self.f1.mark_dirty()

    def _toggle_controls(self) -> None:
        if self.show_controls:
            self.f1.on_release(self.controls)
            self.controls.colour_page = False
        self.show_controls = not self.show_controls
        if self.show_controls:
            self.f1.mark_dirty()
        self._apply_mouse_capture()  # release while the panel is up; restore after
        self._refresh_hud()

    # --- Render loop ---------------------------------------------------------
    def _keep_time(self) -> None:
        """The master: hears the music, picks the look, draws the lights and hands them to the cube.

        It keeps its own time. The window only shows the latest picture, so a slow, hidden or
        frozen window can't hold up the lights.
        """
        sys.setswitchinterval(0.0005)  # Python makes threads wait 5 ms for each other, ten times for one picture
        last = time.perf_counter()
        due = last
        while not self._stop.is_set():
            now = time.perf_counter()
            try:
                with self._lock:
                    self._safely("lights", self._step, now - last)
            except Exception:  # even saying so failed: a full disk, a closed terminal
                pass
            last = self._beat_at = now
            due = max(due + 1 / MASTER_FPS, time.perf_counter())
            self._stop.wait(max(0.0, due - time.perf_counter()))

    def _safely(self, part: str, work, *args, otherwise=None):
        """Do one part of the show. If it fails, say so (now and then) and carry on with the rest."""
        try:
            result = work(*args)
        except Exception as exc:
            now = time.monotonic()
            self._troubles = {**self._troubles, part: str(exc) or type(exc).__name__}
            if now - self._told.get(part, float("-inf")) > 10:
                self._told = {**self._told, part: now}
                print(f"[{part}] went wrong, carrying on:\n{traceback.format_exc()}")
            return otherwise
        if part in self._troubles:
            self._troubles = {k: v for k, v in self._troubles.items() if k != part}
        return result

    def _watch_master(self) -> None:
        """If the lights hang for good, end the program so ``start-the-night.command`` starts it afresh."""
        while not self._stop.wait(0.5):
            if time.perf_counter() - self._beat_at > HANG:
                print(f"[lights] stuck for {HANG:g} seconds: starting again", flush=True)
                faulthandler.dump_traceback()  # where it got stuck
                os._exit(70)

    def _hear(self, frame_time: float):
        self.audio.update(frame_time)
        return self.audio.visual_frame(
            frame_time, forecast=getattr(self.link, "active_lookahead", None),
            track=getattr(self.link, "active_track", None),
            tempo=getattr(self.link, "active_tempo", None),
        )

    def _step(self, frame_time: float) -> None:
        """One picture for the lights. Nothing here may touch the window or its graphics."""
        # Buttons -> global flags; then route faders/encoder/knobs/pads to the mixer.
        if self.audio is not None:
            self.control_map.apply(self.controls, self.vparams)
            t, features = self._safely("sound", self._hear, frame_time) or (self._picture[1] + frame_time, Features())
            self._safely("controls", self._apply_perf_controls, features, frame_time)
        else:
            if not self.paused:
                self._pattern_time += frame_time
            t = self._pattern_time
            features = Features()
        # Autonomous show drives the mixer (deck presets/volumes/intensity). It
        # is suspended while the F1 panel is up, so opening the panel hands the
        # night to the operator; the clock freezes and resumes when it closes.
        if self.show is not None and not self.show_controls:
            if not self.paused:
                self._show_time += frame_time
            act = self.show.apply(self._show_time)
            if act.name != self._show_act:
                self._show_act = act.name
                print(f"[show] {act.clock:>7}  {act.name} — {act.note}")
                self._refresh_hud()
        self._safely("look", self.visual.update, self.model, t, features)
        if self.mapper is not None:  # the look runs on unseen, ready to come back
            now = time.monotonic()
            if self.leds is not None:
                self.leds.show(self.mapper.wire(now), raw=True)
            self._picture = self.mapper.picture(now), t
        else:
            if self.leds is not None:
                self.leds.show(self.model.colors)
            self._picture = self.model.colors.copy(), t  # the window shows this whenever it's ready
        self._safely("panels", self._after_picture, frame_time)
        if self.link or self.dj_link_demo:
            if self.link:
                # Reading the decks also fetches their songs, so it can't wait for the window
                self._link_now = self._safely("decks", self.link.current, self._zoomed, otherwise=self._link_now)
            # LINK can change between audio callbacks. Reconsider the
            # latest on-air deck when the next audio block is analysed.
            if self.audio is not None and self.audio.accept_deck_updates:
                self._safely("song", self._maybe_recall_track_controls)

    def _after_picture(self, frame_time: float) -> None:
        """Light the controllers' pads, and note any look that broke."""
        if isinstance(self.visual, DeckMixer):
            now = time.monotonic()
            if now-self._last_feedback >= .05 and (self.show_controls or self.midi.active or self.f1_usb.active):
                self._last_feedback = now
                cells = self.visual.surface.cells()
                self.midi.display(cells)
                self.f1_usb.display(cells)
                if self.show_controls:
                    c = self.controls
                    snapshot = (cells,c.focus_deck,c.p,c.colour_page,tuple(c.knobs),tuple(c.faders),
                                tuple(c.buttons.values()),tuple(self.visual.preset_name))
                    if snapshot != self._f1_snapshot:
                        self._f1_snapshot = snapshot
                        self.f1.cells = cells
                        self.f1.mark_dirty()
            for i, error in enumerate(self.visual.errors):
                if error:
                    print(error)
                    self._last_error = error
                    self.visual.errors[i] = ""  # reported once; the next failure is a new one
                    if self._song_look and self._song_look[0] == i:
                        self._song_look = None
                        self._auto_look = (i, self.visual.preset_name[i])
                    if i == self.controls.focus_deck:
                        self.controls.p = self.visual.preset_index[i]
                        self._reset_pickup()
        else:
            self._decay_pad_glow(frame_time)

    def on_render(self, render_time: float, frame_time: float) -> None:
        """Draw the window. An error here costs one picture on this screen, not the show."""
        # Never faster than the lights: a hidden window isn't held to the screen's rate, and
        # one that runs flat out takes the time the lights need.
        spare = self._draw_at + 1 / (MASTER_FPS + 1) - time.perf_counter()
        if 0 < spare < 0.1:
            time.sleep(spare)
        self._draw_at = time.perf_counter()
        self._safely("window", self._draw, render_time, frame_time)

    def _draw(self, render_time: float, frame_time: float) -> None:
        if self.mode == "fly" and not self.show_controls:  # frozen while controls are up
            self._fly_step(frame_time)

        if self._record_next:
            self._record_next = False
            self._toggle_recording()
        if self._quit_next:
            self._quit_next = False
            self.wnd.close()
        colors, t = self._picture
        self.scene.update_colors(colors)
        if self.scene.boards:
            self.scene.boards.update(colors, frame_time, dark=self.audio is not None and self.vparams.blackout)

        self.ctx.clear(0.02, 0.02, 0.03)
        cam = self._cam()
        w, h = self.wnd.buffer_size
        size = 0.55 if self.profile_panel.open else 1.0  # small enough to see all of it beside the pop-up
        ps = CubeScene.proj_scale(h * size, cam.fovy_deg)
        if self.profile_panel.open:
            left = self.profile_panel.width(w, h)
            self.ctx.viewport = (round(left + (w - left - w * size) / 2), round(h * (1 - size) / 2), round(w * size), round(h * size))
        self.scene.render(cam.view_bytes(), cam.proj_bytes(), ps, seconds=t, cube_only=self.mapper is not None)
        self.ctx.viewport = (0, 0, w, h)

        # The F1 panel is drawn BEFORE the recorder capture so it appears in the
        # video when shown; the HUD help/REC indicator is drawn AFTER (excluded).
        if self.show_controls:
            self._render_f1(w, h)

        if self.recorder.is_recording:
            n = self.recorder.frames_due(time.time())
            if n > 0:
                fb = self.wnd.fbo
                fw, fh = fb.size
                self.recorder.write_frame(fb.read(components=3), fw, fh, n)
                if self.recorder.error:
                    print(f"[rec] stopped: {self.recorder.error}")
                    self._refresh_hud()

        if self.mapper is not None:
            with self._lock:
                points = self.mapper.where()
            self.map_buttons.put(cam, points, w, h)
            self.map_buttons.render(cam, w, h)
            self.hud.render(w, h)
        elif self.profile_panel.open:
            self.profile_panel.render(w, h)
        elif self._search is not None:
            self.search_hud.render(w, h)
        else:
            beside = None
            if self._menu_up():
                self.menu.render(w, h)
                beside = 12 + self.menu.size()[0] + 8, 12
            if self._hud_on:
                self.hud.render(w, h, at=beside)
        if self.link_hud is not None:
            if self.link or self._zoomed or render_time >= self._link_refresh:
                self._link_refresh = render_time + 0.1
                snapshot = self._link_now if self.link else demo_snapshot(render_time, self._zoomed)
            else:
                snapshot = None
            if snapshot is not None:
                big = self.decks_big or any(d.hint for d in snapshot.decks)  # a deck that needs help says how
                if self.link:
                    self.link.draw_waves = big  # the strip doesn't show them, and drawing them slows the lights
                mapped = frozenset(d.number for d in snapshot.decks if self._is_mapped(d))
                if snapshot is not self._link_snapshot or big != self._link_drawn or mapped != self._link_mapped:
                    shown = None if big else strip_text(snapshot, mapped)
                    if big or shown != self._strip_shown:  # the clock moves once a second, the decks 30 times
                        self.link_hud.set_image((draw_panel if big else draw_strip)(snapshot, mapped))
                    self._link_snapshot, self._link_drawn, self._link_mapped = snapshot, big, mapped
                    self._strip_shown = shown
            if not self.clean and self.mapper is None:
                self.link_hud.render(w, h, bottom=True)

        if self.mix_panel and not self.show_controls and not self.clean and self.mapper is None:
            self.mix_panel.render(render_time, w, h)

        self._title_accum += frame_time
        if self._title_accum >= 0.5:
            self._title_accum = 0.0
            fps = 1.0 / frame_time if frame_time > 0 else 0.0
            try:
                self.wnd.title = f"Cube Dance — {self.model.n} px — {self.mode} — {fps:0.0f} FPS"
            except Exception:
                pass

        # Refresh the HUD a few times a second so the audio position / REC timer tick.
        if self.audio is not None or self.recorder.is_recording or self.leds is not None:
            self._hud_accum += frame_time
            if self._hud_accum >= 0.25:
                self._hud_accum = 0.0
                self._refresh_hud()
        if self._hud_stale:
            self._hud_stale = False
            self._draw_hud()

    def _render_f1(self, w: int, h: int) -> None:
        mx = self.visual
        if isinstance(mx, DeckMixer):
            focus = int(self.controls.focus_deck) % mx.n_decks
            self.f1.render(w, h, self.controls, deck_labels=mx.preset_name, focus=focus,
                           knob_labels=mx.knob_labels(focus),
                           knob_targets=mx.knob_vals(focus), knob_engaged=self._knob_engaged)
        else:
            self.f1.render(w, h, self.controls)

    def _decay_pad_glow(self, dt: float) -> None:
        """Fade the on-screen pad glow after a hit."""
        c = self.controls
        glow = c.pad_glow
        if not any(g > 0.01 for g in glow):
            return
        k = math.exp(-dt / 0.25) if dt > 0 else 1.0
        c.pad_glow = [g * k for g in glow]
        if self.show_controls:
            self.f1.mark_dirty()

    def _fly_step(self, dt: float) -> None:
        keys = self.wnd.keys
        d = self._keys_down

        def held(*ks) -> bool:
            return any(k in d for k in ks)

        fwd = (1.0 if held(keys.W) else 0.0) - (1.0 if held(keys.S) else 0.0)
        strafe = (1.0 if held(keys.D) else 0.0) - (1.0 if held(keys.A) else 0.0)
        up = (1.0 if held(keys.SPACE, keys.E) else 0.0) - (1.0 if (held(keys.Q) or self._ctrl) else 0.0)
        if fwd or strafe or up:
            self.fly.move(dt, fwd, strafe, up, speed_mult=3.0 if self._shift else 1.0)

    def on_resize(self, width: int, height: int) -> None:
        self._set_aspect(width, height)

    # --- The menu --------------------------------------------------------------
    def _menu_up(self) -> bool:
        return (self.menu is not None and self.mapper is None and self.show_help and not self.clean
                and not self.profile_panel.open and self._search is None)

    def _menu_rows(self) -> list:
        """What there is to click, leaving out what this session can't do."""
        mixing, heard = isinstance(self.visual, DeckMixer), self.audio is not None
        rows: list = []
        if mixing:
            rows += ["Look", ("autopilot", "Autopilot", "O", self.autopilot)]
            if self.autopilot:
                rows.append(("clear", "Turn others down", "", self.clear_channels, True))
            rows += [("find", "Find a song's look", "F", None), ("back", "This song's look", "G", None),
                     ("next", "Next look", "N", None), ("profiles", "Profiles and genres", "L", None),
                     ("controls", "Knobs and pads", "C", self.show_controls)]
        rows += ["View", ("orbit", "Orbit the cube", "Tab", self.mode == "orbit"), ("reset", "Reset the view", "R", None)]
        if self.mode == "fly":
            rows.append(("free", "Mouse look", "M", self._mouse_capture))
        if self.link_hud is not None:
            rows.append(("decks", "Big decks", "I", self.decks_big))
        rows += [("clean", "Hide everything", "U", None), "Show"]
        if self._can_pause():
            rows += [("play", "Play", "K", self.audio.playing), ("restart", "Start again", "J", None)]
        elif not heard:
            rows.append(("pause", "Pause the pattern", "P", self.paused))
        if heard:
            rows.append(("dark", "Blackout", "0", bool(self.controls.buttons.get("CAPTURE"))))
        if self.strips is not None:
            rows.append(("map", "Map the strips", "Y", None))
        rows.append(("record", "Record a video", "V", self.recorder.is_recording))
        sure = time.monotonic() - self._quit_at < 4
        rows.append(("quit", "Click again to quit" if sure else "Quit", "Esc twice", None))
        return rows

    def _can_pause(self) -> bool:
        return self.audio is not None and bool(self.mix_panel or not getattr(self.audio, "_is_live", False))

    def _menu_do(self, name: str) -> None:
        """The same as the key beside it."""
        keys = self.wnd.keys
        if name == "clear":
            self.clear_channels = not self.clear_channels
            if not self.clear_channels:
                self._fading = {}
        elif name == "record":
            self._record_next = True
        elif name == "quit":
            if time.monotonic() - self._quit_at < 4:
                self._quit_next = True
            self._quit_at = time.monotonic()
        else:
            key = {"autopilot": keys.O, "find": keys.F, "back": keys.G, "next": keys.N, "profiles": keys.L, "controls": keys.C, "orbit": keys.TAB,
                   "reset": keys.R, "free": keys.M, "decks": keys.I, "clean": keys.U, "play": keys.K, "restart": keys.J,
                   "pause": keys.P, "map": keys.Y, "dark": keys.NUMBER_0}[name]
            self._key(key, keys.ACTION_PRESS, keys)
            self._keys_down.discard(key)
            self._search_skip = self.profile_panel.skip = False  # nothing was typed to open them
        if name in ("find", "profiles", "clean", "free", "map"):
            self.menu.open = False
        if name == "clean":
            self._notice = ("Press U to bring the menu back", time.monotonic() + 4)

    # --- Mapping mode: where each real strip is ----------------------------------
    def _use_strips(self) -> None:
        if self.leds is not None:
            self.leds.order = self.strips.order()

    def _toggle_mapping(self) -> None:
        self._map_press = None
        self._buttons.clear()
        self._keys_down.clear()
        if self.mapper is not None:
            self.mapper = None
            if self._map_from == "fly" and self.mode == "orbit":
                self.mode = "fly"  # where they were flying before
            self._refresh_hud()
            return
        if self.show_controls:
            self._toggle_controls()
        self.clean, self._map_from = False, self.mode
        self._mouse_capture, self.mode = False, "orbit"  # turning the cube round needs a free mouse
        self._apply_mouse_capture()
        self.orbit.reset()
        self.orbit.elevation_deg = 15.
        self.mapper = Mapper(self.model, self.strips)
        self._refresh_hud()

    def _map_do(self, name: str, place: str | None = None) -> None:
        """One of the buttons, or a click on the cube. Saved at once, so nothing is lost if it stops."""
        m = self.mapper
        changed = m.click(place) if name == "click" else getattr(m, name)()
        m.hover = None
        if changed:
            self._use_strips()
            try:
                self.strips.save()
            except OSError as exc:
                m.note = f"NOT SAVED: {exc}"
        self._refresh_hud()

    def _map_key(self, key, keys) -> None:
        name = {keys.ENTER: "next", keys.RIGHT: "next", keys.LEFT: "back", keys.F: "flip",
                keys.BACKSPACE: "cancel", keys.DELETE: "cancel"}.get(key)
        if name:
            self._map_do(name)
        elif key == keys.Y:
            self._toggle_mapping()
        elif key == keys.R:
            self.orbit.reset()
            self.fly.set_from_orbit(self.orbit)
        elif key == keys.TAB:
            self._toggle_mode()
        elif self.mode == "fly":
            self._keys_down.add(key)

    def _map_place(self, x: int, y: int) -> str | None:
        return self.mapper.place_at(*ray(self._cam(), x, y, self.wnd.size))

    # --- Input ---------------------------------------------------------------
    def on_key_event(self, key, action, modifiers) -> None:
        keys = self.wnd.keys
        self._shift = bool(getattr(modifiers, "shift", False))
        self._ctrl = bool(getattr(modifiers, "ctrl", False))
        if action == keys.ACTION_PRESS and not self.profile_panel.open and self._search is None:
            if key == keys.ESCAPE:  # leaving full screen takes a moment, so the lights don't wait for it
                self._escape()
                return
            if key == keys.V:
                self._record_next = True
                return
        with self._lock:
            self._safely("window", self._key, key, action, keys)

    def _escape(self) -> None:
        now = time.monotonic()
        if self.mapper is not None:
            with self._lock:
                self._toggle_mapping()
            return
        if self.menu is not None and self.menu.open and self._menu_up():
            self.menu.open = False
            return
        if leave_full_screen(self.wnd):
            return
        if now - self._esc_at < 2:
            self.wnd.close()
        else:
            lights = " and turn the lights off" if self.leds is not None else ""
            self._notice = (f"Press Esc again to quit{lights}", now + 2)
            self._refresh_hud()
        self._esc_at = now

    def _key(self, key, action, keys) -> None:
        if self.profile_panel.open:
            if action != keys.ACTION_RELEASE:
                self.profile_panel.key(key, keys)
            elif key == keys.L:
                self.profile_panel.skip = False
        elif self._search is not None and action == keys.ACTION_PRESS:
            self._search_key(key)
        elif self.mapper is not None and action == keys.ACTION_PRESS:
            self._map_key(key, keys)
        elif action == keys.ACTION_PRESS:
            self._keys_down.add(key)
            if key == keys.NUMBER_0 and self.audio is not None:
                self.controls.toggle("CAPTURE")
                self.f1.mark_dirty()
                self._refresh_hud()
            elif key == keys.TAB:
                self._toggle_mode()
            elif key == keys.M:
                self._toggle_mouse_capture()
            elif key == keys.U:
                self.clean = not self.clean
                if self.clean and self.show_controls:
                    self._toggle_controls()
                self._refresh_hud()
            elif key == keys.H:
                self.clean, self.show_help = False, self.clean or not self.show_help
                self._refresh_hud()
            elif key == keys.R:
                self.orbit.reset()
                self.fly.set_from_orbit(self.orbit)
            elif key == keys.C:
                self._toggle_controls()
            elif key == keys.N and self.audio is not None:
                self._bump_focus_preset()
            elif key == keys.F and isinstance(self.visual, DeckMixer):
                self._open_search()
            elif key == keys.O and isinstance(self.visual, DeckMixer):
                self._toggle_autopilot()
            elif key == keys.L and isinstance(self.visual, DeckMixer):
                self._keys_down.clear()
                self.profile_panel.toggle()
            elif key == keys.Y and self.strips is not None:
                self._toggle_mapping()
            elif key == keys.I:
                self.decks_big = not self.decks_big
            elif key == keys.G and isinstance(self.visual, DeckMixer):
                self._back_to_song()
            elif key == keys.B and self.link is not None:
                self._bind_active_track_controls(as_genre=self._shift)
            elif key == keys.K and self._can_pause():  # a live feed can't
                self.audio.toggle()
                self._refresh_hud()
            elif key == keys.J and self.audio is not None:
                self.audio.restart()
                self._refresh_hud()
            elif key == keys.P and self.audio is None:
                self.paused = not self.paused
                self._refresh_hud()
        elif action == keys.ACTION_RELEASE:
            self._keys_down.discard(key)
            if key == keys.F:
                self._search_skip = False

    @_shared
    def on_unicode_char_entered(self, char: str) -> None:
        if self.profile_panel.open:
            self.profile_panel.type(char)
            return
        if self._search is None:
            return
        if self._search_skip:  # the key that opened the search
            self._search_skip = False
            if char.lower() == "f":
                return
        if char.isprintable() and len(self._search) < 40:
            self._search += char
            self._search_at = 0
            self._refresh_hud()

    def on_close(self) -> None:
        self._stop.set()
        if self._master is not None:
            self._master.join(5.0)
        if self.leds is not None:
            self.leds.close()
        if self.link is not None:
            self.link.close()
        if self.recorder.is_recording:
            path = self.recorder.stop()
            if path:
                print(f"[rec] saved {path}")
        if self.audio is not None:
            self.audio.close()
        self.midi.close()
        self.f1_usb.close()

    @_shared
    def on_mouse_press_event(self, x: int, y: int, button: int) -> None:
        if getattr(self, "mapper", None) is not None:
            if button == self._left:
                name = self.map_buttons.press(x, y, self.wnd.size, self.wnd.buffer_size)
                if name is not None:
                    if name:
                        self._map_do(name)
                    self._wave_pressed = True  # so dragging from here doesn't turn the cube
                    return
                self._map_press = x, y
            self._buttons.add(button)
            return
        panel = getattr(self, "profile_panel", None)
        if panel and panel.open and panel.press(x, y, self.wnd.size, self.wnd.buffer_size):
            return
        if button == self._left and getattr(self, "menu", None) and self._menu_up() and not self.wnd.mouse_exclusivity:
            if self.menu.press(x, y, self.wnd.size, self.wnd.buffer_size):
                self._wave_pressed = True  # so dragging from here doesn't turn the cube
                return
        if button == self._left and self.link_hud and not self.clean and self._link_snapshot and not self.wnd.mouse_exclusivity:
            point = self.link_hud.image_point(x, y, self.wnd.size, self.wnd.buffer_size, bottom=True)
            if point and not self._link_drawn:
                self.decks_big = self._wave_pressed = True
                return
            if point and point[1] < 36 and self.decks_big:  # its heading makes it small again
                self.decks_big, self._wave_pressed = False, True
                return
            deck = waveform_at(self._link_snapshot, *point) if point else None
            if deck is not None:
                self._zoomed = self._zoomed ^ {deck}
                self._link_refresh = 0
                self._wave_pressed = True
                return
        if (getattr(self, "mix_panel", None) and not self.show_controls and not self.clean and button == self._left
                and not self.wnd.mouse_exclusivity):
            point = self.mix_panel.hud.image_point(x, y, self.wnd.size, self.wnd.buffer_size, bottom=True)
            if point is not None:
                self.mix_panel.press(*point, shift=self._shift)
                self._mix_pressed = True
                return
        if self.show_controls and self.f1.contains(x, y):
            self.f1.on_press(x, y, self.controls)
            return
        self._buttons.add(button)

    @_shared
    def on_mouse_release_event(self, x: int, y: int, button: int) -> None:
        if self._wave_pressed and button == self._left:
            self._wave_pressed = False
            return
        if getattr(self, "mapper", None) is not None:
            self._buttons.discard(button)
            start, self._map_press = self._map_press, None
            if button == self._left and start and math.dist(start, (x, y)) < 6:
                self._map_do("click", self._map_place(x, y))
            return
        if getattr(self, "_mix_pressed", False) and button == self._left:
            self._mix_pressed = False
            self.mix_panel.release()
            return
        if self.show_controls:
            self.f1.on_release(self.controls)
            return
        self._buttons.discard(button)

    def on_mouse_position_event(self, x: int, y: int, dx: int, dy: int) -> None:
        self._mouse = (x, y)
        if getattr(self, "mapper", None) is not None:
            on_buttons = self.map_buttons.press(x, y, self.wnd.size, self.wnd.buffer_size) is not None
            self.mapper.hover = None if on_buttons else self._map_place(x, y)
            return
        if getattr(self, "menu", None) and self._menu_up():
            self.menu.move(x, y, self.wnd.size, self.wnd.buffer_size)
        if self.show_controls:
            return  # no fly-look while the controls panel is up
        if self.mode == "fly" and getattr(self.wnd, "mouse_exclusivity", False):
            self.fly.look(dx, dy)

    @_shared
    def on_mouse_drag_event(self, x: int, y: int, dx: int, dy: int) -> None:
        self._mouse = (x, y)
        if self._wave_pressed:
            return
        if getattr(self, "_map_press", None) and math.dist(self._map_press, (x, y)) < 6:
            return  # a click with an unsteady hand
        self._map_press = None
        if self._mix_pressed:
            w, h = self.wnd.buffer_size
            left, _, scale = self.mix_panel.hud._placement(w, h, 12, True)
            self.mix_panel.move((x * w / max(1, self.wnd.size[0]) - left) / scale)
            return
        if self.show_controls:
            self.f1.on_drag(x, y, self.controls)
            return
        if self.mode == "fly":
            self.fly.look(dx, dy)
            return
        non_left = any(b != self._left for b in self._buttons)
        if self._shift or non_left:
            self.orbit.pan(dx, dy)
        else:
            self.orbit.rotate(dx, dy)

    @_shared
    def on_mouse_scroll_event(self, x_offset: float, y_offset: float) -> None:
        if self.profile_panel.open and self.profile_panel.scroll(*self._mouse, self.wnd.size, self.wnd.buffer_size, y_offset):
            return
        if self.show_controls:
            mx, my = self._mouse
            self.f1.on_scroll(mx, my, 1 if y_offset > 0 else -1, self.controls)
            return
        if self.mode == "fly":
            self.fly.move_speed = max(0.3, min(30.0, self.fly.move_speed * (1.1 ** y_offset)))
        else:
            self.orbit.zoom(y_offset)


    def _on_air_track(self):
        """The on-air deck as ``(track id, details for the control store)``, or ``None``."""
        if not isinstance(self.visual, DeckMixer) or not hasattr(self.link, "on_air_deck"):
            return None
        last = self._last_recalled_track
        info = self.link.on_air_deck(prefer=last[0] if last else None)
        if info is None:
            return None
        deck, bundle = info
        wf = (getattr(bundle, "detail", None) or getattr(bundle, "preview", None)) if bundle is not None else None
        known = deck.elapsed is not None and deck.remaining is not None
        details = dict(
            title="" if deck.title == "Unknown track" else deck.title,
            artist=deck.artist,
            genre=deck.info.genre if deck.info is not None else "",
            bpm=deck.bpm,
            duration_s=deck.elapsed + deck.remaining if known else None,
            waveform=wf,
        )
        return (deck.number, deck.source, deck.title, deck.artist, details["genre"]), details

    def _after_auto_load(self, deck: int) -> None:
        """Point the preset encoder at what was just loaded, or the next frame would undo it."""
        if deck == int(self.controls.focus_deck) % self.visual.n_decks:
            self.controls.p = self.visual.preset_index[deck]
            self._reset_pickup()
        self._auto_look = (deck, self.visual.preset_name[deck])
        self.f1.mark_dirty()

    # --- Picking a song's look by hand ----------------------------------------
    def _song_library(self) -> SongPrograms:
        """The songs to pick from by hand, whether or not they load by themselves."""
        if self._library is None:
            self._library = SongPrograms(SONGS if SONGS.is_dir() else None, tolerance=self.match_tolerance)
        return self._library

    def _say(self, text: str) -> None:
        print(f"[songs] {text}")
        self._notice = (text, time.monotonic() + 4)
        self._refresh_hud()

    def _open_search(self) -> None:
        self._keys_down.clear()  # or a held key would keep flying while you type
        self._search, self._search_at, self._search_skip = "", 0, True
        self._refresh_hud()

    def _found(self) -> list:
        own, everyone = self.profiles.current.programs, self._song_library()
        if not own.programs:
            return everyone.search(self._search)
        if self._joined is None or self._joined[0] is not own:
            self._joined = own, own.joined(everyone)
        return self._joined[1].search(self._search)

    def _search_lines(self) -> list[str]:
        found = self._found()
        deck = int(self.controls.focus_deck) % self.visual.n_decks
        down = "  (its fader is down)" if self.controls.faders[deck] <= 0.005 else ""
        lines = [f"FIND A SONG: {self._search}_"]
        lines += [f"{'>' if i == self._search_at else ' '} {s.title[:44]}{'  ·  ' + s.artist[:28] if s.artist else ''}"
                  for i, s in enumerate(found)] or ["  nothing like that"]
        return lines + [f"Enter  load on deck {deck + 1}{down}    Up/Down  choose    Esc  close"]

    def _search_key(self, key) -> None:
        keys = self.wnd.keys
        if key == keys.ESCAPE:
            self._search = None
        elif key == keys.BACKSPACE:
            self._search, self._search_at = self._search[:-1], 0
        elif key in (keys.UP, keys.DOWN):
            found = self._found()
            if found:
                self._search_at = (self._search_at + (1 if key == keys.DOWN else -1)) % len(found)
        elif key == keys.ENTER:
            found = self._found()
            if found:
                song = found[self._search_at]
                deck = int(self.controls.focus_deck) % self.visual.n_decks
                self._search = None
                if self._show_song_program(deck, song):
                    self._say(f"{song.title} on deck {deck + 1}")
                else:
                    self._say(f"{song.title} wouldn't load")
        self._refresh_hud()

    def _back_to_song(self) -> None:
        """Bring back the look for the song that's playing, after picking another by hand."""
        track = self._on_air_track()
        if track is None:
            self._say("No song information from the decks: press F to find it")
        elif not self._maybe_recall_track_controls(again=True):
            self._say(f"No look for {track[1]['title'] or 'this song'}: press F to pick one")
        else:
            self._say(f"Back to the look for {track[1]['title'] or 'this song'}")

    def _use_profile_controls(self) -> None:
        """Save looks with B in the profile's folder, unless a file was asked for."""
        folder = self.profiles.current.folder
        path = self.track_controls_path or (folder / "saved.json" if folder else None)
        if self._controls_from is None or self._controls_from[0] != path:
            try:
                store = TrackControlStore(path)
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                if self.track_controls_path:
                    raise
                print(f"[profile] couldn't read {path}: {exc}")
                store = TrackControlStore()  # and don't write over it
            self._controls_from = path, store
        self.track_controls = self._controls_from[1]

    def _playing(self) -> tuple[str, str, str]:
        """The title, artist and genre on air, or blanks."""
        track = self._on_air_track()
        return (track[1]["title"], track[1]["artist"], track[1]["genre"]) if track else ("", "", "")

    def _look_file(self, name: str) -> SongProgram | None:
        """The program behind a look's name: the profile's own, a built-in one or a song's."""
        own = self.profiles.current.files.get(name)
        if own is not None:
            return SongProgram(name, path=own)
        if name in presets.PRESET_ORDER:
            return SongProgram(name, preset=name)
        return next((s for s in self._song_library().programs if s.path and s.name == name), None)

    def _show_look(self, deck: int, name: str) -> bool:
        program = self._look_file(name)
        return program is not None and self._show_song_program(deck, program)

    def _try_look(self, name: str) -> bool:
        return self._show_look(int(self.controls.focus_deck) % self.visual.n_decks, name)

    def _is_mapped(self, deck) -> bool:
        """Whether this very song has a look that will come up by itself, not just one for its genre."""
        if not isinstance(self.visual, DeckMixer) or deck.title in ("", "Unknown track"):
            return False
        profile, saved = self.profiles.current, self.track_controls
        length = deck.elapsed + deck.remaining if deck.elapsed is not None and deck.remaining is not None else None
        # Looking through 300 songs takes a few milliseconds, so only when something changed
        choices = (id(profile), id(self.songs), [(s["title"], s["looks"]) for s in profile.songs], [b.key for b in saved.bindings])
        key = (deck.title, deck.artist, round(deck.bpm or 0), length and round(length))
        was = self._mapped.get(deck.number)
        if was is None or was[:2] != (key, choices):
            details = dict(title=deck.title, artist=deck.artist, bpm=deck.bpm, duration_s=length)
            chosen = any(self._look_file(name) for name in profile.song_looks(deck.title, deck.artist))
            yes = bool(chosen or saved.match(**details) or profile.programs.best(**details)
                       or self.songs and self.songs.best(**details))
            was = self._mapped[deck.number] = (key, choices, yes)
        return was[2]

    def _get_ready(self) -> None:
        """Build the shows for the songs on the decks before they're heard, on a thread of its own.

        Some take a quarter of a second, and the lights would wait. If one isn't built in time,
        or a song turns out to have another look, it loads the usual way.
        """
        tried: dict = {}  # deck: the song and show last built for it
        while not self._stop.wait(0.5):
            try:
                for deck in getattr(self._link_now, "decks", ()):
                    if deck.title not in ("", "Unknown track"):
                        self._get_deck_ready(deck, tried)
            except Exception as exc:  # it only saves time: loading it for real says what's wrong
                print(f"[songs] couldn't get a show ready: {exc!r}")
                self._stop.wait(5)

    def _get_deck_ready(self, deck, tried: dict) -> None:
        known = deck.elapsed is not None and deck.remaining is not None
        # Not the speed: a DJ bending it to match the other deck would have it built again and again
        song = (deck.title, deck.artist, id(self.songs), id(self.profiles.current))
        if tried.get(deck.number) in ((song, True), (song, known)):
            return
        tried[deck.number] = song, known  # even if it fails: once is enough, and once more with its length
        details = dict(title=deck.title, artist=deck.artist, bpm=deck.bpm,
                       duration_s=deck.elapsed + deck.remaining if known else None)
        match = self.profiles.current.programs.best(**details) or (self.songs.best(**details) if self.songs else None)
        if match and match[0].path and match[0].name not in self.visual.preset_name:
            self.visual.prepare(match[0].path.read_text(encoding="utf-8"), match[0].name)

    def _load_song_program(self, deck: int, details, songs=None) -> bool:
        """Load the program made for this song, if there is one. True if it's now showing."""
        songs = songs or self.songs
        own = self.profiles.current.programs
        match = own.best(**details) or (songs.best(**details) if songs else None)
        if match is None:
            return False
        program, score = match
        if not CubeWindow._show_song_program(self, deck, program):
            return False
        self._say(f"MAPPED: {details['title']} has its own look, {program.name} (match {score:.2f})")
        return True

    def _show_song_program(self, deck: int, program) -> bool:
        if program.name != self.visual.preset_name[deck]:
            try:
                if program.preset:
                    self.visual.set_deck_preset(deck, program.preset)
                else:
                    last_song = self._song_look == (deck, self.visual.preset_name[deck])
                    self.visual.load_code(deck, program.path.read_text(encoding="utf-8"), program.name, trial=False)
                    if last_song:  # if this one breaks, don't bring the last song's show back
                        self.visual._fallback[deck] = ("deep", self.visual._make_deck("deep"))
            except Exception as exc:  # a broken file must never stop the show
                print(f"[songs] {program.name} wouldn't load: {exc}")
                return False
            self._after_auto_load(deck)
        self._song_look = (deck, self.visual.preset_name[deck])
        return True

    def _maybe_recall_track_controls(self, again: bool = False) -> bool:
        """Show the look for the song on air when it changes, or right now with ``again``.

        True if this song has a look and it's now showing.
        """
        self._use_profile_controls()
        profile = self.profiles.current
        auto = self.genre_looks or profile.editable
        if not again and (not self.autopilot or not (auto or self.songs or self.track_controls.has_any())
                          or self.audio is None or not self.audio.sound_live):
            return False
        songs = self._song_library() if again else self.songs
        track = self._on_air_track()
        if track is None:
            self._last_recalled_track = None  # the same track may come back on air later
            return False
        track_id, details = track
        nameless = not details["title"] and not details["genre"]
        late = nameless and self._nameless_at is not None and time.monotonic() - self._nameless_at > 6
        if track_id == self._last_recalled_track and not again and not late:
            return False
        self._last_recalled_track = track_id
        # Its details are usually on their way, so give them a moment before taking it as unknown
        self._nameless_at = time.monotonic() if nameless and not late else None
        found = self.track_controls.match(**details)
        deck = 0  # autopilot has the first channel, and the others are for playing with
        if not self.autopilot:  # asked for by hand: put it where it will be seen
            deck = int(self.controls.focus_deck) % self.visual.n_decks
            faders = list(self.controls.faders)[:self.visual.n_decks]
            if faders[deck] <= 0.005 < max(faders):  # the chosen F1 channel is down: use the one that's up
                deck = faders.index(max(faders))
            if self._auto_look:  # replace the last song's look where it's showing, wherever the focus went
                last, name = self._auto_look
                if self.visual.preset_name[last] == name and faders[last] > 0.005:
                    deck = last
        known = lambda name: self._look_file(name) is not None
        chosen = profile.for_song(details["title"], details["artist"], known, self.visual.preset_name[deck])
        if chosen:
            if track_id == self._auto_track and not again:
                return False
            self._auto_track = track_id
            if self._show_look(deck, chosen):
                self._song_look = (deck, chosen)
                self._take_channels(deck)
                self._say(f"MAPPED: {details['title']} has its own look, {chosen}")
                return True
        if found is None or found[0].kind == "genre":
            if track_id == self._auto_track and not again:
                return False  # back on air after a gap: leave whatever's been picked since
            if details["title"] or details["genre"]:  # not while a deck's details are being fetched again
                self._auto_track = track_id
            if self._load_song_program(deck, details, songs):
                self._take_channels(deck)
                return True
        if found is None:
            look, showing = None, self.visual.preset_name[deck]
            if auto and (not nameless or late or again):
                if again and self._auto_pick and self._auto_pick[0] == track_id:
                    look = self._auto_pick[1]
                else:
                    look = profile.for_genre(details["genre"], showing, known, details["bpm"])
                for _ in range(8):  # past any that are broken
                    if look is None or self._show_look(deck, look):
                        break
                    look = profile.for_genre(details["genre"], look, known, details["bpm"])
                if look:
                    self._take_channels(deck)
                    self._auto_pick = (track_id, look)
                    print(f"[profile] {look} for {details['title'] or 'an unnamed song'} ({details['genre'] or 'no genre'})")
                return look is not None
            if details["title"] and self._song_look == (deck, self.visual.preset_name[deck]):
                look = "deep"  # the last song's own show shouldn't run on through this one
            if look and look != self.visual.preset_name[deck]:
                self.visual.set_deck_preset(deck, look)
                self._after_auto_load(deck)
                print(f"[track] {look} for {details['title'] or details['genre']!r}")
            return look is not None
        binding, score = found
        self._fading = {}
        if binding.kind == "track":
            self._auto_track = None
        files = {p.name: p for p in songs.programs if not p.preset} if songs else {}
        for i, name in enumerate(binding.controls.presets[:self.visual.n_decks]):
            if name in files and name != self.visual.preset_name[i]:  # saved while a song's own program was up
                try:
                    self.visual.load_code(i, files[name].path.read_text(encoding="utf-8"), name, trial=False)
                except Exception as exc:
                    print(f"[songs] {name} wouldn't load: {exc}")
        self.track_controls.apply_to_live(binding, self.visual, self.controls)
        shown = [(i, n) for i, n in enumerate(self.visual.preset_name) if n in files]
        self._song_look = max(shown, key=lambda look: self.controls.faders[look[0]], default=None)
        self._auto_look = self._song_look
        self._reset_pickup()
        self.f1.mark_dirty()
        label = binding.genre or binding.signature.title or binding.key
        if binding.kind == "track":
            self._say(f"MAPPED: {details['title'] or label} has a look you saved")
        else:
            print(f"[track] recalled {binding.kind} controls for {label!r} (score={score:.2f})")
        return True

    def _bind_active_track_controls(self, *, as_genre: bool = False) -> None:
        track = self._on_air_track()
        if track is None:
            print("[track] nothing saved: no deck is playing on air")
            return
        track_id, details = track
        genre = details.pop("genre")
        if as_genre and not genre:
            print("[track] nothing saved: this track has no genre")
            return
        if not as_genre and not details["title"] and details["waveform"] is None:
            print("[track] nothing saved: this track has no title or waveform yet")
            return
        try:
            if as_genre:
                binding = self.track_controls.capture_live_genre(genre, self.visual, self.controls)
            else:
                binding = self.track_controls.capture_live(
                    mixer=self.visual, control_state=self.controls, **details)
        except OSError as exc:  # never stop the show over a full or missing disk
            print(f"[track] kept for this run, but couldn't save the file: {exc}")
            return
        self._last_recalled_track = track_id
        kept = "" if self.track_controls.path else " for this run (start with --track-controls FILE to keep them)"
        print(f"[track] saved controls for {binding.genre or binding.key!r}{kept}")


def run(
    config_overrides: dict | None = None,
    extra_args: list[str] | None = None,
    audio_file=None,
    mute: bool = False,
    loop: bool = False,
    visual_choice: str = "auto",
    preset: str = "deep",
    show: str | None = None,
    show_minutes: float = 2.5,
    record_auto: bool = False,
    record_fps: int = 30,
    record_dir: str = "recordings",
    dj_link_port: int | None = None,
    dj_link_demo: bool = False,
    dj_link_udp: bool = False,
    dj_link_announce: bool = False,
    dj_link_bind: str = "",
    track_controls_path: str | None = None,
    genre_looks: bool = False,
    autopilot: bool = True,
    song_programs: str | None = None,
    match_tolerance: float = 0.5,
    profile: str | None = None,
    profiles_folder: str | None = None,
    boards="",
    led_sink=None,
    led_watch=None,
    map_config: str | None = None,
    map_strips: bool = False,
) -> None:
    """Launch the interactive viewer. ``extra_args`` is passed to moderngl-window."""
    CubeWindow.config_overrides = config_overrides or {}
    CubeWindow.audio_file = audio_file
    CubeWindow.mute = mute
    CubeWindow.loop = loop
    CubeWindow.visual_choice = visual_choice
    CubeWindow.preset = preset
    CubeWindow.show_name = show
    CubeWindow.show_minutes = show_minutes
    CubeWindow.record_auto = record_auto
    CubeWindow.record_fps = record_fps
    CubeWindow.record_dir = record_dir
    CubeWindow.dj_link_port = dj_link_port
    CubeWindow.dj_link_demo = dj_link_demo
    CubeWindow.dj_link_udp = dj_link_udp
    CubeWindow.dj_link_announce = dj_link_announce
    CubeWindow.dj_link_bind = dj_link_bind
    CubeWindow.track_controls_path = track_controls_path
    CubeWindow.genre_looks = genre_looks
    CubeWindow.autopilot = autopilot
    CubeWindow.song_programs = song_programs
    CubeWindow.match_tolerance = match_tolerance
    CubeWindow.profile = profile
    CubeWindow.profiles_folder = profiles_folder
    CubeWindow.boards = boards
    CubeWindow.led_sink = led_sink
    CubeWindow.led_watch = led_watch
    CubeWindow.map_config = map_config
    CubeWindow.map_strips = map_strips
    args = list(extra_args or [])
    if not any(a in ("-wnd", "--window") for a in args):
        args += ["--window", "glfw"]  # reliable core profile on macOS
    if not faulthandler.is_enabled():
        with contextlib.suppress(Exception):  # no terminal to write to
            faulthandler.enable()  # says where, if it ever crashes outright
    with screen_on():
        mglw.run_window_config(CubeWindow, args=args)
