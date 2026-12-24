"""Read-only Pioneer deck display via Beat Link Trigger's local overlay server."""

from __future__ import annotations

import io
import json
import math
import threading
import time
from dataclasses import dataclass, replace
from http.client import HTTPConnection, HTTPException

from PIL import Image, ImageDraw

from .lookahead import TrackLookahead, WaveformEnvelope  # here, as a first import mid-show drops frames

DEFAULT_PORT = 17081
WAVE_SIZE = (408, 56)


@dataclass(frozen=True)
class TrackInfo:
    genre: str
    key: str
    album: str
    label: str
    date: str
    mood: str
    phrase: str
    next_phrase: str
    next_ms: int | None


@dataclass(frozen=True)
class Deck:
    number: int
    title: str
    artist: str
    state: str
    on_air: bool | None
    bpm: float | None
    elapsed: float | None
    remaining: float | None
    waveform: Image.Image | None = None
    master: bool = False
    beat: int | None = None
    source: tuple = ()
    info: TrackInfo | None = None

    def wave_key(self, detail: bool):
        return self.number, self.source, self.title, self.artist, detail


@dataclass(frozen=True)
class Snapshot:
    decks: tuple[Deck, ...] = ()
    status: str = ""
    simulated: bool = False


def _number(value) -> float | None:
    if type(value) in (float, int) and 0 <= value < 1e9:
        return float(value)
    return None


def _seconds(value) -> float | None:
    ms = _number(value.get("raw-milliseconds")) if isinstance(value, dict) else None
    return ms / 1000 if ms is not None else None


def _text(value) -> str:
    return " ".join(value[:256].split()) if isinstance(value, str) else ""


def _track_info(track: dict, elapsed: float | None) -> TrackInfo | None:
    genre, key, album, label, mood = (_text(track.get(k)) for k in
                                     ("genre", "key", "album", "label", "mood"))
    year = track.get("year")
    date = str(year) if type(year) is int and 1000 <= year <= 9999 else _text(track.get("date"))
    current = upcoming = ""
    next_ms = None
    phrases = track.get("phrases")
    if elapsed is not None and isinstance(phrases, list):
        # Use original track position, so a seek or loop also moves the labels.
        position = round(elapsed * 1000)
        for entry in phrases:
            if not isinstance(entry, dict):
                continue
            ms, name = entry.get("ms"), _text(entry.get("label"))
            if type(ms) is not int or ms < 0 or not name:
                continue
            if ms > position:
                upcoming, next_ms = name, ms
                break
            current = name
    if any((genre, key, album, label, date, mood, current, upcoming)):
        return TrackInfo(genre, key, album, label, date, mood, current, upcoming, next_ms)
    return None


def parse_params(data: dict) -> Snapshot:
    """Keep playback and channel routing independent, even during a crossfade."""
    if not isinstance(data, dict) or not isinstance(data.get("players", {}), dict):
        raise ValueError("Invalid BLT parameters")
    decks = []
    simulated = False
    for key, player in data.get("players", {}).items():
        if key not in {str(i) for i in range(1, 16)} or not isinstance(player, dict):
            continue
        lumi = _text(player.get("name")).startswith("LUMI-SIM-")
        simulated |= lumi or player.get("address") == "127.0.0.1"
        if player.get("is-track-loaded") is False:
            continue
        track = player.get("track")
        if not isinstance(track, dict):
            track = {}
        if player.get("is-playing") is True:
            state = "PLAYING"
        elif player.get("is-cued") is True:
            state = "CUED"
        elif player.get("is-paused") is True:
            state = "PAUSED"
        elif track or player.get("is-track-loaded") is True:
            state = "LOADED"
        elif player.get("is-playing") is None and _number(player.get("tempo")):
            # Listen-only UDP mode: beat packets arrive before any unicast status packet.
            state = "BEAT"
        else:
            continue

        air = player.get("is-on-air")
        # Without a mixer, BLT can report false for every deck. Don't infer
        # routing from playback, sync or the tempo master.
        on_air = None
        if air is True or (air is False and (lumi or data.get("mixers"))):
            on_air = air
        elapsed = _seconds(player.get("time-played"))
        remaining = _seconds(player.get("time-remaining"))
        duration = _number(track.get("duration"))
        if remaining is None and elapsed is not None and duration:
            remaining = max(0, duration - elapsed)
        beat = player.get("beat-within-bar")
        source = (_text(player.get("address")), _number(player.get("track-source-player")),
                  _text(player.get("source-slot")) or _text(track.get("slot")), _number(track.get("id")))
        decks.append(Deck(int(key), _text(track.get("title")) or "Unknown track",
                          _text(track.get("artist")), state, on_air,
                          _number(player.get("tempo")) or None, elapsed, remaining,
                          master=player.get("is-tempo-master") is True,
                          beat=beat if type(beat) is int and 1 <= beat <= 4 else None, source=source,
                          info=_track_info(track, elapsed)))
    decks.sort(key=lambda d: d.number)
    return Snapshot(tuple(decks), "" if decks else "Waiting for a loaded track", simulated)


def _get(port: int, path: str) -> bytes:
    conn = HTTPConnection("127.0.0.1", port, timeout=0.35)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        if response.status != 200:
            raise HTTPException(str(response.status))
        data = response.read(1_048_577)
        if len(data) > 1_048_576:
            raise ValueError("Oversized overlay response")
        return data
    finally:
        conn.close()


def _waveform(port: int, number: int, *, detail=False) -> Image.Image | None:
    w, h = WAVE_SIZE
    route = "wave-detail" if detail else "wave-preview"
    scale = "&scale=1" if detail else ""
    raw = _get(port, f"/{route}/{number}?width={w}&height={h}{scale}")
    with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
        if image.width > 2048 or image.height > 512:
            return None
        rgba = image.convert("RGBA")
        if rgba.getbbox() is None:  # BLT sends a transparent placeholder
            return None
        return rgba.resize(WAVE_SIZE, Image.Resampling.LANCZOS)


def _read_status(port: int) -> Snapshot:
    try:
        return parse_params(json.loads(_get(port, "/params.json")))
    except (HTTPException, OSError, ValueError, RecursionError):
        return Snapshot(status=f"Waiting for Beat Link Trigger on port {port}")


def _read_wave(port: int, number: int, detail: bool = False) -> Image.Image | None:
    try:
        image = _waveform(port, number, detail=detail)
    except (HTTPException, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        image = None
    if image is None and detail:
        image = Image.new("RGBA", WAVE_SIZE, "#09101e")
        ImageDraw.Draw(image).text((12, 20), "Detail unavailable  /  Click for overview")
    return image


def read_overlay(port: int) -> Snapshot:
    snapshot = _read_status(port)
    return replace(snapshot, decks=tuple(
        replace(d, waveform=_read_wave(port, d.number)) for d in snapshot.decks
    ))


class LinkMonitor:
    """Publish complete snapshots without blocking the render loop on HTTP."""

    def __init__(self, port: int):
        self.port = port
        self._stop = threading.Event()
        self._latest = (time.monotonic(), Snapshot(status="Connecting to Beat Link Trigger"))
        self._waves = {}
        self._zoomed = frozenset()
        self._displayed = None
        self._refresh = threading.Event()
        self._worker = threading.Thread(target=self._poll, name="dj-link", daemon=True)
        self._images = threading.Thread(target=self._previews, name="dj-link-waves", daemon=True)
        self._worker.start()
        self._images.start()

    def _previews(self) -> None:
        # A slow PNG request must never delay a beat or on-air update.
        next_preview = 0
        while not self._stop.is_set():
            self._refresh.clear()
            zoomed = self._zoomed
            decks = self._latest[1].decks
            now = time.monotonic()
            waves = {}
            for d in decks:
                detail = d.number in zoomed
                key = d.wave_key(detail)
                if not detail and key in self._waves and now < next_preview:
                    waves[key] = self._waves[key]
                else:
                    waves[key] = _read_wave(self.port, d.number, detail)
            self._waves = waves
            if now >= next_preview:
                next_preview = now + .25
            self._refresh.wait(1 / 30 if zoomed else .25)

    def _poll(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            status = _read_status(self.port)
            self._latest = (started, status)
            if self._stop.wait(1 / 30 if status.decks else 1.0):
                break

    def current(self, zoomed=frozenset()) -> Snapshot:
        if zoomed != self._zoomed:
            self._zoomed = zoomed
            self._refresh.set()
        stamp, snapshot = self._latest
        if time.monotonic() - stamp > 2:
            return Snapshot(status="Beat Link Trigger feed stalled")
        # Publish new detail frames immediately, independently of status polls.
        waves = self._waves
        cached = self._displayed
        if cached and cached[0] is snapshot and cached[1] is waves and cached[2] == zoomed:
            return cached[3]
        panel = replace(snapshot, decks=tuple(
            replace(d, waveform=waves.get(d.wave_key(d.number in zoomed))) for d in snapshot.decks
        ))
        self._displayed = snapshot, waves, zoomed, panel
        return panel

    def close(self) -> None:
        self._stop.set()
        self._refresh.set()
        self._worker.join(timeout=0.5)
        self._images.join(timeout=0.5)


class DirectLinkMonitor:
    """Zero-poll direct Pro DJ Link UDP monitor (no Beat Link Trigger or HTTP hop)."""

    _meta = None
    _zoomed: frozenset[int] = frozenset()
    _wave_cache: dict[int, tuple[tuple, Image.Image | None]] | None = None
    _bundles: dict[int, object] = {}
    _env_cache: dict[object, object] = {}

    def __init__(
        self,
        *,
        bind_address: str = "",
        announce: bool = False,
        ports: tuple[int, int, int] | None = None,
        portmapper_port: int | None = None,
        fetch_metadata: bool = True,
    ):
        from .dj_link_db import PORTMAPPER_PORT, MetadataCache
        from .dj_link_udp import PORTS, DirectLinkReceiver

        self._rx = DirectLinkReceiver(
            bind_address=bind_address,
            announce=announce,
            ports=PORTS if ports is None else ports,
        )
        self._rx.start()
        self._meta = (
            MetadataCache(
                requesting_player=self._rx.virtual_player,
                portmapper_port=PORTMAPPER_PORT if portmapper_port is None else portmapper_port,
            )
            if fetch_metadata
            else None
        )
        self._cached = Snapshot(status="Connecting to Pro DJ Link")
        self._until = 0.
        self._zoomed = frozenset()
        self._wave_cache = {}
        self._loaded: dict[int, tuple] = {}
        self._bundles: dict[int, object] = {}
        self._env_cache: dict[object, object] = {}

    def current(self, zoomed=frozenset()) -> Snapshot:
        # The viewer redraws the panel for each new object, so don't make one per frame.
        now = time.monotonic()
        if zoomed != self._zoomed:
            self._zoomed = zoomed
            self._until = 0.
        if now >= self._until:
            # Scrolling detail moves every frame. The rest is fine at 30 a second.
            self._until = now + (1 / 120 if zoomed else 1 / 30)
            latest = self._read(zoomed)
            if latest != self._cached:
                self._cached = latest
        return self._cached

    def _render_deck_wave(self, deck: Deck, bundle, detail: bool) -> Image.Image | None:
        from .dj_link_db import render_waveform_detail, render_waveform_preview

        if bundle is None:
            return None
        if self._wave_cache is None:
            self._wave_cache = {}
        duration_s = (
            (deck.elapsed + deck.remaining)
            if (deck.elapsed is not None and deck.remaining is not None)
            else (float(bundle.meta.duration) if bundle.meta and bundle.meta.duration else None)
        )
        if detail:
            if bundle.detail is None:
                image = Image.new("RGBA", WAVE_SIZE, "#09101e")
                ImageDraw.Draw(image).text((12, 20), "Detail unavailable  /  Click for overview")
                return image
            frame_bucket = int(round((deck.elapsed or 0.0) * 150.0))
            cache_key = (bundle.detail, True, frame_bucket)
            cached = self._wave_cache.get(deck.number)
            if cached and cached[0] == cache_key:
                return cached[1]
            img = render_waveform_detail(bundle.detail, WAVE_SIZE, elapsed_s=deck.elapsed)
            self._wave_cache[deck.number] = (cache_key, img)
            return img
        if bundle.preview is None:
            return None
        cursor_bucket = (
            int(round((deck.elapsed / duration_s) * (WAVE_SIZE[0] - 1)))
            if (deck.elapsed is not None and duration_s and duration_s > 0)
            else -1
        )
        cache_key = (bundle.preview, False, cursor_bucket)
        cached = self._wave_cache.get(deck.number)
        if cached and cached[0] == cache_key:
            return cached[1]
        img = render_waveform_preview(
            bundle.preview, WAVE_SIZE, elapsed_s=deck.elapsed, duration_s=duration_s
        )
        self._wave_cache[deck.number] = (cache_key, img)
        return img

    def _read(self, zoomed=frozenset()) -> Snapshot:
        snap = self._rx.snapshot()
        if snap.errors:  # any missing port hides part of the deck state
            ports = ", ".join(str(p) for p in sorted(snap.errors))
            return Snapshot(status=f"UDP ports unavailable ({ports}); close Beat Link Trigger or use --dj-link")
        if snap.packet_count == 0:
            return Snapshot(status="Waiting for Pro DJ Link UDP packets (50000-50002)")
        if snap.stale:
            return Snapshot(status="Pro DJ Link UDP feed stalled")

        params = snap.to_blt_params()
        bundles: dict[int, object] = {}
        if self._meta is not None:
            from .dj_link_db import asking_player

            players_map = params.get("players", {})
            now = time.monotonic()
            loaded = {}
            for num, pstate in snap.players.items():
                key = self._track_key(snap, pstate)
                if key is not None:
                    loaded[num] = key
            previous, self._loaded = self._loaded, loaded
            for num, key in loaded.items():
                if previous.get(num) != key and key not in previous.values():
                    self._meta.forget(key)  # a new load may come from a different stick
            for num, key in loaded.items():
                pstate = snap.players[num]
                source = snap.players[pstate.track_source_player]
                asking = asking_player(snap.players, source, self._rx.virtual_number(), now)
                bundle = self._meta.get(*key, requesting_player=asking)
                if bundle is None:
                    continue
                bundles[num] = bundle
                entry = players_map.get(str(num))
                if bundle.meta is not None and isinstance(entry, dict):
                    existing_track = entry.get("track") if isinstance(entry.get("track"), dict) else {}
                    merged = {
                        **existing_track,
                        **bundle.meta.to_blt_track(
                            rekordbox_id=pstate.rekordbox_id,
                            slot=existing_track.get("slot", ""),
                            track_type=existing_track.get("type", ""),
                        ),
                    }
                    entry["track"] = merged

        self._bundles = dict(bundles)
        parsed = parse_params(params)
        if not bundles:
            return parsed
        decks = tuple(
            replace(d, waveform=self._render_deck_wave(d, bundles.get(d.number), d.number in zoomed))
            for d in parsed.decks
        )
        return replace(parsed, decks=decks)

    @staticmethod
    def _track_key(snap, pstate):
        # Ask only the player that holds the track. Ids mean nothing on another.
        source = snap.players.get(pstate.track_source_player)
        if pstate.rekordbox_id > 0 and pstate.track_source_slot > 0 and source and source.address:
            return (source.address, pstate.track_source_slot, pstate.track_type or 1, pstate.rekordbox_id)
        return None

    def on_air_deck(self, prefer: int | None = None):
        """``(deck, bundle)`` for a deck that is playing and on air, else ``None``.

        Stays with ``prefer`` while it qualifies, so two decks in a mix don't take turns.
        """
        snap = self._rx.snapshot()
        now = time.monotonic()
        if not snap.on_air_known:
            return None
        live = [n for n, p in sorted(snap.players.items())
                if p.is_playing and p.is_on_air and p.status_fresh(now, snap.stale_timeout)]
        if not live:
            return None
        num = prefer if prefer in live else live[0]
        if self._track_key(snap, snap.players[num]) != self._loaded.get(num):
            return None  # the display hasn't caught up with a new track
        deck = next((d for d in self._cached.decks if d.number == num), None)
        return None if deck is None else (deck, self._bundles.get(num))

    def active_lookahead(self):
        """Return a lazy ``TrackLookahead`` for the active playing deck (zero work until queried)."""
        snap = self._rx.snapshot()
        active_num = snap.active_player
        pstate = snap.players.get(active_num)
        if pstate is None or not pstate.is_playing or (snap.on_air_known and not pstate.is_on_air):
            return None
        if self._track_key(snap, pstate) != self._loaded.get(active_num):
            return None  # the waveform we hold is still the previous track's
        bundle = self._bundles.get(active_num)
        wf = getattr(bundle, "detail", None) or getattr(bundle, "preview", None) if bundle is not None else None
        if wf is None:
            return None
        now = time.monotonic()
        ms = pstate.live_time_ms(now)
        playhead_s = (ms / 1000.0) if ms is not None else None
        dur_s = (
            (pstate.track_length_ms / 1000.0)
            if pstate.track_length_ms > 0
            else (float(bundle.meta.duration) if getattr(bundle, "meta", None) and bundle.meta.duration else None)
        )
        if not wf.is_detail and not dur_s:
            return None  # an overview has no times without the track's length
        env_cache = self._env_cache
        cache_key = (wf, None if wf.is_detail else dur_s)

        def _provide():
            cached = env_cache.get(cache_key)
            if cached is None:
                cached = WaveformEnvelope.from_waveform(wf, duration_s=dur_s)
                if cached is not None:
                    if len(env_cache) > 16:
                        env_cache.clear()
                    env_cache[cache_key] = cached
            return cached

        return TrackLookahead(_provide, playhead_s=playhead_s, bpm=pstate.tempo)

    def close(self) -> None:
        if self._meta is not None:
            self._meta.close()
        self._rx.close()


def demo_snapshot(seconds: float, zoomed=frozenset()) -> Snapshot:
    """Two fictional decks with a repeating transition, independent of audio."""
    decks = []
    for i, (title, artist) in enumerate([("Night Swim", "Glass Avenue"), ("First Light", "West Ridge")]):
        phase = (seconds + 16 * i) % 32
        playing = phase < 24
        air = phase < 18
        elapsed = (100 if i == 0 else 35) + min(phase, 24)
        w, h = WAVE_SIZE
        wave = Image.new("RGBA", WAVE_SIZE)
        draw = ImageDraw.Draw(wave)
        zoom = i + 1 in zoomed
        cursor = w // 2 if zoom else int(w * elapsed / 240)
        for x in range(w):
            p = round(elapsed * 150) + x - cursor if zoom else x
            level = 0.58 + 0.27 * math.sin(p * 0.05 + i) + 0.15 * math.cos(p * 0.11)
            amp = int((h / 2 - 2) * level * (0.76 + 0.24 * math.cos(p * 1.6)))
            color = "#59778b" if x < cursor else "#5fdace" if air else "#a4a3eb"
            draw.line((x, h // 2 - amp, x, h // 2 + amp), fill=color)
        draw.line((cursor, 0, cursor, h), fill="white", width=2)
        decks.append(Deck(i + 1, title, artist, "PLAYING" if playing else "CUED",
                          air, 128.0, elapsed, 240 - elapsed, wave))
    return Snapshot(tuple(decks), simulated=True)
