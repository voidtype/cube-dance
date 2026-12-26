"""Direct, standalone Pro DJ Link UDP receiver (no Beat Link Trigger or HTTP poll hop).

Listens directly on the three Pioneer Pro DJ Link UDP ports in a single daemon thread:

- **50000** — Device keep-alive / discovery announcements (`0x06`, 54 bytes)
- **50001** — Beat packets (`0x28`, 96 bytes) and CDJ-3000 precise position (`0x0b`, 60 bytes)
- **50002** — CDJ status (`0x0a`, >= 171 bytes) and mixer status (`0x29`, >= 56 bytes)

Pure Python standard library (`socket`, `select`, `struct`, `threading`, `ipaddress`) so
Cube Dance runs completely standalone inside ``uv`` on Windows, macOS, and Linux without
Java, Beat Link Trigger, or a localhost HTTP polling loop.

Network announcements are opt-in (``announce=False`` by default, strictly listen-only).
When ``announce=True`` (for real Pioneer CDJs that unicast port 50002 status packets only
to announced peers), the receiver dynamically resolves the interface and subnet broadcast
where LINK packets arrive and broadcasts a 54-byte virtual-CDJ keep-alive on UDP 50000
every 1.5 s using an unused player number (default 7).
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import platform
import select
import socket
import struct
import sys
import threading
import time
import uuid
from dataclasses import dataclass, replace
from typing import Any, Callable

from .play_clock import PlayClock

PROLINK_MAGIC = b"Qspt1WmJOL"
PORT_DISCOVERY = 50000
PORT_BEAT = 50001
PORT_STATUS = 50002
PORTS = (PORT_DISCOVERY, PORT_BEAT, PORT_STATUS)

PACKET_KEEPALIVE = 0x06
PACKET_CDJ_STATUS = 0x0A
PACKET_PRECISE_POSITION = 0x0B
PACKET_BEAT = 0x28
PACKET_MIXER_STATUS = 0x29

PITCH_NEUTRAL = 0x100000  # 1,048,576 -> 0.00% pitch (1.0x multiplier)
BPM_UNKNOWN = 0xFFFF
PRECISE_BPM_UNKNOWN = 0xFFFFFFFF
BEAT_UNKNOWN = 0xFFFFFFFF
NEXT_BEAT_UNKNOWN = 0xFFFFFFFF
CUE_COUNTDOWN_NONE = 511

# CdjStatus status-flag bits at byte offset 137 (Beat Link CdjStatus constants).
FLAG_BPM_ONLY_SYNC = 0x04
FLAG_ON_AIR = 0x08
FLAG_SYNCED = 0x10
FLAG_MASTER = 0x20
FLAG_PLAYING = 0x40

# CdjStatus PlayState1 values at byte offset 123.
PLAY_STATE_1_EMPTY = 0x00
PLAY_STATE_1_LOADING = 0x02
PLAY_STATE_1_PLAYING = 0x03
PLAY_STATE_1_LOOPING = 0x04
PLAY_STATE_1_PAUSED = 0x05
PLAY_STATE_1_CUED = 0x06
PLAY_STATE_1_CUED_PLAYING = 0x07
PLAY_STATE_1_PLATTER_SEARCH = 0x08
PLAY_STATE_1_SEARCHING = 0x09
PLAY_STATE_1_ENDED = 0x11

# CdjStatus PlayState3 values at byte offset 157.
PLAY_STATE_3_LOOPING = 0x04
PLAY_STATE_3_REVERSE = 0x01  # also paused, so check play state 1 as well
PLAY_STATE_3_FWD_VINYL = 0x09
PLAY_STATE_3_SLIPPING = 0x0B
PLAY_STATE_3_FWD_CDJ = 0x0D

VIRTUAL_PLAYER_CANDIDATES = (7, 8, 9, 10, 11, 12, 13, 14, 15)

SOURCE_SLOTS = {
    0: "No Track",
    1: "CD Slot",
    2: "SD Slot",
    3: "USB Slot",
    4: "rekordbox",
}

TRACK_TYPES = {
    0: "No Track",
    1: "rekordbox",
    2: "Unanalyzed",
    5: "CD Digital Audio",
}


# --- Wire helpers ------------------------------------------------------------

def _decode_ascii(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("ascii", errors="replace").strip()


def pitch_to_multiplier(pitch_raw: int) -> float:
    return pitch_raw / float(PITCH_NEUTRAL)


def pitch_to_percentage(pitch_raw: int) -> float:
    return (pitch_raw - PITCH_NEUTRAL) / (PITCH_NEUTRAL / 100.0)


def format_pitch(pitch_pct: float) -> str:
    abs_p = abs(pitch_pct)
    formatted = f"{abs_p:5.2f}" if abs_p < 20.0 else f"{abs_p:5.1f}"
    if formatted == " 0.00":
        sign = " "
    else:
        sign = "-" if pitch_pct < 0 else "+"
    return f"{sign}{formatted}%"


def format_time_ms(ms: int) -> dict[str, Any]:
    """Match Beat Link Trigger's ``format-time`` overlay structure (75 frames/sec CDJ display)."""
    ms = max(0, int(ms))
    half_frames = int(round(ms * 150.0 / 1000.0)) % 150
    minutes = ms // 60000
    seconds = (ms % 60000) // 1000
    frames = half_frames // 2
    frame_tenths = 0 if (half_frames % 2 == 0) else 5
    return {
        "raw-milliseconds": ms,
        "minutes": minutes,
        "seconds": seconds,
        "frames": frames,
        "frame-tenths": frame_tenths,
        "display": f"{minutes:02d}:{seconds:02d}:{frames:02d}.{frame_tenths}",
    }


def format_cue_countdown(raw: int) -> str:
    if raw >= CUE_COUNTDOWN_NONE or raw <= 0:
        return "--.-"
    bars = raw // 4
    beats = (raw % 4) + 1
    return f"{bars:02d}.{beats}"


def device_kind(number: int) -> str:
    if number < 0x10:
        return "players"
    if number < 0x20 or number > 0x28:
        return "collections"
    return "mixers"


def format_source_slot(slot: int) -> str:
    return SOURCE_SLOTS.get(slot, "Unknown Slot")


def format_track_type(track_type: int) -> str:
    return TRACK_TYPES.get(track_type, "Unknown")


def _local_net(ip: str, prefixlen: int) -> ipaddress.IPv4Network:
    """The network ``ip`` is on. Self-assigned 169.254 addresses, as players use without a router, are a /16."""
    if ip.startswith("169.254."):
        prefixlen = min(prefixlen, 16)
    return ipaddress.IPv4Network(f"{ip}/{prefixlen}", strict=False)


def _subnet_broadcast(ip: str, prefixlen: int = 24) -> str:
    try:
        net = _local_net(ip, prefixlen)
        return str(net.broadcast_address)
    except ValueError:
        return "255.255.255.255"


def _same_subnet(ip_a: str, ip_b: str, prefixlen: int = 24) -> bool:
    try:
        net = _local_net(ip_a, prefixlen)
        return ipaddress.IPv4Address(ip_b) in net
    except ValueError:
        return False


def _route_local_ip(target_ip: str) -> str | None:
    if not target_ip:
        return None
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((target_ip, PORT_DISCOVERY))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def _interface_for(ip: str) -> tuple[str | None, int]:
    """``(our address, interface index)`` on the network ``ip`` is on, else ``(None, 0)``. macOS only."""
    if sys.platform != "darwin":
        return None, 0
    import fcntl

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        for index, name in socket.if_nameindex():
            ask = struct.pack("16s16x", name.encode())
            try:
                ours = socket.inet_ntoa(fcntl.ioctl(s, 0xC0206921, ask)[20:24])  # SIOCGIFADDR
                mask = socket.inet_ntoa(fcntl.ioctl(s, 0xC0206925, ask)[20:24])  # SIOCGIFNETMASK
                if ipaddress.IPv4Address(ip) in ipaddress.IPv4Network(f"{ours}/{mask}", strict=False):
                    return ours, index
            except (OSError, ValueError):
                continue
    return None, 0


# --- Parsed packet dataclasses -----------------------------------------------

@dataclass(frozen=True)
class AnnouncementPacket:
    device_number: int
    device_name: str
    mac: bytes
    ip: str
    peer_count: int


@dataclass(frozen=True)
class BeatPacket:
    device_number: int
    device_name: str
    next_beat_ms: int  # 0 means unknown (0xFFFFFFFF on the wire); normal-speed ms when > 0
    next_bar_ms: int
    pitch_raw: int
    track_bpm: float | None
    effective_bpm: float | None
    beat_within_bar: int


@dataclass(frozen=True)
class PrecisePositionPacket:
    device_number: int
    device_name: str
    track_length_ms: int
    playhead_ms: int
    pitch_pct: float
    effective_bpm: float | None


@dataclass(frozen=True)
class CdjStatusPacket:
    device_number: int
    device_name: str
    track_source_player: int
    track_source_slot: int
    track_type: int
    rekordbox_id: int
    track_number: int
    firmware_version: str
    play_state_1: int
    play_state_2: int
    play_state_3: int
    flags: int
    is_playing: bool
    is_on_air: bool
    is_tempo_master: bool
    is_synced: bool
    is_bpm_only_synced: bool
    pitch_raw: int
    track_bpm: float | None
    effective_bpm: float | None
    master_handoff: int | None
    beat_number: int
    cue_countdown: int
    beat_within_bar: int


@dataclass(frozen=True)
class MixerStatusPacket:
    device_number: int
    device_name: str
    flags: int
    is_tempo_master: bool
    is_synced: bool
    pitch_raw: int
    track_bpm: float | None
    effective_bpm: float | None
    beat_within_bar: int


ParsedPacket = (
    AnnouncementPacket
    | BeatPacket
    | PrecisePositionPacket
    | CdjStatusPacket
    | MixerStatusPacket
)


def parse_announcement(data: bytes) -> AnnouncementPacket | None:
    if len(data) < 54 or not data.startswith(PROLINK_MAGIC) or data[10] != PACKET_KEEPALIVE:
        return None
    device_number = data[36]
    device_name = _decode_ascii(data[12:32])
    mac = data[38:44]
    ip = ".".join(str(b) for b in data[44:48])
    peer_count = data[48]
    return AnnouncementPacket(
        device_number=device_number,
        device_name=device_name,
        mac=mac,
        ip=ip,
        peer_count=peer_count,
    )


def parse_beat(data: bytes) -> BeatPacket | None:
    if len(data) < 96 or not data.startswith(PROLINK_MAGIC) or data[10] != PACKET_BEAT:
        return None
    device_number = data[33]
    device_name = _decode_ascii(data[11:31])
    next_beat_raw = struct.unpack_from(">I", data, 36)[0]
    next_bar_raw = struct.unpack_from(">I", data, 44)[0]
    pitch_raw = struct.unpack_from(">I", data, 84)[0]
    bpm_x100 = struct.unpack_from(">H", data, 90)[0]
    beat_within_bar = data[92]
    track_bpm = None if bpm_x100 == BPM_UNKNOWN else bpm_x100 / 100.0
    effective_bpm = None if track_bpm is None else track_bpm * pitch_to_multiplier(pitch_raw)
    return BeatPacket(
        device_number=device_number,
        device_name=device_name,
        next_beat_ms=0 if next_beat_raw == NEXT_BEAT_UNKNOWN else next_beat_raw,
        next_bar_ms=0 if next_bar_raw == NEXT_BEAT_UNKNOWN else next_bar_raw,
        pitch_raw=pitch_raw,
        track_bpm=track_bpm,
        effective_bpm=effective_bpm,
        beat_within_bar=beat_within_bar,
    )


def parse_precise_position(data: bytes) -> PrecisePositionPacket | None:
    if len(data) < 60 or not data.startswith(PROLINK_MAGIC) or data[10] != PACKET_PRECISE_POSITION:
        return None
    device_number = data[33]
    device_name = _decode_ascii(data[11:31])
    raw_length = struct.unpack_from(">I", data, 36)[0]
    playhead_ms = struct.unpack_from(">I", data, 40)[0]
    pitch_hundredths = struct.unpack_from(">i", data, 44)[0]
    bpm_x10 = struct.unpack_from(">I", data, 56)[0]
    effective_bpm = None if bpm_x10 == PRECISE_BPM_UNKNOWN else bpm_x10 / 10.0
    # Real CDJ-3000 0x0b packets encode track length in seconds; some simulators send milliseconds.
    track_length_ms = raw_length if raw_length > 36_000 else raw_length * 1000
    return PrecisePositionPacket(
        device_number=device_number,
        device_name=device_name,
        track_length_ms=track_length_ms,
        playhead_ms=playhead_ms,
        pitch_pct=pitch_hundredths / 100.0,
        effective_bpm=effective_bpm,
    )


def parse_cdj_status(data: bytes) -> CdjStatusPacket | None:
    if len(data) < 171 or not data.startswith(PROLINK_MAGIC) or data[10] != PACKET_CDJ_STATUS:
        return None
    device_number = data[33]
    device_name = _decode_ascii(data[11:31])
    track_source_player = data[40]
    track_source_slot = data[41]
    track_type = data[42]
    rekordbox_id = struct.unpack_from(">I", data, 44)[0]
    track_number = struct.unpack_from(">H", data, 50)[0]
    play_state_1 = data[123]
    firmware_version = _decode_ascii(data[124:128])
    flags = data[137]
    play_state_2 = data[139]
    pitch_raw = struct.unpack_from(">I", data, 140)[0]
    bpm_x100 = struct.unpack_from(">H", data, 146)[0]
    play_state_3 = data[157]
    handoff_raw = data[159]
    beat_raw = struct.unpack_from(">I", data, 160)[0]
    cue_countdown = struct.unpack_from(">H", data, 164)[0]
    beat_within_bar = data[166]

    track_bpm = None if bpm_x100 == BPM_UNKNOWN else bpm_x100 / 100.0
    effective_bpm = None if track_bpm is None else track_bpm * pitch_to_multiplier(pitch_raw)
    return CdjStatusPacket(
        device_number=device_number,
        device_name=device_name,
        track_source_player=track_source_player,
        track_source_slot=track_source_slot,
        track_type=track_type,
        rekordbox_id=rekordbox_id,
        track_number=track_number,
        firmware_version=firmware_version,
        play_state_1=play_state_1,
        play_state_2=play_state_2,
        play_state_3=play_state_3,
        flags=flags,
        is_playing=bool(flags & FLAG_PLAYING),
        is_on_air=bool(flags & FLAG_ON_AIR),
        is_tempo_master=bool(flags & FLAG_MASTER),
        is_synced=bool(flags & FLAG_SYNCED),
        is_bpm_only_synced=bool(flags & FLAG_BPM_ONLY_SYNC),
        pitch_raw=pitch_raw,
        track_bpm=track_bpm,
        effective_bpm=effective_bpm,
        master_handoff=None if handoff_raw == 0xFF else handoff_raw,
        beat_number=-1 if beat_raw == BEAT_UNKNOWN else beat_raw,
        cue_countdown=cue_countdown,
        beat_within_bar=beat_within_bar,
    )


def parse_mixer_status(data: bytes) -> MixerStatusPacket | None:
    if len(data) < 56 or not data.startswith(PROLINK_MAGIC) or data[10] != PACKET_MIXER_STATUS:
        return None
    device_number = data[33]
    device_name = _decode_ascii(data[11:31])
    flags = data[39]
    pitch_raw = struct.unpack_from(">I", data, 40)[0]
    bpm_x100 = struct.unpack_from(">H", data, 46)[0]
    beat_within_bar = data[55]
    track_bpm = None if bpm_x100 == BPM_UNKNOWN else bpm_x100 / 100.0
    effective_bpm = None if track_bpm is None else track_bpm * pitch_to_multiplier(pitch_raw)
    return MixerStatusPacket(
        device_number=device_number,
        device_name=device_name,
        flags=flags,
        is_tempo_master=bool(flags & FLAG_MASTER),
        is_synced=bool(flags & FLAG_SYNCED),
        pitch_raw=pitch_raw,
        track_bpm=track_bpm,
        effective_bpm=effective_bpm,
        beat_within_bar=beat_within_bar,
    )


def parse_packet(port: int, data: bytes) -> ParsedPacket | None:
    if not data.startswith(PROLINK_MAGIC) or len(data) < 11:
        return None
    if port == PORT_DISCOVERY:
        return parse_announcement(data)
    if port == PORT_BEAT:
        ptype = data[10]
        if ptype == PACKET_BEAT:
            return parse_beat(data)
        if ptype == PACKET_PRECISE_POSITION:
            return parse_precise_position(data)
        return None
    if port == PORT_STATUS:
        ptype = data[10]
        if ptype == PACKET_CDJ_STATUS:
            return parse_cdj_status(data)
        if ptype == PACKET_MIXER_STATUS:
            return parse_mixer_status(data)
        return None
    return None


def _our_mac() -> bytes:
    """This computer's network address, or a made-up one that is the same every time.

    macOS hides the real one, and Python then invents another at each start. Decks that ask
    before accepting us could take that for a new device every time.
    """
    mac = uuid.getnode().to_bytes(6, "big")
    if mac[0] & 1:  # how Python marks an invented address
        mac = b"\x02" + hashlib.sha256(platform.node().encode()).digest()[:5]
    return mac


def build_keepalive_packet(
    device_number: int,
    ip: str,
    mac: bytes | None = None,
    device_name: str = "cube-dance",
    peer_count: int = 1,
) -> bytes:
    """Build a 54-byte passive Pro DJ Link keep-alive packet (type 0x06, UDP 50000)."""
    pkt = bytearray(54)
    pkt[0:10] = PROLINK_MAGIC
    pkt[10] = PACKET_KEEPALIVE
    pkt[11] = 0x00
    name_bytes = device_name.encode("ascii", errors="ignore")[:20]
    pkt[12 : 12 + len(name_bytes)] = name_bytes
    pkt[32] = 0x01
    pkt[33] = 0x02
    pkt[34] = 0x00
    pkt[35] = 54
    pkt[36] = device_number & 0xFF
    pkt[37] = 0x01
    if mac is None:
        node = uuid.getnode()
        mac = node.to_bytes(6, "big")
    pkt[38:44] = bytes(mac)[:6].ljust(6, b"\x00")
    try:
        pkt[44:48] = socket.inet_aton(ip)
    except OSError:
        pkt[44:48] = b"\x00\x00\x00\x00"
    pkt[48] = max(1, min(255, int(peer_count)))
    pkt[52] = 0x01  # a CDJ
    pkt[53] = 0x64  # or CDJ-3000s set to player 5 or 6 may leave the network
    return bytes(pkt)


# --- Live state & BLT-compatible projection ----------------------------------

@dataclass(frozen=True)
class PlayerState:
    number: int
    name: str = ""
    address: str = ""
    track_bpm: float | None = None
    tempo: float | None = None
    pitch_raw: int = PITCH_NEUTRAL
    pitch_pct: float = 0.0
    pitch_multiplier: float = 1.0
    is_playing: bool | None = None  # None until a CdjStatusPacket is received
    is_on_air: bool = False
    is_tempo_master: bool = False
    is_synced: bool = False
    is_bpm_only_synced: bool = False
    play_state_1: int = 0
    play_state_3: int = 0
    beat_number: int = -1
    beat_within_bar: int = 0
    next_beat_ms: int = 0  # normal-speed ms from Beat packet (0 if unknown / 0xFFFFFFFF)
    cue_countdown: int = CUE_COUNTDOWN_NONE
    track_source_player: int = 0
    track_source_slot: int = 0
    track_type: int = 0
    rekordbox_id: int = 0
    track_number: int = 0
    firmware_version: str = ""
    track_length_ms: int = 0
    position_ms: int | None = None
    last_seen: float = 0.0
    status_at: float = 0.0
    beat_at: float = 0.0
    position_at: float = 0.0
    clock: PlayClock | None = None  # smooth playhead while playing
    anchor_beat: int = 0  # beat of the bar at beat_at
    # Goes up when playback starts, seeks, loops or changes track, and never for late
    # packets. Anything scheduled ahead under an older number is void.
    transport_revision: int = 0

    @property
    def is_track_loaded(self) -> bool:
        return self.rekordbox_id > 0 or self.track_type > 0 or self.track_source_slot > 0

    @property
    def is_looping(self) -> bool:
        return self.play_state_1 == PLAY_STATE_1_LOOPING or self.play_state_3 == PLAY_STATE_3_LOOPING

    @property
    def is_paused(self) -> bool:
        return self.play_state_1 == PLAY_STATE_1_PAUSED

    @property
    def is_cued(self) -> bool:
        return self.play_state_1 == PLAY_STATE_1_CUED

    @property
    def is_searching(self) -> bool:
        return self.play_state_1 in (PLAY_STATE_1_PLATTER_SEARCH, PLAY_STATE_1_SEARCHING)

    @property
    def is_at_end(self) -> bool:
        return self.play_state_1 == PLAY_STATE_1_ENDED

    @property
    def is_playing_backwards(self) -> bool:
        return (self.is_playing is True and self.play_state_1 == PLAY_STATE_1_PLAYING
                and self.play_state_3 == PLAY_STATE_3_REVERSE)

    @property
    def is_playing_forwards(self) -> bool:
        return self.is_playing is True and not self.is_playing_backwards

    def status_fresh(self, now: float, stale_timeout: float = 2.0) -> bool:
        return self.status_at > 0.0 and (now - self.status_at) <= stale_timeout

    def beat_fresh(self, now: float, stale_timeout: float = 2.0) -> bool:
        return self.beat_at > 0.0 and (now - self.beat_at) <= stale_timeout

    def position_fresh(self, now: float, stale_timeout: float = 2.0) -> bool:
        return self.position_at > 0.0 and (now - self.position_at) <= stale_timeout

    def live_beat_phase(self, now: float | None = None, stale_timeout: float = 2.0) -> float:
        """Return continuous beat phase in ``[0.0, 1.0)`` extrapolated from the latest beat packet.

        Works in listen-only mode (beats received, ``is_playing is None``) as well as when
        status confirms playback; freezes at ``0.0`` when status explicitly says stopped or
        when beat packets go stale past ``stale_timeout``.
        """
        t = time.monotonic() if now is None else now
        if not self.beat_fresh(t, stale_timeout):
            return 0.0
        if self.status_fresh(t, stale_timeout) and self.is_playing is False:
            return 0.0
        period_s = self._beat_period()
        if period_s <= 0.0:
            return 0.0
        return (max(0.0, t - self.beat_at) / period_s) % 1.0

    def live_beat_within_bar(self, now: float, stale_timeout: float = 2.0) -> int:
        """Count beats on the local clock, so late packets can't move the dots about."""
        period_s = self._beat_period()
        stopped = self.status_fresh(now, stale_timeout) and self.is_playing is False
        if stopped or not self.beat_fresh(now, stale_timeout) or period_s <= 0 or not 1 <= self.anchor_beat <= 4:
            return self.beat_within_bar
        return (self.anchor_beat - 1 + int(max(0.0, now - self.beat_at) / period_s)) % 4 + 1

    def _beat_period(self) -> float:
        # Beat.getNextBeat() reports normal-speed (0% pitch) ms; scale by pitch_multiplier.
        if 0 < self.next_beat_ms < NEXT_BEAT_UNKNOWN and self.pitch_multiplier > 0.0:
            return (self.next_beat_ms / 1000.0) / self.pitch_multiplier
        if self.tempo and self.tempo > 0.0:
            return 60.0 / self.tempo
        return 0.0

    def live_time_ms(self, now: float | None = None, stale_timeout: float = 2.0) -> int | None:
        """Return extrapolated track playhead in ms while position telemetry is fresh."""
        if self.position_ms is None:
            return None
        t = time.monotonic() if now is None else now
        if not self.position_fresh(t, stale_timeout):
            return None
        status_ok = self.status_fresh(t, stale_timeout)
        if not status_ok or self.is_playing is not True:
            return max(0, self.position_ms)
        ms = int(round(self.clock.at(t) if self.clock else self.position_ms))
        if self.track_length_ms > 0:
            ms = min(ms, self.track_length_ms)
        return max(0, ms)

    def to_blt_dict(
        self,
        now: float | None = None,
        *,
        on_air_known: bool = True,
        stale_timeout: float = 2.0,
    ) -> dict[str, Any]:
        """Serialize to a Beat Link Trigger ``/params.json``-compatible player dictionary.

        Play state and position extrapolation expire independently after ``stale_timeout``
        without fresh status / position packets, even if keep-alive announcements continue.
        """
        t = time.monotonic() if now is None else now
        s_fresh = self.status_fresh(t, stale_timeout)
        b_fresh = self.beat_fresh(t, stale_timeout)
        p_fresh = self.position_fresh(t, stale_timeout)
        any_telemetry = s_fresh or b_fresh or p_fresh
        beat = self.live_beat_within_bar(t, stale_timeout)

        slot_name = format_source_slot(self.track_source_slot) if s_fresh else None
        is_playing = self.is_playing if s_fresh else None
        is_on_air = (self.is_on_air if on_air_known else None) if s_fresh else None
        track_loaded = self.is_track_loaded if s_fresh else None

        out: dict[str, Any] = {
            "number": self.number,
            "name": self.name,
            "address": self.address,
            "kind": device_kind(self.number),
            "beat-within-bar": (
                beat if (s_fresh or b_fresh) and 1 <= beat <= 4 else None
            ),
            "track-bpm": self.track_bpm if any_telemetry else None,
            "tempo": self.tempo if any_telemetry else None,
            "pitch": self.pitch_pct if any_telemetry else 0.0,
            "pitch-display": format_pitch(self.pitch_pct if any_telemetry else 0.0),
            "pitch-multiplier": self.pitch_multiplier if any_telemetry else 1.0,
            "is-synced": self.is_synced if s_fresh else False,
            "is-tempo-master": self.is_tempo_master if s_fresh else False,
            "beat-number": self.beat_number if s_fresh else -1,
            "beat-phase": self.live_beat_phase(t, stale_timeout),
            "cue-countdown": self.cue_countdown if s_fresh else CUE_COUNTDOWN_NONE,
            "cue-countdown-display": format_cue_countdown(self.cue_countdown if s_fresh else CUE_COUNTDOWN_NONE),
            "firmware-version": self.firmware_version,
            "rekordbox-id": self.rekordbox_id if s_fresh else 0,
            "track-number": self.track_number if s_fresh else 0,
            "track-source-player": self.track_source_player if s_fresh else 0,
            "source-slot": slot_name,
            "is-at-end": self.is_at_end if s_fresh else False,
            "is-bpm-only-synced": self.is_bpm_only_synced if s_fresh else False,
            "is-busy": False,
            "is-cued": self.is_cued if s_fresh else False,
            "is-looping": self.is_looping if s_fresh else False,
            "is-on-air": is_on_air,
            "is-paused": self.is_paused if s_fresh else False,
            "is-playing": is_playing,
            "is-playing-backwards": self.is_playing_backwards if s_fresh else False,
            "is-playing-cdj-mode": (
                self.play_state_3 == PLAY_STATE_3_FWD_CDJ if s_fresh else False
            ),
            "is-playing-forwards": self.is_playing_forwards if s_fresh else False,
            "is-playing-vinyl-mode": (
                self.play_state_3 == PLAY_STATE_3_FWD_VINYL if s_fresh else False
            ),
            "is-searching": self.is_searching if s_fresh else False,
            "is-track-loaded": track_loaded,
            "age-seconds": max(0.0, t - self.last_seen) if self.last_seen > 0 else None,
        }
        if s_fresh and self.is_track_loaded:
            track: dict[str, Any] = {
                "id": self.rekordbox_id,
                "slot": slot_name,
                "type": format_track_type(self.track_type),
            }
            if self.track_length_ms > 0:
                track["duration"] = self.track_length_ms // 1000
            if self.track_bpm is not None:
                track["starting-tempo"] = self.track_bpm
            out["track"] = track
        played_ms = self.live_time_ms(t, stale_timeout)
        if played_ms is not None:
            out["time-played"] = format_time_ms(played_ms)
            if self.track_length_ms > 0:
                remain_ms = max(0, self.track_length_ms - played_ms)
                out["time-remaining"] = format_time_ms(remain_ms)
        return out


@dataclass(frozen=True)
class LinkSnapshot:
    players: dict[int, PlayerState]
    master: int | None
    active_player: int | None
    packet_count: int
    last_packet_at: float
    stale: bool
    errors: dict[int, str]
    mixers: dict[int, PlayerState] = None  # type: ignore[assignment]
    on_air_known: bool = False
    stale_timeout: float = 2.0

    def __post_init__(self) -> None:
        if self.mixers is None:
            object.__setattr__(self, "mixers", {})

    def to_blt_params(self, now: float | None = None) -> dict[str, Any]:
        """Return a Beat Link Trigger ``/params.json``-compatible top-level dictionary."""
        t = time.monotonic() if now is None else now
        players_map = {
            str(num): st.to_blt_dict(t, on_air_known=self.on_air_known, stale_timeout=self.stale_timeout)
            for num, st in sorted(self.players.items())
        }
        result: dict[str, Any] = {"players": players_map}
        if self.mixers:
            result["mixers"] = {
                str(num): st.to_blt_dict(t, on_air_known=True, stale_timeout=self.stale_timeout)
                for num, st in sorted(self.mixers.items())
            }
        if self.master is not None and str(self.master) in players_map:
            result["master"] = players_map[str(self.master)]
        return result


# --- State reducer (pure, testable without sockets) --------------------------

class LinkStateStore:
    """Thread-safe reducer turning Pro DJ Link UDP packets into live player snapshots."""

    def __init__(self, device_timeout: float = 10.0, stale_timeout: float = 2.0) -> None:
        self.device_timeout = float(device_timeout)
        self.stale_timeout = float(stale_timeout)
        self._lock = threading.Lock()
        self._players: dict[int, PlayerState] = {}
        self._mixers: dict[int, PlayerState] = {}
        self._on_air_seen_at: float = 0.0
        self._packet_count = 0
        self._last_packet_at = 0.0
        self._last_telemetry_at = 0.0

    def apply(
        self,
        packet: ParsedPacket,
        addr: str = "",
        now: float | None = None,
    ) -> PlayerState:
        t = time.monotonic() if now is None else now
        num = packet.device_number
        with self._lock:
            self._packet_count += 1
            self._last_packet_at = t
            if not isinstance(packet, AnnouncementPacket):
                self._last_telemetry_at = t

            if isinstance(packet, MixerStatusPacket) or device_kind(num) == "mixers":
                cur_m = self._mixers.get(num) or PlayerState(number=num)
                name = packet.device_name or cur_m.name
                address = addr or cur_m.address
                if isinstance(packet, AnnouncementPacket):
                    nxt_m = replace(
                        cur_m,
                        name=name,
                        address=packet.ip if packet.ip and packet.ip != "0.0.0.0" else address,
                        last_seen=t,
                    )
                elif isinstance(packet, MixerStatusPacket):
                    nxt_m = replace(
                        cur_m,
                        name=name,
                        address=address,
                        track_bpm=packet.track_bpm if packet.track_bpm is not None else cur_m.track_bpm,
                        tempo=packet.effective_bpm if packet.effective_bpm is not None else cur_m.tempo,
                        pitch_raw=packet.pitch_raw,
                        pitch_pct=pitch_to_percentage(packet.pitch_raw),
                        pitch_multiplier=pitch_to_multiplier(packet.pitch_raw),
                        is_tempo_master=packet.is_tempo_master,
                        is_synced=packet.is_synced,
                        beat_within_bar=packet.beat_within_bar or cur_m.beat_within_bar,
                        last_seen=t,
                        status_at=t,
                    )
                else:
                    nxt_m = replace(cur_m, name=name, address=address, last_seen=t)
                self._mixers[num] = nxt_m
                return nxt_m

            cur = self._players.get(num) or PlayerState(number=num)
            name = packet.device_name or cur.name
            address = addr or cur.address

            if isinstance(packet, AnnouncementPacket):
                nxt = replace(
                    cur,
                    name=name,
                    address=packet.ip if packet.ip and packet.ip != "0.0.0.0" else address,
                    last_seen=t,
                )
            elif isinstance(packet, BeatPacket):
                pitch_pct = pitch_to_percentage(packet.pitch_raw)
                pitch_mult = pitch_to_multiplier(packet.pitch_raw)
                # Beats share the positions' delays. Use the lateness just measured, and
                # if this one leads a clump, keep the current beat clock running instead.
                beat_at, anchor = t, packet.beat_within_bar
                if cur.clock is not None:
                    if t - cur.clock.last_at < 0.06:
                        beat_at = t - cur.clock.late
                    elif t - cur.beat_at < 1.5:
                        beat_at, anchor = cur.beat_at, cur.anchor_beat
                kept = beat_at == cur.beat_at
                nxt = replace(
                    cur,
                    name=name,
                    address=address,
                    pitch_raw=packet.pitch_raw,
                    pitch_pct=pitch_pct,
                    pitch_multiplier=pitch_mult,
                    track_bpm=packet.track_bpm if packet.track_bpm is not None else cur.track_bpm,
                    tempo=packet.effective_bpm if packet.effective_bpm is not None else cur.tempo,
                    beat_within_bar=packet.beat_within_bar or cur.beat_within_bar,
                    next_beat_ms=cur.next_beat_ms if kept else packet.next_beat_ms,
                    last_seen=t,
                    beat_at=beat_at,
                    anchor_beat=anchor,
                )
            elif isinstance(packet, PrecisePositionPacket):
                pitch_mult = 1.0 + packet.pitch_pct / 100.0
                clock = None
                if cur.is_playing is True and cur.status_fresh(t, self.stale_timeout):
                    rate = 1000.0 * pitch_mult * (-1 if cur.is_playing_backwards else 1)
                    clock = (cur.clock.report(t, packet.playhead_ms, rate) if cur.clock
                             else PlayClock.start(t, packet.playhead_ms, rate))
                # This BPM has one decimal and would flicker against the status packets' two.
                # Keep it only when it says something else, such as a new track's tempo.
                tempo = packet.effective_bpm if packet.effective_bpm is not None else cur.tempo
                if tempo and cur.track_bpm and abs(cur.track_bpm * pitch_mult - tempo) < 0.11:
                    tempo = cur.track_bpm * pitch_mult
                moved = clock.moves - cur.clock.moves if clock and cur.clock else 0
                nxt = replace(
                    cur,
                    name=name,
                    address=address,
                    track_length_ms=packet.track_length_ms or cur.track_length_ms,
                    position_ms=packet.playhead_ms,
                    pitch_pct=packet.pitch_pct,
                    pitch_multiplier=pitch_mult,
                    tempo=tempo,
                    last_seen=t,
                    position_at=t,
                    clock=clock,
                    transport_revision=cur.transport_revision + moved,
                )
            else:  # CdjStatusPacket
                if packet.is_on_air:
                    self._on_air_seen_at = t
                pitch_pct = pitch_to_percentage(packet.pitch_raw)
                pitch_mult = pitch_to_multiplier(packet.pitch_raw)
                pos_ms = cur.position_ms
                pos_at = cur.position_at
                if packet.rekordbox_id != cur.rekordbox_id and packet.rekordbox_id != 0:
                    pos_ms = None
                    pos_at = 0.0
                loaded = (packet.rekordbox_id, packet.track_source_player, packet.track_source_slot) != (
                    cur.rekordbox_id, cur.track_source_player, cur.track_source_slot)
                started = packet.is_playing and cur.is_playing is not True
                clock = cur.clock if packet.is_playing and pos_ms is not None else None
                if packet.is_playing and pos_ms is not None and clock is None:
                    # Playback has just started from a standstill.
                    back = (packet.play_state_1 == PLAY_STATE_1_PLAYING
                            and packet.play_state_3 == PLAY_STATE_3_REVERSE)
                    clock = PlayClock.start(t, pos_ms, 1000.0 * pitch_mult * (-1 if back else 1))
                nxt = replace(
                    cur,
                    name=name,
                    address=address,
                    track_bpm=packet.track_bpm if packet.track_bpm is not None else cur.track_bpm,
                    tempo=packet.effective_bpm if packet.effective_bpm is not None else cur.tempo,
                    pitch_raw=packet.pitch_raw,
                    pitch_pct=pitch_pct,
                    pitch_multiplier=pitch_mult,
                    is_playing=packet.is_playing,
                    is_on_air=packet.is_on_air,
                    is_tempo_master=packet.is_tempo_master,
                    is_synced=packet.is_synced,
                    is_bpm_only_synced=packet.is_bpm_only_synced,
                    play_state_1=packet.play_state_1,
                    play_state_3=packet.play_state_3,
                    beat_number=packet.beat_number,
                    beat_within_bar=packet.beat_within_bar or cur.beat_within_bar,
                    cue_countdown=packet.cue_countdown,
                    track_source_player=packet.track_source_player,
                    track_source_slot=packet.track_source_slot,
                    track_type=packet.track_type,
                    rekordbox_id=packet.rekordbox_id,
                    track_number=packet.track_number,
                    firmware_version=packet.firmware_version or cur.firmware_version,
                    position_ms=pos_ms,
                    position_at=pos_at,
                    clock=clock,
                    transport_revision=cur.transport_revision + (loaded or started),
                    last_seen=t,
                    status_at=t,
                )
            self._players[num] = nxt
            return nxt

    def prune(self, now: float | None = None) -> None:
        t = time.monotonic() if now is None else now
        with self._lock:
            for table in (self._players, self._mixers):
                expired = [n for n, st in table.items() if (t - st.last_seen) > self.device_timeout]
                for n in expired:
                    del table[n]

    def snapshot(
        self,
        now: float | None = None,
        errors: dict[int, str] | None = None,
    ) -> LinkSnapshot:
        t = time.monotonic() if now is None else now
        st_timeout = self.stale_timeout
        with self._lock:
            live = {
                n: st
                for n, st in self._players.items()
                if (t - st.last_seen) <= self.device_timeout
            }
            live_mixers = {
                n: st
                for n, st in self._mixers.items()
                if (t - st.last_seen) <= self.device_timeout
            }
            on_air_known = bool(live_mixers) or (
                self._on_air_seen_at > 0.0 and (t - self._on_air_seen_at) <= self.device_timeout
            )
            packet_count = self._packet_count
            last_packet_at = self._last_packet_at
            last_telemetry_at = self._last_telemetry_at

        fresh_status = {n: st for n, st in live.items() if st.status_fresh(t, st_timeout)}
        fresh_beats = {n: st for n, st in live.items() if st.beat_fresh(t, st_timeout)}
        master = next((n for n, st in sorted(fresh_status.items()) if st.is_tempo_master), None)
        active = (
            next((n for n, st in sorted(fresh_status.items()) if on_air_known and st.is_on_air and st.is_playing), None)
            or (master if (master is not None and fresh_status[master].is_playing) else None)
            or next((n for n, st in sorted(fresh_status.items()) if st.is_playing), None)
            or next((n for n, st in sorted(fresh_status.items()) if on_air_known and st.is_on_air), None)
            or master
            or next(iter(sorted(fresh_beats)), None)
        )
        # Telemetry staleness is based on status/beat/position packets, not keep-alive announcements alone.
        stale = (last_telemetry_at <= 0.0) or ((t - last_telemetry_at) > st_timeout)
        return LinkSnapshot(
            players=live,
            master=master,
            active_player=active,
            packet_count=packet_count,
            last_packet_at=last_packet_at,
            stale=stale,
            errors=dict(errors or {}),
            mixers=live_mixers,
            on_air_known=on_air_known,
            stale_timeout=st_timeout,
        )


# --- Live UDP receiver -------------------------------------------------------

class DirectLinkReceiver:
    """In-process Pro DJ Link UDP receiver — drops Beat Link Trigger and HTTP polling."""

    def __init__(
        self,
        *,
        bind_address: str = "",
        ports: tuple[int, int, int] = PORTS,
        announce: bool = False,
        virtual_player: int = 7,
        device_name: str = "cube-dance",
        broadcast_address: str | None = None,
        subnet_prefix: int = 24,
        announce_interval: float = 1.5,
        device_timeout: float = 10.0,
        stale_timeout: float = 2.0,
        on_beat: Callable[[PlayerState, BeatPacket], None] | None = None,
        on_status: Callable[[PlayerState, CdjStatusPacket], None] | None = None,
        on_update: Callable[[PlayerState, ParsedPacket], None] | None = None,
    ) -> None:
        self.bind_address = bind_address
        self.ports = tuple(ports)
        self.announce = bool(announce)
        self.virtual_player = int(virtual_player)
        self.device_name = device_name[:20]
        self.broadcast_address = broadcast_address
        self.subnet_prefix = int(subnet_prefix)
        self.announce_interval = float(announce_interval)
        self.store = LinkStateStore(device_timeout=device_timeout, stale_timeout=stale_timeout)
        self.on_beat = on_beat
        self.on_status = on_status
        self.on_update = on_update

        self.errors: dict[int, str] = {}
        self.bound_ports: dict[int, int] = {}
        self._sockets: dict[socket.socket, int] = {}
        self._announce_sock: socket.socket | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._mac = _our_mac()
        self._last_peer_ip: str = ""
        self._peer_ips: set[str] = set()
        self._local_ip: str = ""

    @property
    def active(self) -> bool:
        return bool(self._sockets) and not self._stop.is_set()

    def _socket_bind_host(self) -> str:
        # Binding to a non-loopback unicast IP drops broadcast packets on macOS/Linux.
        # Bind to all interfaces and filter incoming packets by subnet instead.
        if self.bind_address == "127.0.0.1":
            return "127.0.0.1"
        return ""

    def _accept_source_ip(self, src_ip: str) -> bool:
        if not self.bind_address or self.bind_address in ("0.0.0.0", ""):
            return True
        if self.bind_address == "127.0.0.1":
            return src_ip == "127.0.0.1"
        return _same_subnet(self.bind_address, src_ip, self.subnet_prefix)

    def start(self) -> None:
        """Bind UDP sockets and start the background receiver thread (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self.errors.clear()
        self.bound_ports.clear()
        self._bind()
        self._thread = threading.Thread(target=self._loop, name="cube-dj-link-udp", daemon=True)
        self._thread.start()

    def _bind(self) -> None:
        """Open every port not held yet. Tried again later if another program has one."""
        bind_host = self._socket_bind_host()
        logical_ports = (PORT_DISCOVERY, PORT_BEAT, PORT_STATUS)
        for logical, actual in zip(logical_ports, self.ports):
            if logical in self.bound_ports:
                continue
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                # Fail loudly on port clashes instead of silently splitting unicast status packets:
                # Windows uses SO_EXCLUSIVEADDRUSE; POSIX uses SO_REUSEADDR without SO_REUSEPORT.
                if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                else:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                sock.bind((bind_host, actual))
                sock.setblocking(False)
                self._sockets[sock] = logical
                self.bound_ports[logical] = sock.getsockname()[1]
                if logical == PORT_DISCOVERY:
                    self._announce_sock = sock
                self.errors.pop(logical, None)
            except OSError as exc:
                self.errors[logical] = str(exc)
                sock.close()

    def close(self) -> None:
        """Stop the background receiver thread and close all sockets."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)
        self._thread = None
        for sock in list(self._sockets):
            try:
                sock.close()
            except OSError:
                pass
        self._sockets.clear()
        self._announce_sock = None

    def __enter__(self) -> DirectLinkReceiver:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def snapshot(self, now: float | None = None) -> LinkSnapshot:
        return self.store.snapshot(now=now, errors=self.errors)

    def params(self, now: float | None = None) -> dict[str, Any]:
        """Return a Beat Link Trigger ``/params.json``-compatible dict directly from memory."""
        return self.snapshot(now=now).to_blt_params(now=now)

    def virtual_number(self) -> int:
        """The player number this app uses on the network."""
        return self._choose_virtual_player(time.monotonic())

    def _choose_virtual_player(self, now: float) -> int:
        snap = self.store.snapshot(now=now)
        used = set(snap.players)
        if self.virtual_player not in used:
            return self.virtual_player
        for candidate in VIRTUAL_PLAYER_CANDIDATES:
            if candidate not in used:
                return candidate
        return self.virtual_player

    def _resolve_announce_target(self) -> tuple[str, str]:
        """Resolve (local_ip, broadcast_ip) dynamically from active LINK traffic or bind filter."""
        if self.bind_address and self.bind_address not in ("0.0.0.0", ""):
            local_ip = self.bind_address
        elif self._last_peer_ip:
            local_ip = _interface_for(self._last_peer_ip)[0] or _route_local_ip(self._last_peer_ip) or self._local_ip or "127.0.0.1"
        else:
            local_ip = _route_local_ip("192.0.2.1") or "127.0.0.1"
        self._local_ip = local_ip
        if self.broadcast_address:
            bcast = self.broadcast_address
        elif local_ip == "127.0.0.1":
            bcast = "127.0.0.1"
        else:
            bcast = _subnet_broadcast(local_ip, self.subnet_prefix)
        return local_ip, bcast

    def _send_keepalive(self, now: float) -> None:
        sock = self._announce_sock
        if not self.announce or sock is None:
            return
        local_ip, bcast = self._resolve_announce_target()
        vnum = self._choose_virtual_player(now)
        peers = max(1, len(self.store.snapshot(now=now).players) + 1)
        pkt = build_keepalive_packet(
            device_number=vnum,
            ip=local_ip,
            mac=self._mac,
            device_name=self.device_name,
            peer_count=peers,
        )
        dest_port = self.bound_ports.get(PORT_DISCOVERY, PORT_DISCOVERY)
        try:
            if sys.platform == "darwin":  # else a 169.254 broadcast can leave by Wi-Fi
                sock.setsockopt(socket.IPPROTO_IP, 25, _interface_for(local_ip)[1])  # IP_BOUND_IF, 0 for any
            sock.sendto(pkt, (bcast, dest_port))
        except OSError:
            pass

    def _is_self_packet(self, parsed: ParsedPacket) -> bool:
        return (
            isinstance(parsed, AnnouncementPacket)
            and parsed.device_name == self.device_name
            and parsed.mac == self._mac
        )

    def _loop(self) -> None:
        last_announce = 0.0
        last_prune = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            if self.announce and (now - last_announce) >= self.announce_interval:
                self._send_keepalive(now)
                last_announce = now
            if (now - last_prune) >= 2.0:
                self.store.prune(now)
                if self.errors:
                    self._bind()
                last_prune = now

            socks = list(self._sockets)
            if not socks:
                self._stop.wait(0.1)
                continue
            try:
                readable, _, _ = select.select(socks, [], [], 0.05)
            except (OSError, ValueError):
                if self._stop.is_set():
                    break
                continue

            recv_time = time.monotonic()
            for sock in readable:
                logical_port = self._sockets.get(sock)
                if logical_port is None:
                    continue
                while True:
                    try:
                        data, (src_ip, _src_port) = sock.recvfrom(2048)
                    except BlockingIOError:
                        break
                    except OSError:
                        break
                    if not self._accept_source_ip(src_ip):
                        continue
                    try:
                        parsed = parse_packet(logical_port, data)
                    except Exception:  # whatever it was, the next packet may be fine
                        continue
                    if parsed is None or self._is_self_packet(parsed):
                        continue
                    if src_ip and src_ip != "0.0.0.0":
                        # Packets alternate between decks, so only an address never seen
                        # before may bring the next announcement forward.
                        self._last_peer_ip = src_ip
                        if src_ip not in self._peer_ips:
                            self._peer_ips.add(src_ip)
                            last_announce = 0.0
                    try:
                        state = self.store.apply(parsed, addr=src_ip, now=recv_time)
                    except Exception:
                        continue
                    if isinstance(parsed, BeatPacket) and self.on_beat is not None:
                        try:
                            self.on_beat(state, parsed)
                        except Exception:
                            pass
                    elif isinstance(parsed, CdjStatusPacket) and self.on_status is not None:
                        try:
                            self.on_status(state, parsed)
                        except Exception:
                            pass
                    if self.on_update is not None:
                        try:
                            self.on_update(state, parsed)
                        except Exception:
                            pass


# --- Standalone CLI diagnostic -----------------------------------------------

def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if reconf is not None:
            try:
                reconf(errors="replace")
            except Exception:
                pass

    parser = argparse.ArgumentParser(
        prog="python -m cube_dance.dj_link_udp",
        description="Standalone direct Pro DJ Link UDP listener (ports 50000-50002).",
    )
    parser.add_argument("--bind", default="", help="Local IPv4 adapter subnet filter (default: all).")
    parser.add_argument("--announce", action="store_true", help="Opt in to broadcasting virtual CDJ keep-alive packets (for real CDJs).")
    parser.add_argument("--player", type=int, default=7, help="Virtual CDJ player number when announcing (default 7).")
    parser.add_argument("--seconds", type=float, default=0.0, help="Stop after N seconds (0 = run until Ctrl+C).")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print BLT-compatible params JSON snapshots.")
    ns = parser.parse_args(argv)

    with DirectLinkReceiver(
        bind_address=ns.bind,
        announce=ns.announce,
        virtual_player=ns.player,
    ) as rx:
        if rx.errors:
            print(f"Port bind errors: {rx.errors}", file=sys.stderr, flush=True)
        print(f"Listening directly on UDP {sorted(rx.bound_ports.values())} (announce={ns.announce})", flush=True)
        end = (time.monotonic() + ns.seconds) if ns.seconds > 0 else None
        try:
            while end is None or time.monotonic() < end:
                time.sleep(0.5)
                snap = rx.snapshot()
                if ns.as_json:
                    print(json.dumps(snap.to_blt_params(), sort_keys=True), flush=True)
                elif snap.players:
                    parts = []
                    for num, p in sorted(snap.players.items()):
                        bpm = f"{p.tempo:.2f}" if p.tempo is not None else "--"
                        air = ("ON-AIR" if p.is_on_air else "off") if snap.on_air_known else "air=?"
                        play = "PLAY" if p.is_playing is True else ("STOP" if p.is_playing is False else "BEAT")
                        parts.append(f"P{num}({p.name}) {bpm} BPM {play} {air} beat={p.beat_number}")
                    print(" | ".join(parts), flush=True)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
