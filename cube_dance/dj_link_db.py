"""Pure-Python Pioneer Pro DJ Link TCP dbserver metadata & waveform client.

Fills the metadata and waveform gap for ``--dj-link-udp`` without requiring Java or
Beat Link Trigger. Pioneer's UDP packets (50000-50002) only carry numeric ``rekordbox_id``,
source player, and media slot; track titles, artists, genres, keys, and color/monochrome
waveforms are served by each CDJ's TCP ``dbserver`` (discovered via TCP port 12523).

Wire protocol verified against Deep Symmetry's Beat Link 7.0.1:
- Portmapper query on TCP port 12523: ``00 00 00 0f`` + ``b"RemoteDBServer\\x00"`` -> uint16 BE port.
- dbserver framing: magic ``0x872349ae``, tx_id, uint16 msg_type, uint8 arg_count, 12-byte
  arg-tag table, followed by typed fields (``0x0f``/``0x10``/``0x11`` ints, ``0x14`` binary,
  ``0x26`` UTF-16BE null-terminated strings).
- Metadata: ``REKORDBOX_METADATA_REQ (0x2002)`` / ``UNANALYZED_METADATA_REQ (0x2202)`` +
  ``RENDER_MENU_REQ (0x3000)`` -> ``MENU_ITEM (0x4101)`` rows.
- Waveforms: NXS2 color ``ANLZ_TAG_REQ (0x2c04)`` (``PWV4`` preview / ``PWV5`` detail,
  28 leading dbserver header bytes) with fallback to monochrome ``WAVE_PREVIEW_REQ (0x2004)``
  and ``WAVE_DETAIL_REQ (0x2904)`` (19 leading header bytes).

All TCP queries run off the render/UDP threads on a single background worker with per-track
LRU caching and negative-cache backoff for hosts without a dbserver.
"""

from __future__ import annotations

import queue
import socket
import struct
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any

from PIL import Image, ImageDraw

from .song import (
    BeatGrid,
    Cue,
    Structure,
    parse_beat_grid,
    parse_cues,
    parse_extended_cues,
    parse_structure,
)

PORTMAPPER_PORT = 12523
PORTMAPPER_QUERY = b"\x00\x00\x00\x0fRemoteDBServer\x00"

MESSAGE_START = 0x872349AE
TX_SETUP = 0xFFFFFFFE

# Field wire tags
TAG_INT1 = 0x0F
TAG_INT2 = 0x10
TAG_INT4 = 0x11
TAG_BINARY = 0x14
TAG_STRING = 0x26

# Argument-type tag codes inside the 12-byte BinaryField tag table
ARG_TAG_STRING = 0x02
ARG_TAG_BINARY = 0x03
ARG_TAG_INT1 = 0x04
ARG_TAG_INT2 = 0x05
ARG_TAG_INT4 = 0x06

# Message types (Message.KnownType)
MSG_SETUP_REQ = 0x0000
MSG_INVALID_DATA = 0x0001
MSG_TEARDOWN_REQ = 0x0100
MSG_REKORDBOX_METADATA_REQ = 0x2002
MSG_WAVE_PREVIEW_REQ = 0x2004
MSG_CUE_LIST_REQ = 0x2104
MSG_UNANALYZED_METADATA_REQ = 0x2202
MSG_BEAT_GRID_REQ = 0x2204
MSG_WAVE_DETAIL_REQ = 0x2904
MSG_CUE_LIST_EXT_REQ = 0x2B04
MSG_ANLZ_TAG_REQ = 0x2C04
MSG_RENDER_MENU_REQ = 0x3000
MSG_MENU_AVAILABLE = 0x4000
MSG_MENU_HEADER = 0x4001
MSG_UNAVAILABLE = 0x4003
MSG_MENU_ITEM = 0x4101
MSG_MENU_FOOTER = 0x4201
MSG_WAVE_PREVIEW = 0x4402
MSG_BEAT_GRID = 0x4602
MSG_CUE_LIST = 0x4702
MSG_WAVE_DETAIL = 0x4A02
MSG_CUE_LIST_EXT = 0x4E02
MSG_ANLZ_TAG = 0x4F02

# Menu identifiers
MENU_MAIN = 0x01
MENU_TRACK_INFO = 0x03
MENU_DATA = 0x08

# ANLZ tag / file type constants (FourCC packed big-endian as uint32)
ANLZ_TAG_COLOR_PREVIEW = 0x34565750  # "4VWP" -> PWV4
ANLZ_TAG_COLOR_DETAIL = 0x35565750   # "5VWP" -> PWV5
ANLZ_TAG_SONG_STRUCTURE = 0x49535350  # "ISSP" -> PSSI
ANLZ_FILE_EXT = 0x00545845           # "TXE"  -> .EXT

LEADING_COLOR_JUNK_BYTES = 28
LEADING_BLUE_DETAIL_JUNK_BYTES = 19

# Menu item types (Message.MenuItemType)
ITEM_ALBUM = 0x0002
ITEM_TITLE = 0x0004
ITEM_GENRE = 0x0006
ITEM_ARTIST = 0x0007
ITEM_RATING = 0x000A
ITEM_DURATION = 0x000B
ITEM_TEMPO = 0x000D
ITEM_LABEL = 0x000E
ITEM_KEY = 0x000F
ITEM_YEAR = 0x0011
ITEM_COMMENT = 0x0023
ITEM_ORIGINAL_ARTIST = 0x0028
ITEM_REMIXER = 0x0029
ITEM_DATE_ADDED = 0x002E

_BLUE_DETAIL_COLORS = (
    (0, 104, 144),
    (0, 128, 168),
    (0, 152, 192),
    (0, 184, 216),
    (56, 200, 224),
    (112, 216, 232),
    (160, 220, 232),
    (200, 224, 232),
)

_BLUE_PREVIEW_COLORS = (
    (43, 89, 255),
    (53, 118, 255),
    (66, 148, 255),
    (79, 178, 255),
    (92, 204, 255),
    (104, 226, 250),
    (116, 246, 244),
    (180, 252, 250),
)


# --- Binary framing ----------------------------------------------------------

@dataclass(frozen=True)
class DbField:
    tag: int
    value: int | bytes | str


@dataclass(frozen=True)
class DbMessage:
    tx_id: int
    msg_type: int
    args: tuple[DbField, ...]


def int1(value: int) -> DbField:
    return DbField(TAG_INT1, value & 0xFF)


def int2(value: int) -> DbField:
    return DbField(TAG_INT2, value & 0xFFFF)


def int4(value: int) -> DbField:
    return DbField(TAG_INT4, value & 0xFFFFFFFF)


def binary_field(data: bytes) -> DbField:
    return DbField(TAG_BINARY, bytes(data))


def string_field(text: str) -> DbField:
    return DbField(TAG_STRING, str(text))


def build_rmst(player: int, menu: int, slot: int, track_type: int = 1) -> DbField:
    return int4(((player & 0xFF) << 24) | ((menu & 0xFF) << 16) | ((slot & 0xFF) << 8) | (track_type & 0xFF))


def encode_field(field: DbField) -> bytes:
    if field.tag == TAG_INT1:
        return struct.pack(">BB", TAG_INT1, int(field.value) & 0xFF)
    if field.tag == TAG_INT2:
        return struct.pack(">BH", TAG_INT2, int(field.value) & 0xFFFF)
    if field.tag == TAG_INT4:
        return struct.pack(">BI", TAG_INT4, int(field.value) & 0xFFFFFFFF)
    if field.tag == TAG_BINARY:
        raw = bytes(field.value)
        return struct.pack(">BI", TAG_BINARY, len(raw)) + raw
    if field.tag == TAG_STRING:
        encoded = (str(field.value) + "\x00").encode("utf-16-be")
        return struct.pack(">BI", TAG_STRING, len(encoded) // 2) + encoded
    raise ValueError(f"Unsupported dbserver field tag: 0x{field.tag:02x}")


def _arg_type_code(tag: int) -> int:
    if tag == TAG_INT1:
        return ARG_TAG_INT1
    if tag == TAG_INT2:
        return ARG_TAG_INT2
    if tag == TAG_INT4:
        return ARG_TAG_INT4
    if tag == TAG_BINARY:
        return ARG_TAG_BINARY
    if tag == TAG_STRING:
        return ARG_TAG_STRING
    raise ValueError(f"Unsupported dbserver field tag: 0x{tag:02x}")


def encode_message(tx_id: int, msg_type: int, *args: DbField) -> bytes:
    if len(args) > 12:
        raise ValueError("dbserver messages support at most 12 arguments")
    tag_table = bytearray(12)
    for idx, field in enumerate(args):
        tag_table[idx] = _arg_type_code(field.tag)
    parts = [
        encode_field(int4(MESSAGE_START)),
        encode_field(int4(tx_id)),
        encode_field(int2(msg_type)),
        encode_field(int1(len(args))),
        encode_field(binary_field(bytes(tag_table))),
    ]
    for field in args:
        parts.append(encode_field(field))
    return b"".join(parts)


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < count:
        chunk = sock.recv(count - len(chunks))
        if not chunk:
            raise EOFError("dbserver connection closed")
        chunks.extend(chunk)
    return bytes(chunks)


def read_field(sock: socket.socket, max_bytes: int = 2_000_000) -> DbField:
    tag = _recv_exact(sock, 1)[0]
    if tag == TAG_INT1:
        return DbField(TAG_INT1, _recv_exact(sock, 1)[0])
    if tag == TAG_INT2:
        return DbField(TAG_INT2, struct.unpack(">H", _recv_exact(sock, 2))[0])
    if tag == TAG_INT4:
        return DbField(TAG_INT4, struct.unpack(">I", _recv_exact(sock, 4))[0])
    if tag == TAG_BINARY:
        length = struct.unpack(">I", _recv_exact(sock, 4))[0]
        if length > max_bytes:
            raise ValueError(f"Oversized dbserver binary field ({length} bytes)")
        return DbField(TAG_BINARY, _recv_exact(sock, length))
    if tag == TAG_STRING:
        units = struct.unpack(">I", _recv_exact(sock, 4))[0]
        byte_len = units * 2
        if byte_len > max_bytes:
            raise ValueError(f"Oversized dbserver string field ({byte_len} bytes)")
        raw = _recv_exact(sock, byte_len)
        text = raw.decode("utf-16-be", errors="replace").rstrip("\x00")
        return DbField(TAG_STRING, text)
    raise ValueError(f"Unknown dbserver field tag: 0x{tag:02x}")


def read_message(sock: socket.socket) -> DbMessage:
    magic = read_field(sock)
    if magic.tag != TAG_INT4 or magic.value != MESSAGE_START:
        raise ValueError(f"Invalid dbserver magic field: {magic!r}")
    tx = read_field(sock)
    mtype = read_field(sock)
    acount = read_field(sock)
    _tag_table = read_field(sock)
    if not isinstance(acount.value, int) or acount.value > 12:
        raise ValueError(f"Invalid dbserver argument count: {acount!r}")
    args = tuple(read_field(sock) for _ in range(acount.value))
    return DbMessage(tx_id=int(tx.value), msg_type=int(mtype.value), args=args)


# --- Metadata & waveform models ----------------------------------------------

@dataclass(frozen=True)
class TrackMeta:
    title: str = ""
    artist: str = ""
    album: str = ""
    genre: str = ""
    key: str = ""
    label: str = ""
    comment: str = ""
    date_added: str = ""
    year: int | None = None
    duration: int | None = None  # seconds
    tempo: float | None = None   # starting BPM

    def to_blt_track(self, rekordbox_id: int = 0, slot: str = "", track_type: str = "") -> dict[str, Any]:
        out: dict[str, Any] = {}
        if rekordbox_id > 0:
            out["id"] = rekordbox_id
        if slot:
            out["slot"] = slot
        if track_type:
            out["type"] = track_type
        if self.title:
            out["title"] = self.title
        if self.artist:
            out["artist"] = self.artist
        if self.album:
            out["album"] = self.album
        if self.genre:
            out["genre"] = self.genre
        if self.key:
            out["key"] = self.key
        if self.label:
            out["label"] = self.label
        if self.comment:
            out["comment"] = self.comment
        if self.date_added:
            out["date"] = self.date_added
        if self.year is not None:
            out["year"] = self.year
        if self.duration is not None:
            out["duration"] = self.duration
        if self.tempo is not None:
            out["starting-tempo"] = self.tempo
        return out


@dataclass(frozen=True)
class WaveformData:
    data: bytes
    is_color: bool
    is_detail: bool


@dataclass(frozen=True)
class TrackBundle:
    meta: TrackMeta | None = None
    preview: WaveformData | None = None
    detail: WaveformData | None = None
    # Fetched after the rest, so they never hold up a title or waveform.
    grid: BeatGrid | None = None
    cues: tuple[Cue, ...] = ()
    structure: Structure | None = None


def parse_menu_items(items: list[DbMessage]) -> TrackMeta:
    title = artist = album = genre = key = label = comment = date_added = ""
    year: int | None = None
    duration: int | None = None
    tempo: float | None = None

    for item in items:
        if item.msg_type != MSG_MENU_ITEM or len(item.args) < 7:
            continue
        kind = item.args[6].value
        item_type = kind & 0xFFFF if isinstance(kind, int) else 0  # CDJ-3000s fill the high bytes too
        num_val = item.args[1].value if isinstance(item.args[1].value, int) else 0
        str_val = item.args[3].value.strip() if isinstance(item.args[3].value, str) else ""
        if item_type == ITEM_TITLE and str_val:
            title = str_val
        elif item_type == ITEM_ARTIST and str_val:
            artist = str_val
        elif item_type == ITEM_ALBUM and str_val:
            album = str_val
        elif item_type == ITEM_GENRE and str_val:
            genre = str_val
        elif item_type == ITEM_KEY and str_val:
            key = str_val
        elif item_type == ITEM_LABEL and str_val:
            label = str_val
        elif item_type == ITEM_COMMENT and str_val:
            comment = str_val
        elif item_type == ITEM_DATE_ADDED and str_val:
            date_added = str_val
        elif item_type == ITEM_YEAR and 1000 <= num_val <= 9999:
            year = num_val
        elif item_type == ITEM_DURATION and num_val > 0:
            duration = num_val
        elif item_type == ITEM_TEMPO and num_val > 0:
            tempo = num_val / 100.0

    return TrackMeta(
        title=title,
        artist=artist,
        album=album,
        genre=genre,
        key=key,
        label=label,
        comment=comment,
        date_added=date_added,
        year=year,
        duration=duration,
        tempo=tempo,
    )


# --- Native Pillow waveform rendering ----------------------------------------

def _scale_color(rgb: tuple[int, int, int], factor: float) -> tuple[int, int, int, int]:
    return (
        max(0, min(255, int(rgb[0] * factor))),
        max(0, min(255, int(rgb[1] * factor))),
        max(0, min(255, int(rgb[2] * factor))),
        255,
    )


def render_waveform_preview(
    wf: WaveformData,
    size: tuple[int, int] = (408, 56),
    elapsed_s: float | None = None,
    duration_s: float | None = None,
) -> Image.Image | None:
    """Render a Pioneer waveform overview (color PWV4 or blue monochrome) into RGBA."""
    w, h = size
    raw = wf.data
    stride = 6 if wf.is_color else 2
    n_seg = len(raw) // stride
    if n_seg <= 0 or w <= 0 or h <= 0:
        return None

    img = Image.new("RGBA", (w, h), (9, 16, 30, 255))
    draw = ImageDraw.Draw(img)
    cursor_x: int | None = None
    if elapsed_s is not None and duration_s and duration_s > 0:
        frac = max(0.0, min(1.0, elapsed_s / duration_s))
        cursor_x = int(round(frac * (w - 1)))

    baseline = h - 3
    usable_h = max(4, h - 6)
    # Colour values go well past 31, so scale to the tallest point in this track, as
    # Beat Link does. A fixed scale would draw most of a loud track at full height.
    if wf.is_color:
        used = n_seg * stride
        tallest = max(max(raw[c:used:stride]) for c in (3, 4, 5))
    else:
        tallest = max(b & 0x1F for b in raw[0:n_seg * stride:stride])
    tallest = max(1, tallest)

    for x in range(w):
        seg = min(n_seg - 1, int(x * n_seg / w))
        off = seg * stride
        dim = 0.55 if (cursor_x is not None and x < cursor_x) else 1.0
        if wf.is_color:
            r, g, b = raw[off + 3], raw[off + 4], raw[off + 5]
            peak = max(r, g, b)
            if peak <= 0:
                continue
            rgb = (r * 255 // peak, g * 255 // peak, b * 255 // peak)
            back_px = max(1, int(round((peak / tallest) * usable_h)))
            front_px = max(1, int(round((b / tallest) * usable_h)))
            draw.line((x, baseline - back_px, x, baseline), fill=_scale_color(rgb, 0.72 * dim))
            if b > 0:
                draw.line((x, baseline - front_px, x, baseline), fill=_scale_color(rgb, dim))
        else:
            height = raw[off] & 0x1F
            if height <= 0:
                continue
            intensity = raw[off + 1] & 0x07
            rgb = _BLUE_PREVIEW_COLORS[intensity]
            bar_px = max(1, int(round((height / tallest) * usable_h)))
            draw.line((x, baseline - bar_px, x, baseline), fill=_scale_color(rgb, dim))

    if cursor_x is not None:
        draw.line((cursor_x, 0, cursor_x, h - 1), fill=(255, 255, 255, 255), width=2)
    return img


def _detail_height(height: int, half_h: int) -> int:
    """Quiet parts are drawn taller than they are: half of most songs is under a fifth of full height."""
    return max(1, round((height / 31.0) ** 0.55 * half_h))


def _lift(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """The same colour, bright enough to see on the dark background."""
    top = max(rgb)
    if top < 120:
        return tuple(c + 120 - top for c in rgb)
    return tuple(max(c, 60) for c in rgb)


def render_waveform_detail(
    wf: WaveformData,
    size: tuple[int, int] = (408, 56),
    elapsed_s: float | None = None,
    scale: int = 1,
) -> Image.Image | None:
    """Render a scrolling Pioneer detail waveform centered on ``elapsed_s`` (150 half-frames/s)."""
    w, h = size
    raw = wf.data
    stride = 2 if wf.is_color else 1
    n_frames = len(raw) // stride
    if n_frames <= 0 or w <= 0 or h <= 0:
        return None

    img = Image.new("RGBA", (w, h), (9, 16, 30, 255))
    draw = ImageDraw.Draw(img)
    mid_y = h // 2
    half_h = max(2, mid_y - 2)
    step = max(1, int(scale))
    center_frame = int(round((elapsed_s or 0.0) * 150.0))
    center_x = w // 2

    for x in range(w):
        frame = center_frame + (x - center_x) * step
        if frame < 0 or frame >= n_frames:
            continue
        off = frame * stride
        dim = 0.65 if x < center_x else 1.0
        if wf.is_color:
            word = (raw[off] << 8) | raw[off + 1]
            # Beat Link PWV5 bit layout: R[15:13], B[12:10], G[9:7], height[6:2]
            r = ((word >> 13) & 0x07) * 255 // 7
            b = ((word >> 10) & 0x07) * 255 // 7
            g = ((word >> 7) & 0x07) * 255 // 7
            height = (word >> 2) & 0x1F
            if height <= 0:  # silence is still part of the song
                draw.point((x, mid_y), fill=_scale_color((130, 150, 175), dim))
                continue
            amp = _detail_height(height, half_h)
            draw.line((x, mid_y - amp, x, mid_y + amp), fill=_scale_color(_lift((r, g, b)), dim))
        else:
            byte = raw[off]
            height = byte & 0x1F
            if height <= 0:
                draw.point((x, mid_y), fill=_scale_color((130, 150, 175), dim))
                continue
            whiteness = (byte >> 5) & 0x07
            rgb = _lift(_BLUE_DETAIL_COLORS[whiteness])
            amp = _detail_height(height, half_h)
            draw.line((x, mid_y - amp, x, mid_y + amp), fill=_scale_color(rgb, dim))

    draw.line((center_x, 0, center_x, h - 1), fill=(255, 255, 255, 255), width=2)
    return img


# --- Synchronous TCP client --------------------------------------------------

def query_dbserver_port(ip: str, timeout: float = 1.5, portmapper_port: int = PORTMAPPER_PORT) -> int | None:
    """Query a Pioneer CDJ's TCP port 12523 portmapper for its dbserver TCP port."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect((ip, portmapper_port))
        sock.sendall(PORTMAPPER_QUERY)
        raw = _recv_exact(sock, 2)
        port = struct.unpack(">H", raw)[0]
        return port if port > 0 else None
    except (OSError, EOFError):
        return None
    finally:
        sock.close()


class DbServerClient:
    """Short-lived Pioneer dbserver TCP session for metadata and waveform queries."""

    def __init__(
        self,
        ip: str,
        port: int,
        requesting_player: int = 7,
        timeout: float = 2.0,
    ) -> None:
        self.ip = ip
        self.port = port
        self.requesting_player = requesting_player
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._tx = 0

    def connect(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect((self.ip, self.port))
        self._sock = sock
        # Initial greeting: 4-byte int field 1 -> expect 4-byte int field 1 back
        sock.sendall(encode_field(int4(1)))
        ack = read_field(sock)
        if ack.tag != TAG_INT4 or ack.value != 1:
            raise ValueError(f"Unexpected dbserver handshake ack: {ack!r}")
        # Setup session with our virtual player number
        resp = self._exchange(TX_SETUP, MSG_SETUP_REQ, int4(self.requesting_player))
        if resp.msg_type != MSG_MENU_AVAILABLE:
            raise ValueError(f"Unexpected dbserver SETUP_REQ reply: 0x{resp.msg_type:04x}")

    def close(self) -> None:
        sock = self._sock
        self._sock = None
        if sock is None:
            return
        try:
            sock.sendall(encode_message(TX_SETUP, MSG_TEARDOWN_REQ))
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass

    def __enter__(self) -> DbServerClient:
        self.connect()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _next_tx(self) -> int:
        self._tx += 1
        return self._tx

    def _exchange(self, tx_id: int, msg_type: int, *args: DbField) -> DbMessage:
        assert self._sock is not None
        self._sock.sendall(encode_message(tx_id, msg_type, *args))
        return read_message(self._sock)

    def fetch_metadata(self, slot: int, track_type: int, rekordbox_id: int) -> TrackMeta | None:
        if rekordbox_id <= 0 or slot <= 0:
            return None
        req_type = MSG_REKORDBOX_METADATA_REQ if track_type == 1 else MSG_UNANALYZED_METADATA_REQ
        rmst = build_rmst(self.requesting_player, MENU_TRACK_INFO, slot, track_type or 1)
        avail = self._exchange(self._next_tx(), req_type, rmst, int4(rekordbox_id))
        if avail.msg_type != MSG_MENU_AVAILABLE or len(avail.args) < 2:
            return None
        total = avail.args[1].value if isinstance(avail.args[1].value, int) else 0
        if total <= 0:
            return None

        assert self._sock is not None
        batch = min(total, 64)
        self._sock.sendall(
            encode_message(
                self._next_tx(),
                MSG_RENDER_MENU_REQ,
                rmst,
                int4(0),
                int4(batch),
                int4(0),
                int4(batch),
                int4(0),
            )
        )
        items: list[DbMessage] = []
        while True:
            msg = read_message(self._sock)
            if msg.msg_type == MSG_MENU_HEADER:
                continue
            if msg.msg_type == MSG_MENU_ITEM:
                items.append(msg)
                continue
            if msg.msg_type == MSG_MENU_FOOTER:
                break
            break
        return parse_menu_items(items) if items else None

    def _extract_binary(self, msg: DbMessage) -> bytes | None:
        for arg in msg.args:
            if arg.tag == TAG_BINARY and isinstance(arg.value, bytes) and len(arg.value) > 0:
                return arg.value
        return None

    def fetch_waveform_preview(self, slot: int, track_type: int, rekordbox_id: int) -> WaveformData | None:
        if rekordbox_id <= 0 or slot <= 0:
            return None
        rmst = build_rmst(self.requesting_player, MENU_DATA, slot, track_type or 1)
        # Try NXS2 color preview (PWV4) first
        resp = self._exchange(
            self._next_tx(),
            MSG_ANLZ_TAG_REQ,
            rmst,
            int4(rekordbox_id),
            int4(ANLZ_TAG_COLOR_PREVIEW),
            int4(ANLZ_FILE_EXT),
        )
        if resp.msg_type == MSG_ANLZ_TAG:
            blob = self._extract_binary(resp)
            if blob and len(blob) > LEADING_COLOR_JUNK_BYTES:
                return WaveformData(blob[LEADING_COLOR_JUNK_BYTES:], is_color=True, is_detail=False)

        # Fallback to standard blue monochrome preview
        resp = self._exchange(
            self._next_tx(),
            MSG_WAVE_PREVIEW_REQ,
            rmst,
            int4(0),
            int4(rekordbox_id),
            int4(0),
        )
        if resp.msg_type == MSG_WAVE_PREVIEW:
            blob = self._extract_binary(resp)
            if blob:
                return WaveformData(blob, is_color=False, is_detail=False)
        return None

    def fetch_waveform_detail(self, slot: int, track_type: int, rekordbox_id: int) -> WaveformData | None:
        if rekordbox_id <= 0 or slot <= 0:
            return None
        rmst = build_rmst(self.requesting_player, MENU_DATA, slot, track_type or 1)
        # Try NXS2 color detail (PWV5) first
        resp = self._exchange(
            self._next_tx(),
            MSG_ANLZ_TAG_REQ,
            rmst,
            int4(rekordbox_id),
            int4(ANLZ_TAG_COLOR_DETAIL),
            int4(ANLZ_FILE_EXT),
        )
        if resp.msg_type == MSG_ANLZ_TAG:
            blob = self._extract_binary(resp)
            if blob and len(blob) > LEADING_COLOR_JUNK_BYTES:
                return WaveformData(blob[LEADING_COLOR_JUNK_BYTES:], is_color=True, is_detail=True)

        # Fallback to standard blue monochrome detail
        resp = self._exchange(
            self._next_tx(),
            MSG_WAVE_DETAIL_REQ,
            rmst,
            int4(rekordbox_id),
        )
        if resp.msg_type == MSG_WAVE_DETAIL:
            blob = self._extract_binary(resp)
            if blob and len(blob) > LEADING_BLUE_DETAIL_JUNK_BYTES:
                return WaveformData(blob[LEADING_BLUE_DETAIL_JUNK_BYTES:], is_color=False, is_detail=True)
        return None

    def fetch_grid(self, slot: int, track_type: int, rekordbox_id: int) -> BeatGrid | None:
        rmst = build_rmst(self.requesting_player, MENU_DATA, slot, track_type or 1)
        resp = self._exchange(self._next_tx(), MSG_BEAT_GRID_REQ, rmst, int4(rekordbox_id))
        blob = self._extract_binary(resp) if resp.msg_type == MSG_BEAT_GRID else None
        return parse_beat_grid(blob) if blob else None

    def fetch_cues(self, slot: int, track_type: int, rekordbox_id: int) -> tuple[Cue, ...]:
        rmst = build_rmst(self.requesting_player, MENU_DATA, slot, track_type or 1)
        resp = self._exchange(self._next_tx(), MSG_CUE_LIST_EXT_REQ, rmst, int4(rekordbox_id), int4(0))
        if resp.msg_type == MSG_CUE_LIST_EXT:
            blob = self._extract_binary(resp)
            return parse_extended_cues(blob, int(resp.args[4].value)) if blob else ()
        # Players before the NXS2 only have the plain list, without names or colours
        resp = self._exchange(self._next_tx(), MSG_CUE_LIST_REQ, rmst, int4(rekordbox_id))
        blob = self._extract_binary(resp) if resp.msg_type == MSG_CUE_LIST else None
        return parse_cues(blob) if blob else ()

    def fetch_structure(self, slot: int, track_type: int, rekordbox_id: int) -> Structure | None:
        rmst = build_rmst(self.requesting_player, MENU_MAIN, slot, track_type or 1)
        resp = self._exchange(self._next_tx(), MSG_ANLZ_TAG_REQ, rmst, int4(rekordbox_id),
                              int4(ANLZ_TAG_SONG_STRUCTURE), int4(ANLZ_FILE_EXT))
        blob = self._extract_binary(resp) if resp.msg_type == MSG_ANLZ_TAG else None
        return parse_structure(blob) if blob else None


# --- Background non-blocking metadata & waveform cache -----------------------

# Every other player answers only numbers 1 to 4 (Beat Link's "metadata limited").
UNLIMITED_PLAYERS = {"CDJ-3000", "CDJ-3000X", "XDJ-AZ"}


def asking_player(players: dict, source, own_number: int, now: float) -> int | None:
    """The player number that ``source`` will answer, or None if there is none yet.

    Follows Beat Link's chooseAskingPlayerNumber. A limited player only answers a real
    player 1 to 4 that isn't itself and hasn't loaded its own track from it.
    """
    if source.number >= 7 or source.name in UNLIMITED_PLAYERS:
        return source.number  # a CDJ-3000 hangs up on any number that isn't a player on the network, such as our 7
    if 1 <= own_number <= 4:
        return own_number
    for number, player in sorted(players.items()):
        if (1 <= number <= 4 and number != source.number and player.status_fresh(now)
                and player.track_source_player != source.number):
            return number
    return None


CacheKey = tuple[str, int, int, int]  # (ip, slot, track_type, rekordbox_id)


class MetadataCache:
    """Non-blocking background fetcher for CDJ track metadata and waveforms.

    Never blocks the UDP or render threads. Hosts without a dbserver (e.g. simulators)
    are negatively cached for ``retry_after`` seconds so refused ports don't spin.
    """

    def __init__(
        self,
        *,
        requesting_player: int = 7,
        max_entries: int = 256,
        retry_after: float = 5.0,
        timeout: float = 1.5,
        portmapper_port: int = PORTMAPPER_PORT,
    ) -> None:
        self.requesting_player = requesting_player
        self.max_entries = max_entries
        self.retry_after = retry_after
        self.timeout = timeout
        self.portmapper_port = portmapper_port
        self._lock = threading.Lock()
        self._cache: OrderedDict[CacheKey, TrackBundle] = OrderedDict()
        self._pending: set[CacheKey] = set()
        self._told: set[str] = set()
        self._host_ports: dict[str, tuple[int | None, float]] = {}
        self._failed_keys: dict[CacheKey, float] = {}
        self._queue: queue.Queue[tuple[CacheKey, int] | None] = queue.Queue()
        # (due time, key, player number, field, tries left): grid, cues and phrases
        self._extras: list[tuple[float, CacheKey, int, str, int]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, name="dj-link-db", daemon=True)
        self._thread.start()

    def forget(self, key: CacheKey) -> None:
        """Fetch this track afresh next time. Another USB stick can reuse the same id."""
        with self._lock:
            self._cache.pop(key, None)
            self._failed_keys.pop(key, None)

    def get(
        self, ip: str, slot: int, track_type: int, rekordbox_id: int, requesting_player: int | None = 0
    ) -> TrackBundle | None:
        """Return cached ``TrackBundle`` immediately, or enqueue a background fetch.

        ``requesting_player`` is the number to ask as. 0 uses the default, and None
        means no number is usable right now, so only the cache is read.
        """
        if not ip or slot <= 0 or rekordbox_id <= 0:
            return None
        key: CacheKey = (ip, slot, track_type or 1, rekordbox_id)
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
            if key in self._pending or requesting_player is None:
                return None
            failed_at = self._failed_keys.get(key)
            if failed_at is not None and (now - failed_at) < self.retry_after:
                return None
            host_entry = self._host_ports.get(ip)
            if host_entry is not None and host_entry[0] is None and (now - host_entry[1]) < self.retry_after:
                return None
            self._pending.add(key)
        self._queue.put((key, requesting_player or self.requesting_player))
        return None

    def close(self) -> None:
        self._stop.set()
        self._queue.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def _resolve_port(self, ip: str) -> int | None:
        now = time.monotonic()
        with self._lock:
            cached = self._host_ports.get(ip)
            if cached is not None and (cached[0] is not None or (now - cached[1]) < self.retry_after):
                return cached[0]
        port = query_dbserver_port(ip, timeout=self.timeout, portmapper_port=self.portmapper_port)
        with self._lock:
            self._host_ports[ip] = (port, time.monotonic())
        return port

    def _fetch_one(self, key: CacheKey, requesting_player: int) -> TrackBundle | None:
        ip, slot, track_type, rekordbox_id = key
        port = self._resolve_port(ip)
        if port is None:
            return None
        try:
            with DbServerClient(ip, port, requesting_player=requesting_player, timeout=self.timeout) as client:
                meta = client.fetch_metadata(slot, track_type, rekordbox_id)
                preview = detail = None
                try:
                    preview = client.fetch_waveform_preview(slot, track_type, rekordbox_id)
                    detail = client.fetch_waveform_detail(slot, track_type, rekordbox_id)
                except (OSError, EOFError, ValueError):
                    if meta is None:
                        raise
                    # The title is what picks a song's show. The worker asks for the waveforms again.
                if meta is None and preview is None and detail is None:
                    return None
                return TrackBundle(meta=meta, preview=preview, detail=detail)
        except (OSError, EOFError, ValueError) as exc:
            if ip not in self._told:  # once a player, or a deck that never answers would fill the terminal
                self._told.add(ip)
                print(f"[link] no song details from {ip}, asking as player {requesting_player}: {exc}")
            # Invalidate cached port in case the CDJ restarted its dbserver on a new port
            with self._lock:
                self._host_ports.pop(ip, None)
            return None

    def _fetch_extra(self) -> None:
        """Fetch one due grid, cue list, phrase list or missing waveform, on a connection of its own.

        A player that drops or garbles one of these must not cost us its title.
        """
        now = time.monotonic()
        job = next((j for j in self._extras if j[0] <= now), None)
        if job is None:
            return
        self._extras.remove(job)
        _, key, asking, name, tries = job
        with self._lock:
            before = self._cache.get(key)
        port = self._resolve_port(key[0]) if before is not None else None
        if before is None:
            return  # unloaded meanwhile
        try:
            if port is None:
                raise OSError("no dbserver")
            with DbServerClient(key[0], port, requesting_player=asking, timeout=self.timeout) as client:
                kind = f"waveform_{name}" if name in ("preview", "detail") else name
                value = getattr(client, f"fetch_{kind}")(*key[1:])
        except (OSError, EOFError, ValueError, LookupError, TypeError, struct.error):
            if tries > 1:
                self._extras.append((now + self.retry_after, key, asking, name, tries - 1))
            return
        with self._lock:
            # A reload can put another stick's track under the same key meanwhile.
            if value and self._cache.get(key) is before:
                self._cache[key] = replace(before, **{name: value})

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._queue.get(timeout=0.01 if self._extras and self._extras[0][0] <= time.monotonic() else 0.25)
            except queue.Empty:
                try:
                    self._fetch_extra()
                except Exception as exc:  # this thread fetches every song, so it can't stop for one
                    print(f"[link] couldn't read a song's extras: {exc!r}")
                continue
            if job is None or self._stop.is_set():
                break
            key, requesting_player = job
            try:
                bundle = self._fetch_one(key, requesting_player)
            except Exception as exc:
                bundle = None  # it's asked for again in a while
                print(f"[link] couldn't read a song's details: {exc!r}")
            now = time.monotonic()
            with self._lock:
                self._pending.discard(key)
                if bundle is not None:
                    self._cache[key] = bundle
                    self._cache.move_to_end(key)
                    while len(self._cache) > self.max_entries:
                        self._cache.popitem(last=False)
                    self._failed_keys.pop(key, None)
                    self._extras = [j for j in self._extras if j[1] != key]
                    self._extras += [(now, key, requesting_player, n, 3) for n in ("grid", "structure", "cues")]
                    self._extras += [(now, key, requesting_player, n, 3) for n in ("preview", "detail")
                                     if getattr(bundle, n) is None]
                    self._extras.sort(key=lambda j: j[0])
                else:
                    self._failed_keys[key] = now
