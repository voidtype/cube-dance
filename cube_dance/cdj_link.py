"""Joins the Simple CDJ app to Cube Dance as real players are joined: deck messages plus sound.

``CdjSender`` speaks Pro DJ Link for two CDJ-3000s and a mixer, so Cube Dance follows them with the
same code as on the night. ``CdjSound`` stands in for the cable from the mixer. Everything goes to
127.0.0.1, so nothing leaves this computer.

``CdjSender(network=...)`` puts the decks on a real network instead, and behaves as real players do there: it
broadcasts who it is, its beats and its positions, and sends its status only to devices that announce themselves.
"""

from __future__ import annotations

import socket
import struct
import sys
import threading
import time

import numpy as np

from . import dj_link_db as db
from . import dj_link_udp as udp
from .audio.live import LiveAudioInput

HOST = "127.0.0.1"
SOUND_PORT = 50021
SOUND = b"CUBESND1"
NETWORK_FRAMES = 128  # sound per packet on a network: small enough to cross it in one piece
FORGET = 10.  # seconds before a device that stopped announcing itself is gone
CUBE_DANCE = "cube-dance"  # what Cube Dance calls itself when it announces
MIXER = 33
USB = 3
_TAGS = {db.ANLZ_TAG_COLOR_PREVIEW: "PWV4", db.ANLZ_TAG_COLOR_DETAIL: "PWV5", db.ANLZ_TAG_SONG_STRUCTURE: "PSSI"}


def way_to(name: str = "") -> tuple[str, str]:
    """``(a computer's address, ours on the way to it)``; by default, ours on the main network. ``ValueError`` if there's none."""
    try:
        address = socket.gethostbyname(name) if name else "192.0.2.1"
    except (OSError, UnicodeError):
        raise ValueError(f"can't find {name!r}") from None
    ours = udp._route_local_ip(address)
    if not ours or ours == "0.0.0.0" or ours.startswith("127."):
        raise ValueError(f"there's no network to {name}" if name else "this computer isn't on a network")
    return address, ours


# --- The messages a CDJ-3000 broadcasts ---------------------------------------

def _packet(size: int, kind: int, number: int) -> bytearray:
    pkt = bytearray(size)
    pkt[:10], pkt[10], pkt[33] = udp.PROLINK_MAGIC, kind, number
    pkt[11:19] = b"CDJ-3000"
    return pkt


def _hundredths(bpm) -> int:
    return min(65534, round(bpm * 100)) if bpm else udp.BPM_UNKNOWN


def status_packet(number: int, deck, on_air: bool, master: bool) -> bytes:
    pkt = _packet(204, udp.PACKET_CDJ_STATUS, number)
    song = deck.song
    if song is not None:
        pkt[40:43] = bytes((number, USB, 1))
        struct.pack_into(">I", pkt, 44, int(song.id))
        pkt[123] = udp.PLAY_STATE_1_PLAYING if deck.playing else udp.PLAY_STATE_1_PAUSED
        pkt[157] = udp.PLAY_STATE_3_FWD_VINYL if deck.playing else 1
    pkt[124:128] = b"1.00"
    pkt[137] = (udp.FLAG_PLAYING * bool(deck.playing) | udp.FLAG_ON_AIR * on_air | udp.FLAG_MASTER * master)
    struct.pack_into(">I", pkt, 140, round(deck.rate * udp.PITCH_NEUTRAL))
    struct.pack_into(">H", pkt, 146, _hundredths(deck.track_bpm))
    pkt[159] = 0xFF
    struct.pack_into(">IH", pkt, 160, deck.beat_number or udp.BEAT_UNKNOWN, udp.CUE_COUNTDOWN_NONE)
    beat = deck.beat()
    pkt[166] = beat[0] if beat else 0
    return bytes(pkt)


def position_packet(number: int, deck) -> bytes:
    pkt = _packet(60, udp.PACKET_PRECISE_POSITION, number)
    struct.pack_into(">IIi", pkt, 36, int(deck.track.duration), round(deck.seconds * 1000), round((deck.rate - 1) * 10000))
    struct.pack_into(">I", pkt, 56, round(deck.bpm * 10) if deck.bpm else udp.PRECISE_BPM_UNKNOWN)
    return bytes(pkt)


def beat_packet(number: int, deck, beat: int) -> bytes:
    pkt = _packet(96, udp.PACKET_BEAT, number)
    ms = round(60000 / deck.track_bpm)
    struct.pack_into(">I", pkt, 36, ms)
    struct.pack_into(">I", pkt, 44, ms * (5 - beat))
    struct.pack_into(">I", pkt, 84, round(deck.rate * udp.PITCH_NEUTRAL))
    struct.pack_into(">H", pkt, 90, _hundredths(deck.track_bpm))
    pkt[92] = beat
    return bytes(pkt)


# --- What it answers when asked about a song ----------------------------------

def encode_grid(grid) -> bytes:
    rows = np.zeros(len(grid.times), [("beat", "<u2"), ("bpm", "<u2"), ("ms", "<u4"), ("_", "V8")])
    rows["beat"], rows["ms"] = grid.beats, np.round(grid.times * 1000)
    return bytes(20) + rows.tobytes()


def encode_cues(cues) -> bytes:
    out = b""
    for cue in cues:
        name = (cue.name + "\0").encode("utf-16-le")
        entry = bytearray(0x4A) + name + bytes(8)
        struct.pack_into("<I", entry, 0, len(entry))
        entry[4], entry[6] = ord(cue.hot) - 64 if cue.hot else 0, 2 if cue.loop_end else 1
        struct.pack_into("<II", entry, 12, round(cue.time * 1000), round((cue.loop_end or 0) * 1000))
        struct.pack_into("<H", entry, 0x48, len(name))
        out += entry
    return out


def _menu(song) -> list:
    text = ((db.ITEM_TITLE, song.title), (db.ITEM_ARTIST, song.artist), (db.ITEM_ALBUM, song.album), (db.ITEM_GENRE, song.genre),
            (db.ITEM_KEY, song.key), (db.ITEM_LABEL, song.label), (db.ITEM_COMMENT, song.comment))
    numbers = ((db.ITEM_DURATION, round(song.seconds or 0)), (db.ITEM_TEMPO, round((song.bpm or 0) * 100)), (db.ITEM_YEAR, song.year or 0))
    return [(kind, 0, value) for kind, value in text if value] + [(kind, value, "") for kind, value in numbers if value]


class SongServer:
    """The database a CDJ keeps for its USB stick, for the songs on the two decks."""

    def __init__(self, song_by_id, port: int = db.PORTMAPPER_PORT, host: str = HOST, welcome=lambda address: True):
        self._song = song_by_id
        self.host, self._welcome = host, welcome
        self._stop = threading.Event()
        self._finder = self._listen(port)
        try:
            self._songs = self._listen(0)
        except OSError:
            self._finder.close()
            raise
        self.port = self._finder.getsockname()[1]
        for sock, answer in ((self._finder, self._tell_port), (self._songs, self._answer)):
            threading.Thread(target=self._accept, args=(sock, answer), name="cdj-songs", daemon=True).start()

    def _listen(self, port):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if not hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # on Windows it would share the port instead
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.host, port))
            sock.listen(8)
            sock.settimeout(.25)
        except OSError:
            sock.close()
            raise
        return sock

    def _accept(self, sock, answer):
        with sock:
            while not self._stop.is_set():
                try:
                    conn, caller = sock.accept()
                except TimeoutError:
                    continue
                except OSError:
                    return
                if not self._welcome(caller[0]):
                    conn.close()
                    continue
                threading.Thread(target=self._serve, args=(conn, answer), name="cdj-song", daemon=True).start()

    @staticmethod
    def _serve(conn, answer):
        with conn:
            conn.settimeout(3)
            try:
                answer(conn)
            except (OSError, EOFError, ValueError, LookupError, TypeError):
                pass  # a caller that hung up or sent nonsense

    def _tell_port(self, conn):
        if db._recv_exact(conn, len(db.PORTMAPPER_QUERY)) == db.PORTMAPPER_QUERY:
            conn.sendall(struct.pack(">H", self._songs.getsockname()[1]))

    def _answer(self, conn):
        conn.sendall(db.encode_field(db.read_field(conn)))  # the greeting comes straight back
        menu = []
        while not self._stop.is_set():
            ask = db.read_message(conn)
            if ask.msg_type == db.MSG_TEARDOWN_REQ:
                return
            reply = lambda kind, *args: conn.sendall(db.encode_message(ask.tx_id, kind, *args))
            if ask.msg_type == db.MSG_SETUP_REQ:
                reply(db.MSG_MENU_AVAILABLE, db.int4(0), db.int4(0))
                continue
            if ask.msg_type == db.MSG_RENDER_MENU_REQ:
                reply(db.MSG_MENU_HEADER)
                for kind, number, text in menu:
                    reply(db.MSG_MENU_ITEM, db.int4(0), db.int4(number), db.int4(0), db.string_field(text), db.int4(0),
                          db.string_field(""), db.int4(kind), *[db.int4(0)] * 5)
                reply(db.MSG_MENU_FOOTER)
                continue
            song = self._song(ask.args[1].value)
            if song is not None and ask.msg_type == db.MSG_REKORDBOX_METADATA_REQ:
                menu = _menu(song)
                reply(db.MSG_MENU_AVAILABLE, db.int4(0), db.int4(len(menu)))
                continue
            kind, blob, count = None, b"", 0
            if song is None:
                pass
            elif ask.msg_type == db.MSG_ANLZ_TAG_REQ:
                tag = song.tags().get(_TAGS.get(ask.args[2].value))
                kind, blob = db.MSG_ANLZ_TAG, bytes(4) + tag if tag else b""
            elif ask.msg_type == db.MSG_BEAT_GRID_REQ:
                grid = song.bundle().grid
                kind, blob = db.MSG_BEAT_GRID, encode_grid(grid) if grid else b""
            elif ask.msg_type == db.MSG_CUE_LIST_EXT_REQ:
                kind, blob, count = db.MSG_CUE_LIST_EXT, encode_cues(song.cues), len(song.cues)
            if blob:
                reply(kind, db.int4(0), db.int4(0), db.int4(len(blob)), db.binary_field(blob), db.int4(count))
            else:
                reply(db.MSG_UNAVAILABLE)

    def close(self):
        self._stop.set()


# --- Sending ------------------------------------------------------------------

class CdjSender:
    """Tells Cube Dance about a ``CdjMix`` and sends it the sound.

    ``network`` is this computer's address on the network to be real players on. Without it, all stays on this computer.
    """

    def __init__(self, mix, ports=udp.PORTS, sound_port: int = SOUND_PORT, songs_port: int = db.PORTMAPPER_PORT,
                 network: str = "", hear_port: int = udp.PORT_DISCOVERY):
        self.mix = mix
        self.host = network or HOST
        self._everyone = (udp._subnet_broadcast(network),) if network else (HOST,)
        self._heard: dict[str, tuple[float, str]] = {}  # who announced themselves on the network: when, and their name
        self._status_to = self._sound_to = () if network else (HOST,)
        self._frames = NETWORK_FRAMES if network else 512
        self._ears = self._listen(hear_port) if network else None
        self.ports = dict(zip(udp.PORTS, ports))
        self.sound_port = sound_port
        try:
            self.songs = SongServer(self._song, songs_port, self.host, lambda address: not network or address in self._heard)
        except OSError:
            if self._ears:
                self._ears.close()
            raise
        self._sock = self._socket()
        self._sound = self._socket()
        if network:
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            if sys.platform == "darwin":  # else a 169.254 broadcast can leave by Wi-Fi
                self._sock.setsockopt(socket.IPPROTO_IP, 25, udp._interface_for(network)[1])  # IP_BOUND_IF
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="cdj-link", daemon=True)
        self._thread.start()
        mix.on_sound = self.sound

    @staticmethod
    def _socket():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setblocking(False)
        return sock

    @staticmethod
    def _listen(port):
        """Where other devices announce themselves."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind(("", port))
            sock.setblocking(False)
        except OSError:
            sock.close()
            raise
        return sock

    def _meet(self, now: float) -> None:
        """Note who is on the network. Like a real player, only they are sent the status."""
        while True:
            try:
                data, (address, _) = self._ears.recvfrom(2048)
            except BlockingIOError:
                break
            except OSError:  # Windows reports an unrelated send here
                continue
            try:
                hello = udp.parse_packet(udp.PORT_DISCOVERY, data)
            except Exception:  # not a player's message
                continue
            if (isinstance(hello, udp.AnnouncementPacket) and hello.device_number not in (1, 2, MIXER)
                    and udp._same_subnet(self.host, address)):
                if address not in self._heard:
                    print(f"[cdj] {hello.device_name} joined from {address}")
                self._heard[address] = now, hello.device_name
        for address, (when, name) in list(self._heard.items()):
            if now - when > FORGET:
                del self._heard[address]
                print(f"[cdj] {name} at {address} left")
        self._status_to = tuple(self._heard)
        self._sound_to = tuple(a for a, (_, name) in self._heard.items() if name == CUBE_DANCE)

    def _song(self, number):
        return next((d.song for d in self.mix.decks if d.song and int(d.song.id) == number), None)

    def sound(self, block) -> None:
        """Runs in the audio callback, so it never waits."""
        for at in range(0, len(block), self._frames):
            data = SOUND + block[at:at + self._frames].astype("<f4").tobytes()
            for host in self._sound_to:
                try:
                    self._sound.sendto(data, (host, self.sound_port))
                except OSError:
                    pass  # Cube Dance isn't open

    def _send(self, port, data):
        for host in self._status_to if port == udp.PORT_STATUS else self._everyone:
            try:
                self._sock.sendto(data, (host, self.ports[port]))
            except OSError:
                pass

    def _loop(self):
        hello = 0.
        told = [None, None]  # what the last status said
        due = [0., 0.]
        placed = 0.
        beats = [None, None]
        while not self._stop.wait(.005):
            now = time.monotonic()
            if self._ears:
                self._meet(now)
            if now >= hello:
                hello = now + 1.5
                for n, name in ((1, "CDJ-3000"), (2, "CDJ-3000"), (MIXER, "DJM-A9")):
                    self._send(udp.PORT_DISCOVERY, udp.build_keepalive_packet(n, self.host, bytes((2, 0, 0, 0, 0, n)), name, 3))
            decks = list(self.mix.decks)
            air = [self.mix.on_air(i) for i in (0, 1)]
            lead = max((i for i in (0, 1) if decks[i].playing), key=self.mix.volume, default=None)
            place = now >= placed
            if place:
                placed = now + .03
            for i, d in enumerate(decks):
                state = d, d.playing, air[i], d.rate, i == lead
                if state != told[i] or now >= due[i]:  # before the position, which belongs to this song
                    told[i], due[i] = state, now + .1
                    self._send(udp.PORT_STATUS, status_packet(i + 1, d, air[i], i == lead))
                if d.song is None:
                    continue
                beat = d.beat_number
                if d.playing and beat and beats[i] == (d, beat - 1) and d.track_bpm:
                    self._send(udp.PORT_BEAT, beat_packet(i + 1, d, d.beat()[0] if d.beat() else 1))
                beats[i] = d, beat
                if place:
                    self._send(udp.PORT_BEAT, position_packet(i + 1, d))

    def close(self):
        self.mix.on_sound = None
        self._stop.set()
        self._thread.join(1)
        self.songs.close()
        if self._ears:
            self._ears.close()
        self._sock.close()
        self._sound.close()


class CdjSound(LiveAudioInput):
    """The Simple CDJ app's sound, as a live input. ``source`` is the computer it's on, if not this one."""

    WAITING = "Waiting for the Simple CDJ app"

    def __init__(self, port: int = SOUND_PORT, source: str = HOST):
        super().__init__(sr=48000)
        self.name = "Simple CDJ"
        self.error = self.WAITING
        self.port = port
        self.source = source
        self._sock = None
        self._stop = threading.Event()

    def start(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._sock.bind((HOST if self.source == HOST else "", self.port))
        except OSError:
            self._sock.close()
            self.error = "Another Cube Dance is already listening to Simple CDJ"
            return
        self.port = self._sock.getsockname()[1]
        self._sock.settimeout(.5)
        threading.Thread(target=self._receive, name="cdj-sound", daemon=True).start()

    def _receive(self):
        with self._sock:
            while not self._stop.is_set():
                try:
                    data, (sender, _) = self._sock.recvfrom(65535)
                except TimeoutError:
                    self._lost(self.WAITING)
                    continue
                except OSError:  # Windows reports an unrelated send here
                    continue
                if sender == self.source and data.startswith(SOUND) and (len(data) - len(SOUND)) % 8 == 0:
                    self._write(np.frombuffer(data, "<f4", offset=len(SOUND)).reshape(-1, 2), captured=True)

    def close(self) -> None:
        self._stop.set()
        self.active = False
