"""Finds Advatek PixLite controllers on the network, and notices when the cube's one goes quiet.

They answer a small broadcast with all their settings. We only ever ask: nothing here changes a
controller. The answer's layout is the one libAdvatek reads, checked against a PixLite 16 MkII.
"""

from __future__ import annotations

import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass

PORT = 49150  # answers come back to this port, whatever port asked
POLL = b"Advatech\0\x00\x01\x08"
REPLY = b"Advatech\0\x00\x02"
SLOTS = 510  # channels a PixLite uses in each universe: 170 whole RGB pixels


@dataclass(frozen=True)
class PixLite:
    ip: str
    mac: str
    model: str
    name: str
    sacn: bool  # otherwise ArtNet
    holds_last_frame: bool
    test_mode: int  # not 0: it shows its own pattern and ignores us
    outputs: tuple[tuple[int, int, int], ...]  # pixels, first universe, first channel

    def __str__(self) -> str:
        return f"{self.name or 'no name'} ({self.model}, {self.ip}, {self.mac})"

    def matches(self, want: str) -> bool:
        return want.strip().lower() in ("", self.ip, self.mac, self.name.lower())

    def missing(self, layout, universe_offset: int) -> int:
        """How many of the map's channels no output of this controller plays."""
        spans = [((u - 1) * SLOTS + c - 1, (u - 1) * SLOTS + c - 1 + 3 * n) for n, u, c in self.outputs if n]
        lost = 0
        for plan in layout.plans:
            for ch in plan.channels:
                at = (plan.universe + universe_offset - 1) * SLOTS + int(ch)
                lost += ch >= SLOTS or not any(a <= at < b for a, b in spans)
        return lost


def parse_reply(data: bytes) -> PixLite | None:
    """What a controller says about itself, or None if this isn't a whole answer."""
    if not data.startswith(REPLY):
        return None
    at = len(REPLY)

    def take(n):
        nonlocal at
        if at + n > len(data):
            raise ValueError("short")
        at += n
        return data[at - n:at]

    def words(n):
        return struct.unpack(f">{n}H", take(2 * n))

    def text(raw):
        return raw.split(b"\0")[0].decode("utf-8", "replace").strip()

    try:
        take(2)  # protocol versions
        mac = take(6).hex(":")
        model = text(take(take(1)[0]))
        take(4)  # hardware revision, oldest Assistant
        take(take(1)[0])  # firmware
        take(1)  # brand
        ip = ".".join(map(str, take(4)))
        take(13)  # mask, DHCP, fixed address and mask
        protocol, hold, _, _, _ = take(5)
        n = take(1)[0]
        pixels, universes, channels = words(n), words(n), words(n)
        take(n + 2 * n + n + n + 2 * n + n)  # null, zigzag, reverse, colour order, grouping, brightness
        dmx = take(2)[0]
        take(3 * dmx)
        chips, size = take(2)
        take(3 * chips + size * chips)
        take(4 + 4)  # the chip in use, gamma
        name = text(take(40))
        take(3)  # temperatures
        take(2 * take(1)[0])  # voltages
        test_mode = take(1)[0]
    except ValueError:
        return None
    return PixLite(ip, mac, model, name, protocol == 0, bool(hold), test_mode, tuple(zip(pixels, universes, channels)))


class Finder:
    """Asks on every network this computer is on. ``interface`` limits that to one (macOS)."""

    def __init__(self, interface: str = "") -> None:
        self.interface = interface
        self._sock = s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            for option in ("SO_REUSEADDR", "SO_REUSEPORT", "SO_BROADCAST"):  # share the port with Advatek Assistant
                if hasattr(socket, option):
                    s.setsockopt(socket.SOL_SOCKET, getattr(socket, option), 1)
            s.bind(("", PORT))
        except OSError:
            s.close()
            raise

    def _ask(self) -> None:
        if sys.platform == "darwin":
            for index, name in socket.if_nameindex():
                if name == self.interface or (not self.interface and name.startswith(("en", "bridge"))):
                    try:
                        self._sock.setsockopt(socket.IPPROTO_IP, 25, index)  # IP_BOUND_IF
                        self._sock.sendto(POLL, ("255.255.255.255", PORT))
                    except OSError:
                        pass  # no cable in that one
            self._sock.setsockopt(socket.IPPROTO_IP, 25, 0)
            return
        try:
            ours = socket.gethostbyname_ex(socket.gethostname())[2]
        except OSError:
            ours = []
        for address in {"", *ours}:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                try:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                    s.bind((address, 0))
                    s.sendto(POLL, ("255.255.255.255", PORT))
                except OSError:
                    pass

    def look(self, seconds: float = 1.0) -> list[PixLite]:
        """Every controller that answers within ``seconds``."""
        self._ask()
        found, end = {}, time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            self._sock.settimeout(left)
            try:
                box = parse_reply(self._sock.recvfrom(4096)[0])
            except OSError:
                continue
            if box:
                found[box.mac] = box
        return sorted(found.values(), key=lambda b: (b.name, b.mac))

    def close(self) -> None:
        self._sock.close()


def choose(boxes, want: str, sink) -> PixLite | None:
    """The controller asked for. With no wish, the only one there is, or the only one set up for this cube."""
    boxes = [b for b in boxes if b.matches(want)]
    if len(boxes) > 1:
        boxes = [b for b in boxes if b.sacn and not b.missing(sink.layout, sink.universe_offset)]
    return boxes[0] if len(boxes) == 1 else None


class Watch:
    """Points ``sink`` at the controller, follows it to a new address, and says when it goes quiet.

    ``want`` is a name or hardware id, or "" for whichever there is. With ``fixed`` the address
    was typed in, so it never changes and an unknown make of controller is fine.
    """

    def __init__(self, sink, want: str = "", *, fixed: bool = False, interface: str = "", say=print, finder=None,
                 every: float = 5.0) -> None:
        self.sink, self.want, self.fixed, self._say, self.every = sink, want, fixed, say, every
        self._interface, self._finder = interface, finder
        self.box: PixLite | None = None
        self.quiet = 0  # questions in a row without an answer
        self._told: set[str] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def trouble(self) -> str:
        """For the screen: why the lights are probably dark, or ""."""
        if self.box and self.quiet >= 3:
            return "the controller stopped answering"
        return "" if self.sink.host else "no controller found yet"

    def _once(self, key: str, text: str) -> None:
        if key not in self._told:
            self._told.add(key)
            self._say(f"[leds] {text}")

    def step(self, seconds: float = 1.0) -> None:
        if self._finder is None:
            try:
                self._finder = Finder(self._interface)
            except OSError as exc:
                if not self.fixed:
                    self._once("port", f"can't look for the LED controller ({exc}). Close Advatek Assistant, or give its address.")
                return
        boxes = self._finder.look(seconds)
        if self.box:
            box = next((b for b in boxes if b.mac == self.box.mac), None)
        else:
            box = choose(boxes, self.sink.host if self.fixed else self.want, self.sink)
        if box is None:
            self.quiet += 1
            if self.box and self.quiet == 3:
                self._say(f"[leds] {self.box.name or self.box.ip} stopped answering. Check its power and cable.")
            elif not self.box and not self.fixed:
                if boxes:
                    what = f"none is called {self.want!r}" if self.want else "choose one with --sacn NAME"
                    self._once("many", f"found {', '.join(map(str, boxes))}: {what}")
                else:
                    self._once("none", "no LED controller answers yet, still looking")
            return
        if self.box and self.quiet >= 3:
            self._say(f"[leds] {box.name or box.ip} is back")
        self.quiet = 0
        if not self.box:
            self._say(f"[leds] found {box}")
            self._check(box)
        if not self.fixed and self.sink.host != box.ip:
            if self.box:
                self._say(f"[leds] it moved to {box.ip}")
            self.sink.host = box.ip
        if box.test_mode and not (self.box and self.box.test_mode):
            self._say("[leds] its own test pattern is on, which hides the show. Turn it off in Advatek Assistant.")
        self.box = box

    def _check(self, box: PixLite) -> None:
        if not box.sacn:
            self._say("[leds] it's set to ArtNet, so it ignores sACN. Change it in Advatek Assistant, or use --artnet.")
        lost = box.missing(self.sink.layout, self.sink.universe_offset)
        if lost:
            self._say(f"[leds] its outputs miss {(lost + 2) // 3} of the cube's {self.sink.n_leds} lights. "
                      "Check the universes in Advatek Assistant.")
        if box.holds_last_frame:
            self._say("[leds] it holds the last frame: if this computer stops, the lights freeze instead of going dark.")

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="led-watch", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.every if self.box else 1.0):
            try:
                self.step()
            except Exception as exc:  # looking must never harm the show
                self._once(type(exc).__name__, f"trouble looking for the LED controller: {exc}")

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(1.5)
        if self._finder:
            self._finder.close()
