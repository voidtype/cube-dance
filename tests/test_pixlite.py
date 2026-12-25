"""Finding the LED controller, choosing between several, and noticing when it goes quiet."""

import struct
from dataclasses import replace

import numpy as np
import pytest

from cube_dance.hardware import pixlite
from cube_dance.hardware.live import LedOutput
from cube_dance.hardware.pixlite import REPLY, PixLite, Watch, parse_reply
from cube_dance.hardware.sacn import make_sacn_sink

# The real cube's: four times these 8 outputs, one after the other
PIXELS = [244, 476, 476, 476, 366, 0, 476, 476] * 4


def outputs():
    at, out = 0, []
    for n in PIXELS:
        out.append((n, at // 510 + 1, at % 510 + 1))
        at += 3 * n
    return tuple(out)


CUBE = PixLite("192.168.0.9", "02:00:00:00:00:01", "PixLite 16", "Cube Core", True, False, 0, outputs())
OTHER = replace(CUBE, ip="192.168.0.7", mac="02:00:00:00:00:02", name="Bar", outputs=((100, 1, 1),))


def reply(box, extra=b""):
    def words(*v):
        return struct.pack(f">{len(v)}H", *v)

    n = len(box.outputs)
    ip = bytes(map(int, box.ip.split(".")))
    return (REPLY + bytes([8, 8]) + bytes.fromhex(box.mac.replace(":", "")) + bytes([len(box.model)]) + box.model.encode()
            + bytes(4) + b"\x02V2" + bytes(1) + ip + bytes(13) + bytes([not box.sacn, box.holds_last_frame, 0, 3, 252, n])
            + words(*(o[0] for o in box.outputs)) + words(*(o[1] for o in box.outputs)) + words(*(o[2] for o in box.outputs))
            + bytes(8 * n) + bytes([4, 0]) + bytes(12) + bytes([2, 5]) + bytes(6) + b"WS281WS282" + bytes(8)
            + box.name.encode().ljust(40, b"\0") + bytes(3) + bytes([1]) + words(120) + bytes([box.test_mode]) + bytes(7) + extra)


class Network:
    def __init__(self, *boxes):
        self.boxes = list(boxes)

    def look(self, seconds):
        return list(self.boxes)

    def close(self):
        pass


def watch(network, want="", host="", **kw):
    said = []
    return Watch(make_sacn_sink(host, universe_offset=None), want, finder=network, say=said.append, **kw), said


def test_reads_a_reply_and_nothing_else():
    box = replace(CUBE, sacn=False, holds_last_frame=True, test_mode=5)
    assert parse_reply(reply(box)) == box
    assert parse_reply(reply(CUBE, b"something newer")) == CUBE
    whole = reply(CUBE)
    assert parse_reply(pixlite.POLL) is None and parse_reply(b"") is None
    assert all(parse_reply(whole[:n]) is None for n in range(len(whole) - 8))


def test_the_real_outputs_hold_the_whole_cube():
    sink = make_sacn_sink("", universe_offset=None)
    assert CUBE.missing(sink.layout, sink.universe_offset) == 0
    assert CUBE.missing(sink.layout, sink.universe_offset + 1) > 0
    assert OTHER.missing(sink.layout, sink.universe_offset) > 30000


def test_finds_the_only_one_and_follows_it():
    net = Network()
    w, said = watch(net)
    w.step()
    w.step()
    assert not w.sink.host and w.trouble and len(said) == 1  # once, not every second
    net.boxes = [CUBE]  # switched on later
    w.step()
    assert w.sink.host == CUBE.ip and not w.trouble
    net.boxes = [replace(CUBE, ip="192.168.0.88")]
    w.step()
    assert w.sink.host == "192.168.0.88" and "moved" in said[-1]


def test_going_quiet_is_said_once_and_so_is_coming_back():
    net = Network(CUBE)
    w, said = watch(net)
    w.step()
    net.boxes, before = [], len(said)
    w.step()
    assert len(said) == before and not w.trouble  # one lost answer is nothing
    for _ in range(5):
        w.step()
    assert len(said) == before + 1 and "stopped answering" in said[-1] and w.trouble
    assert w.sink.host == CUBE.ip  # keep sending: it may only have stopped answering
    net.boxes = [OTHER]
    w.step()
    assert w.sink.host == CUBE.ip  # never jumps to another one mid-show
    net.boxes = [CUBE]
    w.step()
    assert "is back" in said[-1] and not w.trouble


@pytest.mark.parametrize("want", ["Cube Core", "cube core", CUBE.mac, CUBE.mac.upper()])
def test_choosing_one_of_several(want):
    w, _ = watch(Network(replace(CUBE, ip="192.168.0.5", mac="02:00:00:00:00:03", name="Spare"), OTHER, CUBE), want)
    w.step()
    assert w.sink.host == CUBE.ip


def test_several_without_a_choice():
    w, _ = watch(Network(OTHER, CUBE))
    w.step()
    assert w.sink.host == CUBE.ip  # only this one is set up for the cube
    twin = replace(CUBE, ip="192.168.0.5", mac="02:00:00:00:00:03", name="Spare")
    w, said = watch(Network(CUBE, twin))
    w.step()
    assert not w.sink.host and "Spare" in said[0] and "--sacn NAME" in said[0]
    w, said = watch(Network(CUBE), "Cub Core")
    w.step()
    assert not w.sink.host and "Cube Core" in said[0]


def test_a_typed_address_is_never_changed():
    w, said = watch(Network(CUBE), host="10.0.0.9", fixed=True)
    w.step()
    assert w.sink.host == "10.0.0.9" and not said and not w.trouble  # some other make: nothing to say
    w, said = watch(Network(OTHER, CUBE), host=CUBE.ip, fixed=True)
    w.step()
    assert w.box == CUBE and w.sink.host == CUBE.ip


def test_warns_about_settings_that_would_spoil_the_show():
    w, said = watch(Network(replace(OTHER, sacn=False, holds_last_frame=True, test_mode=1)))
    w.step()
    w.step()
    text = "\n".join(said)
    assert len(said) == 5 and all(x in text for x in ("ArtNet", "miss", "freeze", "test pattern"))


def test_leds_wait_for_the_controller_then_get_the_picture():
    class Wire:
        sent = []

        def sendto(self, data, where):
            self.sent.append(where[0])

    sink = make_sacn_sink("", universe_offset=None, sock=Wire())
    frame = np.ones((sink.n_leds, 3), np.float32)
    assert sink.send_frame(frame) == 0 and not Wire.sent
    net = Network()
    out = LedOutput(sink, fps=200, say=lambda _: None, watch=Watch(sink, finder=net, say=lambda _: None))
    out.watch.step()
    out.show(frame)
    import time

    end = time.monotonic() + 3
    while not out.error and time.monotonic() < end:
        time.sleep(0.01)
    assert "no controller" in out.error
    net.boxes = [CUBE]
    while not out.frames and time.monotonic() < end:
        time.sleep(0.01)
    out.close()
    assert out.frames and set(Wire.sent) == {CUBE.ip}
