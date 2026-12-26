"""A real Traktor Kontrol F1 straight over USB, with no Native Instruments software.

The F1 sends one 22-byte report holding every control whenever something changes, and takes
one 81-byte report holding every light. The layout matches Mixxx's F1 script and ni-controllers-lib.
"""

import time

from .midi import MidiInput
from .state import BUTTONS

VENDOR, PRODUCT = 0x17CC, 0x1120
INPUT, LIGHTS = 0x01, 0x80
# Where each button is: byte, bit
SWITCHES = {"SYNC": (4, 0x08), "QUANT": (4, 0x04), "CAPTURE": (4, 0x02), "SHIFT": (3, 0x80), "REVERSE": (3, 0x40),
            "TYPE": (3, 0x20), "SIZE": (3, 0x10), "BROWSE": (3, 0x08)}
LAMPS = {"BROWSE": 17, "SIZE": 18, "TYPE": 19, "REVERSE": 20, "SHIFT": 21, "CAPTURE": 22, "QUANT": 23, "SYNC": 24}
SEGMENTS = {"a": 5, "b": 4, "c": 3, "d": 8, "e": 7, "f": 6, "g": 2}  # right digit; the left one is 8 further on
DIGITS = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg")
FULL, DIM = 127, 12
STILL = 16  # of 4096: a knob or fader at rest can wobble by a few


def lights(cells, state, held=()):
    """The report that shows these pads and the state's buttons, deck and number.

    ``held`` buttons light too, or BROWSE, which acts at once and stays off, would seem dead.
    """
    out = bytearray(81)
    out[0] = LIGHTS
    for shift, digit in ((8, state.p // 10 % 10), (0, state.p % 10)):
        for segment in DIGITS[digit]:
            out[SEGMENTS[segment] + shift] = FULL
    for name, at in LAMPS.items():
        out[at] = FULL if state.buttons[name] or name in held or (name == "TYPE" and state.colour_page) else DIM
    for i, (_, (r, g, b), _) in enumerate(cells or ()):
        out[25 + 3 * i:28 + 3 * i] = bytes(max(0, min(FULL, int(v) // 2)) for v in (b, r, g))
    for deck in range(4):  # two lamps each, deck 4 first
        at = 79 - 2 * deck
        out[at] = out[at + 1] = FULL if deck == state.focus_deck else DIM
    return bytes(out)


class F1Usb(MidiInput):
    """Same behaviour as the MIDI F1, and the same reconnecting when it's unplugged."""

    def __init__(self, state):
        super().__init__(state)
        self._last = None  # the previous report
        self._analog = []  # knobs then faders, as last used
        self._complaint = ""

    def _say(self, text):
        if text != self._complaint:  # once, not every two seconds
            self._complaint = text
            print(f"[f1] {text}")

    def _run(self):
        try:
            import hid
        except ImportError as exc:
            self._say(f"can't use a real F1 ({exc}); run `uv sync`")
            return
        # hidapi wants every call from one thread
        while not self._stop.is_set():
            device = None
            try:
                if hid.enumerate(VENDOR, PRODUCT):
                    device = hid.device()
                    device.open(VENDOR, PRODUCT)
                    self._say("Traktor Kontrol F1 connected")
                    self._use(device)
            except (OSError, ValueError) as exc:
                if self.active:
                    self._say("F1 unplugged")
                else:
                    self._say(f"can't open the F1 ({exc}); close Traktor and Controller Editor")
            except Exception as exc:  # noqa: BLE001 - it must come back after anything
                self._say(f"lost the F1 ({exc!r}), trying again")
            finally:
                self.active = self.output_active = False
                self._last = None
                self._let_go()
                if device is not None:
                    try:
                        if self._stop.is_set():
                            device.write(bytes([LIGHTS]) + bytes(80))
                        device.close()
                    except (OSError, ValueError):
                        pass
            self._stop.wait(2)

    def _use(self, device):
        self.active = self.output_active = True
        shown, next_frame, refresh = None, 0.0, 0.0
        while not self._stop.is_set():
            # Always with a time limit: 0 means wait for the next touch, and the lights would wait too
            report = device.read(64, 10)
            if report:
                self._report(bytes(report))
            now = time.monotonic()
            if now < next_frame:
                continue
            next_frame = now + 0.05
            down = self._last or bytes(22)
            held = [name for name, (byte, bit) in SWITCHES.items() if down[byte] & bit]
            wanted = lights(self._cells, self.state, held)
            if wanted != shown or now >= refresh:  # turning the encoder can clear the lights
                if device.write(wanted) < 0:
                    raise OSError("the F1 stopped answering")
                shown, refresh = wanted, now + 1.0

    def _report(self, data):
        if len(data) < 22 or data[0] != INPUT:
            return
        s = self.state
        analog = [int.from_bytes(data[at:at + 2], "little") for at in range(6, 22, 2)]
        before, self._last = self._last, data
        if before is None:
            # Where everything already was. Nothing jumps until it's moved, but knobs pick up from here.
            before = bytes([INPUT]) + bytes(4) + data[5:]
            self._analog = analog
            s.knobs[:] = [min(1.0, v / 4095) for v in analog[:4]]
            s.knobs_found = True

        def changed(byte, bit):
            return (data[byte] ^ before[byte]) & bit

        for n in range(16):
            byte, bit = 1 + n // 8, 0x80 >> n % 8
            if changed(byte, bit):
                self._pad(n, 127 if data[byte] & bit else 0)
        for name in BUTTONS:
            byte, bit = SWITCHES[name]
            if changed(byte, bit):
                self._button(name, data[byte] & bit)
        for deck in range(4):
            if changed(4, 0x80 >> deck) and data[4] & 0x80 >> deck:
                s.focus_deck = deck
        turned = (data[5] - before[5] + 128) % 256 - 128  # it counts round and round
        if turned:
            s.step_encoder(turned)
        for i, value in enumerate(analog):
            end = value <= STILL or value >= 4095 - STILL
            if value == self._analog[i] or (abs(value - self._analog[i]) < STILL and not end):
                continue
            moved = abs(value - self._analog[i]) >= STILL
            self._analog[i] = value
            level = 0.0 if value <= STILL else 1.0 if value >= 4095 - STILL else value / 4095
            if i < 4:
                s.knobs[i] = level
            else:
                s.faders[i - 4] = level
                if moved and not s.colour_page:
                    s.focus_deck = i - 4
