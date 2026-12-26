"""F1 MIDI profile. See docs/programs.md for Controller Editor assignments."""

import colorsys
import threading
import time

from .state import BUTTONS, ControlState


def feedback(cells, previous, cc=False):
    """NI HSB mode uses channels 1, 2 and 3 for a single F1."""
    import mido

    for index, (_, rgb, _) in enumerate(cells):
        hsb = colorsys.rgb_to_hsv(*(v / 255 for v in rgb))
        for channel, component in enumerate(hsb):
            value = round(component * 127)
            if previous.get((index, channel)) == value:
                continue
            if cc:
                yield mido.Message("control_change", control=16 + index, channel=channel, value=value)
            else:
                yield mido.Message("note_on", note=index, channel=channel, velocity=value)
            previous[index, channel] = value


class MidiInput:
    def __init__(self, state: ControlState) -> None:
        self.state = state
        self.active = False
        self.output_active = False
        self._stop = threading.Event()
        self._cells = None
        self._down = set()
        self._type_since = None
        self._thread = None
        self.cc_pads = False

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def display(self, cells):
        # Publish only the latest snapshot. I/O never blocks the frame loop.
        self._cells = cells

    @staticmethod
    def _port(names):
        return next((n for n in names if "f1" in n.lower().split() or "kontrol f1" in n.lower()), None)

    @staticmethod
    def _close(port):
        # Closing an unplugged controller can fail too. That must not end the
        # thread, or replugging would never be noticed.
        try:
            if port:
                port.close()
        except (OSError, RuntimeError, ValueError):
            pass

    def _run(self):
        import mido

        while not self._stop.is_set():
            incoming = outgoing = None
            try:
                name = self._port(mido.get_input_names())
                if not name:
                    self._stop.wait(2)
                    continue
                incoming = mido.open_input(name)
                self.active = True
                next_check = next_frame = 0.0
                sent = {}
                while not self._stop.wait(0.004):
                    now = time.monotonic()
                    if now >= next_check:
                        next_check = now + 2
                        if name not in mido.get_input_names():
                            break
                        if outgoing is None:
                            try:
                                target = self._port(mido.get_output_names())
                                if target:
                                    outgoing = mido.open_output(target)
                                    self.output_active = True
                                    sent.clear()
                            except (OSError, RuntimeError):
                                pass
                    for msg in incoming.iter_pending():
                        old = self.cc_pads
                        self._handle(msg)
                        if old != self.cc_pads:
                            sent.clear()
                    if outgoing and self._cells and now >= next_frame:
                        next_frame = now + 0.05
                        try:
                            for msg in feedback(self._cells, sent, self.cc_pads):
                                outgoing.send(msg)
                        except (OSError, RuntimeError, ValueError):
                            self._close(outgoing)
                            outgoing = None
                            self.output_active = False
            except Exception:  # noqa: BLE001 - try again: a controller must come back after anything
                pass
            finally:
                self.active = self.output_active = False
                for port in (incoming, outgoing):
                    self._close(port)
                self._let_go()
            self._stop.wait(1)

    def _let_go(self):
        """Release whatever was held when the controller went away."""
        for n in self._down:
            self.state.release_pad(n % 4, n // 4)
        self._down.clear()
        if self._type_since is not None:
            self.state.colour_page = False
            self._type_since = None

    def _handle(self, msg):
        s = self.state
        if getattr(msg, "channel", 0) != 0:
            return
        if msg.type == "control_change":
            cc, value = msg.control, msg.value
            if 16 <= cc < 32:
                self.cc_pads = True
                self._pad(cc - 16, value)
            elif 0 <= cc < 4:
                s.knobs[cc] = value / 127
            elif 4 <= cc < 8:
                s.faders[cc - 4] = value / 127
                if not s.colour_page:
                    s.focus_deck = cc - 4
            elif cc == 8 and value in (1, 127):
                s.step_encoder(1 if value == 1 else -1)
            return
        if msg.type not in ("note_on", "note_off"):
            return
        n = msg.note
        value = msg.velocity if msg.type == "note_on" else 0
        if 0 <= n < 16:
            self.cc_pads = False
            self._pad(n, value)
        elif 16 <= n < 20 and value:
            s.focus_deck = n - 16
        elif 20 <= n < 20 + len(BUTTONS):
            self._button(BUTTONS[n - 20], value)

    def _button(self, key, value):
        s = self.state
        if key == "TYPE":
            if value:
                self._type_since = time.monotonic()
                s.colour_page = True
            elif self._type_since is not None:
                s.colour_page = False
                if time.monotonic() - self._type_since < 0.28:
                    s.toggle("TYPE")
                self._type_since = None
        elif value:
            s.toggle(key)

    def _pad(self, n, value):
        if value and n not in self._down:
            self._down.add(n)
            if self._type_since is not None:
                self._type_since = float("-inf")
            self.state.press_pad(n % 4, n // 4, value / 127)
        elif not value and n in self._down:
            self._down.remove(n)
            self.state.release_pad(n % 4, n // 4)

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=0.3)
