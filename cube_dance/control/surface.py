"""Shared performance gestures and 16 live pad colours for native, web and MIDI."""

from __future__ import annotations

from ..program import colour

PALETTE = {
    "coral": "#ff425c",
    "amber": "#ff841f",
    "gold": "#ffd23b",
    "lime": "#aeff32",
    "mint": "#23ff93",
    "aqua": "#00e7da",
    "ice": "#5edaff",
    "blue": "#4179ff",
    "violet": "#9955ff",
    "lilac": "#e588ff",
    "rose": "#ff429c",
    "white": "#ffffff",
}
PAINT = [(name, tuple(bytes.fromhex(hexcode[1:]))) for name, hexcode in PALETTE.items()]


class Surface:
    def __init__(self, mixer):
        self.mixer = mixer
        self.focus = 0
        self.page = False
        self.target = [0] * 4
        self.quant = False
        self.held = {}
        self.pending = []
        self.flash = {}
        self.phase = 0.0
        self.clock = 0.0

    def cancel(self, deck=None):
        for key in list(self.held):
            if deck is None or key[0] == deck:
                self.release(*key)
        self.pending = [p for p in self.pending if deck is not None and p[0] != deck]
        self.flash = {k: t for k, t in self.flash.items() if deck is not None and k[0] != deck}

    def show_colours(self, enabled):
        if self.page != enabled:
            self.cancel()
            self.page = enabled

    def swatches(self, deck):
        eng = self.mixer.decks[deck]
        if eng.program:
            return [
                (k, tuple(int(255 * x + 0.5) for x in rgb)) for k, rgb in eng.program.swatches.items()
            ]
        return [(key, eng.triggers[key].color) for key in eng.trigger_order]

    def assign(self, deck, index, value):
        names = self.swatches(deck)
        if not 0 <= index < len(names):
            return
        name = names[index][0]
        eng = self.mixer.decks[deck]
        rgb = colour(value)
        if eng.program:
            eng.program.swatches[name] = rgb
        else:
            # Trigger instances belong to imported modules. Copy before editing.
            from dataclasses import replace

            eng.triggers[name] = replace(
                eng.triggers[name], color=tuple(int(v * 255 + 0.5) for v in rgb)
            )

    def press(self, deck, row, strength=1.0):
        if self.page:
            focus = self.focus
            if row == 0:
                index = (self.target[focus] // 4) * 4 + deck
                if index < len(self.swatches(focus)):
                    self.target[focus] = index
            else:
                self.assign(focus, self.target[focus], list(PALETTE.values())[(row - 1) * 4 + deck])
            return
        label = self.mixer.trigger_label(deck, row)
        if label is None:
            return
        key = (deck, row)
        if self.mixer.trigger_hold(deck, label):
            self.release(*key)
            handle = self.mixer.fire(deck, label, strength)
            if handle is not None:
                self.held[key] = handle
        elif self.quant:
            self.pending.append((deck, row, strength, self.clock))
        else:
            self._hit(deck, row, strength)

    def _hit(self, deck, row, strength):
        self.mixer.fire(deck, self.mixer.trigger_label(deck, row), strength)
        self.flash[deck, row] = self.clock + 0.14

    def release(self, deck, row):
        handle = self.held.pop((deck, row), None)
        if handle is not None:
            handle.release()

    def tick(self, features, dt):
        self.clock += dt
        phase = float(features.beat)
        boundary = features.beat_hit or self.phase > 0.6 and phase < 0.3
        if features.beat_confidence < 0.4:  # no steady beat, so the next kick will do
            boundary = boundary or any(e.kind == "kick" for e in features.events or ())
        self.phase = phase
        waiting = []
        for deck, row, strength, at in self.pending:
            if boundary or not self.quant or not features.beat_confidence or self.clock - at >= 0.6:
                self._hit(deck, row, strength)
            else:
                waiting.append((deck, row, strength, at))
        self.pending = waiting

    def cells(self):
        """Row-major (label, RGB8, selected) records. One column per program."""
        if self.mixer.vparams.blackout:
            return [("", (0, 0, 0), False)] * 16
        if self.page:
            targets = self.swatches(self.focus)
            selected = self.target[self.focus]
            start = selected // 4 * 4
            cells = [
                (name, rgb, i == selected)
                for i, (name, rgb) in enumerate(targets[start : start + 4], start)
            ]
            cells += [("", (0, 0, 0), False)] * (4 - len(cells))
            chosen = targets[selected][1] if selected < len(targets) else None
            return cells + [(name, rgb, rgb == chosen) for name, rgb in PAINT]
        cells = []
        for row in range(4):
            for deck, eng in enumerate(self.mixer.decks):
                key = (deck, row)
                label = self.mixer.trigger_label(deck, row)
                if label is None:
                    cells.append(("", (0, 0, 0), False))
                    continue
                active = key in self.held or self.flash.get(key, 0.0) > self.clock
                if eng.program:
                    active |= eng.program.buttons[label].active
                    rgb = eng.program.rgb(label)
                else:
                    rgb = eng.triggers[label].color
                    if not active:
                        rgb = tuple(int(x * 0.6) for x in rgb)
                if any(p[:2] == key for p in self.pending):
                    rgb = tuple(int(x * (0.3 + 0.7 * self.phase)) for x in rgb)
                elif active and eng.program and label not in eng.program.lights:
                    rgb = tuple(min(255, x + 55) for x in rgb)
                cells.append((label, rgb, active))
        return cells
