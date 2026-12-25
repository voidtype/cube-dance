"""Hardware-agnostic Traktor F1 control state.

Written by either the virtual on-screen panel or MIDI input; read by the mapping.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

# Function buttons (top two rows on the F1). Order matters for the panel layout.
BUTTONS: tuple[str, ...] = (
    "SYNC",
    "QUANT",
    "CAPTURE",
    "SHIFT",
    "REVERSE",
    "TYPE",
    "SIZE",
    "BROWSE",
)


@dataclass
class ControlState:
    knobs: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5, 0.5])  # FILTER 1-4
    # Faders are per-deck volumes (Phase 5): deck 1 up, the rest silent at launch.
    faders: list[float] = field(default_factory=lambda: [0.85, 0.0, 0.0, 0.0])
    buttons: dict[str, bool] = field(default_factory=lambda: {b: False for b in BUTTONS})
    p: int = 0  # 2-digit display value (Phase 5: the focused deck's preset index)
    p_mod: int = 100  # encoder wrap (the app sets this to the preset count so it wraps cleanly)
    focus_deck: int = 0  # selected channel/deck (bottom-row button or fader touch)
    pads: list[bool] = field(default_factory=lambda: [False] * 16)
    pad_glow: list[float] = field(default_factory=lambda: [0.0] * 16)  # UI glow per pad
    knobs_found: bool = False  # a controller just told us where its knobs are; nobody turned them
    colour_page: bool = False
    colour_delta: int = 0
    gestures: deque = field(default_factory=deque)

    @property
    def pad_queue(self):
        return [(c, r) for c, r, v, _, _ in self.gestures if v is not None]

    def step_encoder(self, delta: int) -> None:
        if self.colour_page:
            self.colour_delta += delta
        else:
            self.p = (self.p + int(delta)) % max(1, self.p_mod)

    def toggle(self, name: str) -> None:
        if name in self.buttons:
            self.buttons[name] = not self.buttons[name]

    def press_pad(self, col: int, row: int, strength=1.0) -> None:
        self.gestures.append((col, row, strength, self.colour_page, self.focus_deck))
        self.pad_glow[row * 4 + col] = 1.0

    def release_pad(self, col: int, row: int) -> None:
        self.gestures.append((col, row, None, self.colour_page, self.focus_deck))

    def dispatch(self, surface):
        surface.quant = self.buttons["QUANT"]
        while self.gestures:
            col, row, value, page, focus = self.gestures.popleft()
            surface.focus = focus
            surface.show_colours(page)
            if value is None:
                surface.release(col, row)
            else:
                surface.press(col, row, value)
        surface.focus = self.focus_deck
        surface.show_colours(self.colour_page)
        if self.colour_delta:
            n = len(surface.swatches(self.focus_deck))
            if n:
                surface.target[self.focus_deck] = (
                    surface.target[self.focus_deck] + self.colour_delta
                ) % n
            self.colour_delta = 0
