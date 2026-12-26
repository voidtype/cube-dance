"""Simple CDJ: two decks that play from the rekordbox library, in a window of their own.

Run it beside ``cube-dance --cdj``, which follows it as it would real players.
"""

from __future__ import annotations

import argparse
from time import monotonic, sleep

import moderngl_window as mglw
import numpy as np

from .cdj import CdjMix
from .cdj_link import CdjSender
from .render.hud import HudOverlay
from .render.mixer import CdjPanel

HELP = ["L  load a song    1 / 2  play deck A / B    Left/Right  jump 4 beats (Shift 16)    Y  sync",
        "Grab the top waveform to drag or scratch. Click the lower one to seek.    Space  play or pause the deck you used last"]


class CdjWindow(mglw.WindowConfig):
    gl_version = (3, 3)
    title = "Simple CDJ"
    window_size = (1280, 620)
    aspect_ratio = None
    resizable = True
    vsync = True
    mix: CdjMix
    sender: CdjSender | None = None
    mute = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.wnd.exit_key = None  # Esc closes the search
        self.panel = CdjPanel(self.ctx, self.mix)
        self.panel.hud.grow = True
        ratio = self.wnd.buffer_size[0] / max(1, self.wnd.size[0])
        self.text = HudOverlay(self.ctx, font_size=round(19 * ratio))
        self.search = None  # what's been typed while picking a song
        self.pick = 0
        self.load_to = 0
        self.skip = False
        self.shift = False
        self.shown = None
        self.next_frame = 0.
        self.owed = 0.  # blocks of sound still to make when there's no sound card
        self.left = getattr(getattr(self.wnd, "mouse", None), "left", 1)
        if not self.mute:
            self.mix.start()

    # --- Finding a song ---
    def open_search(self, deck: int) -> None:
        self.search, self.pick, self.load_to, self.skip = "", 0, deck, True

    def found(self):
        return self.mix.library.search(self.search)

    def lines(self) -> list[str]:
        if self.search is None:
            trouble = [f"No sound: {self.mix.error}"] if self.mix.error and not self.mute else []
            return trouble + HELP
        found = self.found()
        lines = [f"LOAD ON DECK {'AB'[self.load_to]}: {self.search}_"]
        for i, s in enumerate(found):
            about = "  ".join(part for part in (f"{s.bpm:.0f} BPM" if s.bpm else "not analysed", s.key,
                                                f"{int(s.seconds) // 60}:{int(s.seconds) % 60:02}" if s.seconds else "", s.path.suffix[1:]) if part)
            lines.append(f"{'>' if i == self.pick else ' '} {s.title[:40]}{'  ·  ' + s.artist[:24] if s.artist else ''}  ·  {about}")
        if not found:
            lines.append("  nothing like that" if self.search.strip() else "  type part of a title or artist")
        return lines + ["Enter  load    Left/Right  deck    Up/Down  choose    Esc  close"]

    def search_key(self, key) -> None:
        keys = self.wnd.keys
        found = self.found()
        if key == keys.ESCAPE:
            self.search = None
        elif key == keys.BACKSPACE:
            self.search, self.pick = self.search[:-1], 0
        elif key in (keys.LEFT, keys.RIGHT):
            self.load_to = 1 - self.load_to
        elif key in (keys.UP, keys.DOWN) and found:
            self.pick = (self.pick + (1 if key == keys.DOWN else -1)) % len(found)
        elif key == keys.ENTER and found:
            self.mix.load(self.load_to, found[self.pick])
            self.search = None

    # --- Window events ---
    def on_render(self, time: float, frame_time: float) -> None:
        spare = self.next_frame - monotonic()  # a hidden window isn't held to the screen's rate
        if spare > 0:
            sleep(spare)
        self.next_frame = monotonic() + 1 / 60
        if self.mute or self.mix.error:  # no sound card to keep time
            self.owed += min(.25, frame_time) * self.mix.sr / 512
            while self.owed >= 1:
                self.owed -= 1
                self.mix.render(np.empty((512, 2), "f4"))
        if self.panel.wants is not None:
            self.open_search(self.panel.wants)
            self.skip, self.panel.wants = False, None
        self.wnd.use()
        self.ctx.clear(.02, .03, .05)
        w, h = self.wnd.buffer_size
        lines = self.lines()
        if lines != self.shown:
            self.shown = lines
            self.text.set_text(lines)
        self.panel.render(time, w, h)
        self.text.render(w, h)

    def on_key_event(self, key, action, modifiers) -> None:
        keys, mix = self.wnd.keys, self.mix
        self.shift = bool(getattr(modifiers, "shift", False))
        if action == keys.ACTION_RELEASE and key == keys.L:
            self.skip = False
        if action != keys.ACTION_PRESS:
            return
        if self.search is not None:
            self.search_key(key)
        elif key == keys.L:
            self.open_search(mix.spare_deck())
        elif key in (keys.NUMBER_1, keys.NUMBER_2):
            mix.control(int(key == keys.NUMBER_2), "play")
        elif key == keys.SPACE:
            mix.control(mix.selected, "play")
        elif key == keys.Y:
            mix.control(mix.selected, "sync")
        elif key in (keys.LEFT, keys.RIGHT):
            mix.control(mix.selected, "jump", (4 if key == keys.RIGHT else -4) * (4 if self.shift else 1))

    def on_unicode_char_entered(self, char: str) -> None:
        if self.search is None:
            return
        if self.skip:  # the key that opened the search
            self.skip = False
            if char.lower() == "l":
                return
        if char.isprintable() and len(self.search) < 40:
            self.search, self.pick = self.search + char, 0

    def _point(self, x, y):
        return self.panel.hud.image_point(x, y, self.wnd.size, self.wnd.buffer_size, bottom=True)

    def on_mouse_press_event(self, x, y, button) -> None:
        point = self._point(x, y)
        if button == self.left and point:
            self.panel.press(*point, shift=self.shift)

    def on_mouse_drag_event(self, x, y, dx, dy) -> None:
        if self.panel.drag:  # it may leave the panel while held
            self.panel.move(self.panel.hud.image_x(x, self.wnd.size, self.wnd.buffer_size))

    def on_mouse_release_event(self, x, y, button) -> None:
        self.panel.release()

    def on_close(self) -> None:
        self.mix.close()
        if self.sender is not None:
            self.sender.close()


def main(argv: list[str] | None = None) -> int:
    from .rekordbox import Library

    parser = argparse.ArgumentParser(prog="simple-cdj", description="Two simple CDJs for Cube Dance, playing from your rekordbox library.")
    parser.add_argument("--mute", action="store_true", help="Play no sound here. Cube Dance still gets it.")
    ns, extra = parser.parse_known_args(argv)
    try:
        mix = CdjMix(Library.open())
    except RuntimeError as exc:
        parser.error(str(exc))
    print(f"{len(mix.library.songs)} songs in your rekordbox library. Press L to load one.")
    try:
        sender = CdjSender(mix)
    except OSError as exc:
        parser.error(f"Couldn't start the decks ({exc}). Is another Simple CDJ open?")
    CdjWindow.mix, CdjWindow.sender, CdjWindow.mute = mix, sender, ns.mute
    if not any(a in ("-wnd", "--window") for a in extra):
        extra += ["--window", "glfw"]
    mglw.run_window_config(CdjWindow, args=extra)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
