"""The menu: one button in the corner, and everything the keys do as something to click."""

from PIL import Image, ImageDraw

from .hud import HudOverlay, _load_font

WIDTH, ROW, HEAD, TOP = 330, 28, 26, 40  # at the design size, a 1280 x 800 window
MARGIN = 12
INK, DIM, ACCENT, PICKED = "#e5eaf1", "#a9b9c9", "#ffda91", "#24405c"


class Menu:
    """``rows()`` gives ``(name, words, key, on)`` for each line, or just a heading's words.

    ``on`` is True or False for a switch, and None for something that just happens.
    """

    def __init__(self, ctx, rows, do):
        self.rows, self.do = rows, do
        self.hud = HudOverlay(ctx) if ctx is not None else None
        self.open = False
        self.at = None  # the line under the mouse
        self.spots = []  # (y0, y1, name) in the picture
        self.scale = 1.0
        self._shown = None

    def _point(self, x, y, window, buffer):
        return ((x * buffer[0] / max(1, window[0]) - MARGIN) / self.scale,
                (y * buffer[1] / max(1, window[1]) - MARGIN) / self.scale)

    def _on(self, x, y, window, buffer):
        """``(is it on the menu, the name of the line there)``."""
        u, v = self._point(x, y, window, buffer)
        wide, tall = (WIDTH, self.height()) if self.open else (self.button_width(), TOP - 6)
        if not (0 <= u < wide and 0 <= v < tall):
            return False, None
        return True, next((name for y0, y1, name in self.spots if y0 <= v < y1), None)

    def move(self, x, y, window, buffer) -> None:
        self.at = self._on(x, y, window, buffer)[1]

    def press(self, x, y, window, buffer) -> bool:
        """True if the click was on the menu. A click anywhere else shuts it."""
        on, name = self._on(x, y, window, buffer)
        if not on:
            self.open = False
        elif name == "menu":
            self.open = not self.open
        elif name is not None:
            self.do(name)
        return on

    # --- Drawing ---
    @staticmethod
    def button_width() -> int:
        return 96

    def height(self) -> int:
        return TOP + sum(HEAD if isinstance(r, str) else ROW for r in self.rows()) + 8

    def size(self) -> tuple[int, int]:
        """How much of the corner it takes, in the window's own dots."""
        wide, tall = (WIDTH, self.height()) if self.open else (self.button_width(), TOP - 6)
        return round(wide * self.scale), round(tall * self.scale)

    def fit(self, w, h) -> None:
        """Big enough to read and hit, and small enough to be all on screen."""
        self.scale = max(0.4, min(w / 1280, h / 800, (h - 2 * MARGIN) / self.height()))

    def render(self, w, h) -> None:
        self.fit(w, h)
        shows = (self.scale, self.open, self.at, self.rows() if self.open else None)
        if self._shown != shows:
            self.hud.set_image(self.image())
            self._shown = shows
        self.hud.render(w, h, margin=MARGIN)

    def image(self):
        k = self.scale
        font, small = _load_font(max(8, round(15 * k))), _load_font(max(8, round(12 * k)))
        wide, tall = self.size()
        img = Image.new("RGBA", (wide, tall), (9, 14, 24, 235))
        p = ImageDraw.Draw(img)
        self.spots = [(0, TOP - 6, "menu")]

        for i in range(3):  # drawn, as not every font has the sign
            p.rectangle((14 * k, (11 + 6 * i) * k, 28 * k, (12.5 + 6 * i) * k), fill=ACCENT if self.open or self.at == "menu" else INK)
        p.text((38 * k, 18 * k), "Menu", font=font, fill=INK, anchor="lm")
        if not self.open:
            return img
        p.text(((WIDTH - 14) * k, 18 * k), "keys", font=small, fill=DIM, anchor="rm")

        y = TOP
        for row in self.rows():
            if isinstance(row, str):
                p.text((14 * k, (y + HEAD / 2 + 3) * k), row.upper(), font=small, fill=DIM, anchor="lm")
                y += HEAD
                continue
            name, words, key, on, *under = row
            left = 22 if under else 0  # it belongs to the line above
            if self.at == name:
                p.rectangle((6 * k, y * k, (WIDTH - 6) * k, (y + ROW - 1) * k), fill=PICKED)
            middle = y + ROW / 2
            if on is not None:  # a switch
                p.rounded_rectangle(((14 + left) * k, (middle - 7) * k, (40 + left) * k, (middle + 7) * k), 7 * k, fill=ACCENT if on else "#37404a")
                x = left + (33 if on else 21)
                p.ellipse(((x - 5) * k, (middle - 5) * k, (x + 5) * k, (middle + 5) * k), fill="#0b111c" if on else DIM)
            room = (WIDTH - 50 - 70 - left) * k
            while font.getlength(words) > room and len(words) > 2:
                words = words[:-2].rstrip() + "…"
            p.text(((50 + left) * k, middle * k), words, font=font, fill=INK, anchor="lm")
            p.text(((WIDTH - 14) * k, middle * k), key, font=small, fill=DIM, anchor="rm")
            self.spots.append((y, y + ROW, name))
            y += ROW
        return img
