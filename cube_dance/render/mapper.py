"""The buttons that hang beside a strip in mapping mode."""

import numpy as np
from PIL import Image, ImageDraw

from .hud import HudOverlay, _load_font

BUTTONS = (("next", "Next"), ("flip", "Flip"), ("cancel", "Cancel"))
WIDE, TALL, GAP = 84, 34, 6  # at the design size, a 1280 x 800 window
# The cube looks the same from every side, so its sides are named. Left and right are the crowd's.
SIDES = (("FRONT (crowd)", (0, -1.3, 2.)), ("BACK", (0, -1.3, -2.)), ("LEFT", (-2., -1.3, 0)), ("RIGHT", (2., -1.3, 0)))


def on_screen(cam, points, w, h) -> np.ndarray:
    """Where these are in the picture, leaving out any behind the camera."""
    seen = np.c_[points, np.ones(len(points))] @ (cam.proj_matrix() @ cam.view_matrix()).T
    seen = seen[seen[:, 3] > 0]
    return np.c_[(seen[:, 0] / seen[:, 3] + 1) / 2 * w, (1 - seen[:, 1] / seen[:, 3]) / 2 * h]


def ray(cam, x, y, window) -> tuple[np.ndarray, np.ndarray]:
    """From the camera through the mouse: ``(start, direction)``."""
    back = np.linalg.inv(cam.proj_matrix() @ cam.view_matrix())
    u, v = 2 * x / max(1, window[0]) - 1, 1 - 2 * y / max(1, window[1])
    near, far = (back @ np.array([u, v, z, 1.]) for z in (-1., 1.))
    near, far = near[:3] / near[3], far[:3] / far[3]
    return near, (far - near) / np.linalg.norm(far - near)


class MapButtons:
    def __init__(self, ctx) -> None:
        self.hud = HudOverlay(ctx) if ctx is not None else None
        self.sides = []
        for words, where in SIDES if ctx is not None else ():
            sign = HudOverlay(ctx, font_size=16)
            sign.set_text([words])
            self.sides.append((sign, np.array([where], float)))
        self.scale = 1.0
        self.at = None  # top left, in the picture's own dots. None: not showing
        self._shown = None

    def size(self) -> tuple[int, int]:
        return round((len(BUTTONS) * (WIDE + GAP) + GAP) * self.scale), round((TALL + 2 * GAP) * self.scale)

    def put(self, cam, points, w, h) -> None:
        """Hang them to the right of these lights, but always on screen."""
        self.scale = max(.6, min(w / 1280, h / 800))
        if points is None:
            self.at = None
            return
        seen = on_screen(cam, points, w, h)
        wide, tall = self.size()
        x, y = 12., h / 2
        if len(seen):
            px, py = seen.T
            x, y = px.max() + 18 * self.scale, (py.min() + py.max() - tall) / 2
            if x + wide > w - 12:  # no room on that side
                x = px.min() - 18 * self.scale - wide
        self.at = float(np.clip(x, 12, max(12, w - 12 - wide))), float(np.clip(y, 12, max(12, h - 12 - tall)))

    def press(self, x, y, window, buffer) -> str | None:
        """The button here, "" for the space between them, or None if this isn't on them."""
        if self.at is None:
            return None
        u = (x * buffer[0] / max(1, window[0]) - self.at[0]) / self.scale
        v = (y * buffer[1] / max(1, window[1]) - self.at[1]) / self.scale
        wide, tall = (n / self.scale for n in self.size())
        if not (0 <= u < wide and 0 <= v < tall):
            return None
        i, rest = divmod(u - GAP, WIDE + GAP)
        return BUTTONS[int(i)][0] if 0 <= i < len(BUTTONS) and rest < WIDE and GAP <= v < GAP + TALL else ""

    def image(self) -> Image.Image:
        k = self.scale
        img = Image.new("RGBA", self.size(), (9, 14, 24, 235))
        p, font = ImageDraw.Draw(img), _load_font(max(8, round(15 * k)))
        for i, (name, words) in enumerate(BUTTONS):
            x = GAP + i * (WIDE + GAP)
            main = name == "next"
            p.rounded_rectangle((x * k, GAP * k, (x + WIDE) * k, (GAP + TALL) * k), 6 * k, fill="#ffda91" if main else "#24405c")
            p.text(((x + WIDE / 2) * k, (GAP + TALL / 2) * k), words, font=font, fill="#0b111c" if main else "#e5eaf1", anchor="mm")
        return img

    def render(self, cam, w, h) -> None:
        for sign, where in self.sides:
            for x, y in on_screen(cam, where, w, h):
                wide, tall = sign.image_size
                sign.render(w, h, at=(x - wide / 2, y - tall / 2))
        if self.at is None:
            return
        if self._shown != self.scale:
            self.hud.set_image(self.image())
            self._shown = self.scale
        self.hud.render(w, h, at=self.at)
