"""Mapping mode: light one real strip at a time, and click where it is on the 3D cube.

The strip runs red to green from its first light to its last, with a white dot running the same way.
The dot tells the direction even if the cube's red and green turn out to be swapped.
"""

from __future__ import annotations

import numpy as np

from .hardware.strip_map import StripMap

LAP = 1.6  # seconds for the dot to run the length of a strip
FREE, OTHER, DONE, HOVER = (.16, .16, .16), (.02, .02, .02), (0., .06, .28), (1., .65, 0.)


def runway(n: int, t: float) -> np.ndarray:
    """Red at the start, green at the finish, and a white dot on its way there."""
    at = np.linspace(0., 1., n)
    rgb = np.stack([1 - at, at, np.zeros(n)], axis=1)
    dot = (t / LAP % 1.) * (n - 1)
    white = np.clip(1.5 - np.abs(np.arange(n) - dot) / max(1., n / 50), 0., 1.)[:, None]
    return (rgb * (1 - white) + white).astype(np.float32)


class Mapper:
    def __init__(self, model, strips: StripMap) -> None:
        self.model, self.strips = model, strips
        self.hover: str | None = None  # the place under the mouse
        self.note = ""
        self.now: str | None = next((s for s in strips.names if s not in strips.places), None)
        # Which places are on each panel
        self._on = [[name for name, span in model.fixture_slices.items() if span in set(p["spans"])] for p in model.panels]
        self._center = np.array([p["center"] for p in model.panels])
        self._normal = np.array([p["normal"] for p in model.panels])
        u, v = (np.array([p[k] for p in model.panels]) for k in "uv")
        self._u, self._v = u / (u ** 2).sum(1, keepdims=True), v / (v ** 2).sum(1, keepdims=True)

    @property
    def placed(self) -> bool:
        """Has the strip that's lit been given a place?"""
        return self.now in self.strips.places

    # --- What to show ---
    def wire(self, t: float) -> np.ndarray:
        """The real strips, in their own order: only the one being asked about."""
        out = np.zeros((self.model.n, 3), np.float32)
        if self.now:
            first, n = self.strips.slices[self.now]
            out[first:first + n] = runway(n, t)
        return out

    def picture(self, t: float) -> np.ndarray:
        """The 3D cube: places still free, places done, and where the lit strip was put."""
        out = np.zeros((self.model.n, 3), np.float32)
        taken = {p.name for p in self.strips.places.values()}
        for name, (first, n) in self.strips.slices.items():
            fits = self.now is not None and self.strips.fits(self.now, name)
            out[first:first + n] = DONE if name in taken else FREE if fits else OTHER
        if self.hover:
            first, n = self.strips.slices[self.hover]
            out[first:first + n] = HOVER
        if self.placed:
            rows = self.strips.rows(self.now)
            out[rows] = runway(len(rows), t)
        return out

    def where(self) -> np.ndarray | None:
        """The lights of the place the lit strip was put, to hang the buttons beside."""
        return self.model.positions[self.strips.rows(self.now)] if self.placed else None

    def lines(self) -> list[str]:
        total, done = len(self.strips.names), len(self.strips.places)
        head = f"MAPPING   {done} of {total} strips done"
        if self.now is None:
            return [head, "Every strip has a place. Click one to change it." if done == total else "Click a strip to change it.",
                    "Esc leave"]
        first, n = self.strips.slices[self.now]
        ask = ("Does the dot run the same way on both? If not, flip it." if self.placed
               else "Click the strip that's lit up on the real cube.")
        keys = "Enter next | F flip | Backspace cancel" if self.placed else "Enter skip"
        out = [head, f"Strip {self.strips.names.index(self.now) + 1}: {self.now}, {n} lights", ask,
               f"{keys} | Left go back | Drag turn | Scroll zoom | Esc leave"]
        return out + [self.note] if self.note else out

    # --- Finding what was clicked ---
    def place_at(self, origin: np.ndarray, ray: np.ndarray) -> str | None:
        """The place nearest to where this ray first meets a panel, if it meets the panel's front.

        Only a strip of the right length can go there, so others don't count unless they're done.
        """
        toward = self._normal @ ray
        with np.errstate(divide="ignore", invalid="ignore"):
            far = ((self._center - origin) * self._normal).sum(1) / toward
            hits = origin + far[:, None] * ray - self._center
            inside = (far > 0) & (np.abs((hits * self._u).sum(1)) <= 1) & (np.abs((hits * self._v).sum(1)) <= 1)
        if not inside.any():
            return None
        panel = int(np.argmin(np.where(inside, far, np.inf)))
        if toward[panel] >= 0:  # its back
            return None
        point, best = self._center[panel] + hits[panel], None
        for name in self._on[panel]:
            if not self.strips.strip_at(name) and not (self.now and self.strips.fits(self.now, name)):
                continue
            first, n = self.strips.slices[name]
            gap = float(np.linalg.norm(self.model.positions[first:first + n] - point, axis=1).min())
            if best is None or gap < best[0]:
                best = gap, name
        return best and best[1]

    # --- What can be done. True if the map changed ---
    def click(self, place: str | None) -> bool:
        self.note = ""
        if place is None:
            return False
        there = self.strips.strip_at(place)
        if there:  # look at that one again. Nothing is ever pushed out by accident
            if there != self.now:
                self.now = there
            return False
        if self.now is None:
            return False
        self.strips.put(self.now, place)
        return True

    def flip(self) -> bool:
        if not self.placed:
            return False
        p = self.strips.places[self.now]
        self.strips.put(self.now, p.name, not p.flip)
        return True

    def cancel(self) -> bool:
        """Take the lit strip off again. It stays lit, to be put somewhere else."""
        return self.strips.places.pop(self.now, None) is not None

    def next(self) -> None:
        """On to the next strip without a place, starting again from the top."""
        names = self.strips.names
        at = names.index(self.now) + 1 if self.now else 0
        self.now = next((s for s in names[at:] + names[:at] if s not in self.strips.places), None)
        self.note = ""

    def back(self) -> None:
        """The strip before this one, whether or not it has a place."""
        names = self.strips.names
        self.now = names[(names.index(self.now) if self.now else 0) - 1]
        self.note = ""
