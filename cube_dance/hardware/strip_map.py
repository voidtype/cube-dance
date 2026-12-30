"""Which real strip is where on the cube, and which way round it runs.

``fixture_map.toml`` holds our best guess. A :class:`StripMap` corrects it with what someone saw on
the real cube, in mapping mode: "the strip wired as A is really in the place of B, starting from the
other end". The model and every look keep their own order. Only the lights sent out are swapped, by
:meth:`StripMap.order`.

It's saved as ``strip_map.json`` beside the ``fixture_map.toml`` in use, after every click.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FILE = "strip_map.json"


@dataclass(frozen=True)
class Place:
    name: str  # the strip fixture_map.toml puts here
    flip: bool = False  # it starts at the other end


class StripMap:
    """``slices`` is ``{strip name: (first light, how many)}``, in wiring order."""

    def __init__(self, slices: dict[str, tuple[int, int]], path: str | Path | None = None) -> None:
        self.slices, self.path = dict(slices), Path(path) if path else None
        self.names = list(self.slices)
        self.places: dict[str, Place] = {}
        self.problem = ""
        if self.path and self.path.exists():
            self._load()

    def _load(self) -> None:
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))["strips"]
            found = {strip: Place(p["place"], p.get("flip", False) is True) for strip, p in saved.items()}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            self.problem = f"can't read {self.path} ({type(exc).__name__}: {exc}), so it isn't used"
            try:  # the next click would save over it
                os.replace(self.path, self.path.with_suffix(".broken.json"))
                self.problem += f". Kept as {self.path.with_suffix('.broken.json').name}"
            except OSError:
                pass
            return
        lost = 0
        for strip, place in found.items():
            if strip in self.slices and place.name in self.slices and self.fits(strip, place.name) and not self.strip_at(place.name):
                self.places[strip] = place
            else:
                lost += 1
        if lost:
            self.problem = f"{lost} strips in {self.path.name} don't match fixture_map.toml any more, so they need mapping again"

    def save(self) -> None:
        if self.path is None:
            return
        rows = {s: {"place": self.places[s].name, "flip": self.places[s].flip} for s in self.names if s in self.places}
        part = self.path.with_suffix(".part")
        part.write_text(json.dumps({"strips": rows}, indent=1) + "\n", encoding="utf-8")
        os.replace(part, self.path)

    def fits(self, strip: str, place: str) -> bool:
        return self.slices[strip][1] == self.slices[place][1]

    def strip_at(self, place: str) -> str | None:
        """The strip that was mapped to this place."""
        return next((s for s, p in self.places.items() if p.name == place), None)

    def put(self, strip: str, place: str, flip: bool = False) -> None:
        if not self.fits(strip, place):
            raise ValueError(f"{strip} and {place} have different numbers of lights")
        if self.strip_at(place) not in (None, strip):
            raise ValueError(f"{place} is taken")
        self.places[strip] = Place(place, flip)

    def rows(self, strip: str) -> np.ndarray:
        """The model's lights that ``strip`` shows, from the strip's first light to its last."""
        place = self.places.get(strip, Place(strip))
        first, n = self.slices[place.name]
        rows = np.arange(first, first + n)
        return rows[::-1] if place.flip else rows

    def order(self) -> np.ndarray:
        """``colors[order]`` turns the model's lights into the real strips' order.

        A strip nobody has mapped stays where ``fixture_map.toml`` has it.
        """
        return np.concatenate([self.rows(s) for s in self.names]) if self.names else np.zeros(0, int)


def strip_map_for(model) -> StripMap:
    """The saved map for a :class:`HardwareCubeModel`, or an empty one."""
    config = model.mapping.config.path
    return StripMap(model.fixture_slices, config.with_name(FILE) if config else None)
