"""Controls for the slots a program leaves empty, so there's always something to play.

A deck has four knobs and four pads. A program's own come first, and these take what's left. They work
on the finished picture, so they fit any program, and do nothing at all until somebody touches them.
"""

from __future__ import annotations

import math

import numpy as np

KNOBS = {  # where each one rests, from 0 to 1
    "colour": 0.5,  # turns every colour round the wheel, half a turn either way
    "power": 0.5,   # dimmer to the left, brighter to the right
    "trails": 0.0,  # light lingers after it has gone
    "pump": 0.0,    # everything breathes with the beat
}
PADS = {  # what each does when pressed
    "flash": "fire",   # every light, in the picture's own colour
    "ring": "fire",    # a ring of light out of the middle
    "spin": "hold",    # a bright beam going round for as long as it's held
    "sparks": "hold",  # white glitter for as long as it's held
}
SLOTS = 4
CALM = 0.36  # seconds between two flashes at least, so hammering the pad can't strobe
_TURN = np.array([[1, 1, 1]] * 3, np.float32) / 3
_ACROSS = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], np.float32) / math.sqrt(3)


def fill(own, extra):
    """The names from ``extra`` that fit after a program's own, never one it already has."""
    taken = {str(name).lower() for name in own} | ({"color", "hue"} & {str(name).lower() for name in own} and {"colour"})
    return [name for name in extra if name not in taken][: max(0, SLOTS - len(own))]


def turned_colours(rgb, turn):
    """The same picture with its colours ``turn`` of the way round the wheel. Greys stay as they are."""
    a = 2 * math.pi * turn
    wheel = math.cos(a) * np.eye(3, dtype=np.float32) + (1 - math.cos(a)) * _TURN + math.sin(a) * _ACROSS
    return np.maximum(rgb @ wheel.T, 0)


class Spare:
    def __init__(self, cube, knobs, pads):
        self.knobs, self.pads, self.cube = knobs, pads, cube
        self.held = {}
        self.old = None  # the light that lingers
        self.ago = {"flash": 99.0, "ring": 99.0}
        self.level = {"spin": 0.0, "sparks": 0.0}
        self.where, self.busy = 0.0, False
        self.tint = np.ones(3, np.float32)
        self.map = None
        self.rng = np.random.default_rng(7)  # its own, so a show's dice fall the same

    def press(self, label):
        """Returns True if the pad has to be let go of again."""
        if PADS[label] == "hold":
            self.held[label] = True
            return True
        if self.ago[label] >= CALM:
            self.ago[label] = 0.0
        return False

    def release(self, label):
        self.held.pop(label, None)

    def lit(self, label):
        return label in self.held or self.ago.get(label, 99.0) < 0.25

    def _places(self):
        if self.map is None:
            p = self.cube.xyz / np.abs(self.cube.xyz).max()
            self.map = (np.sqrt((p * p).sum(1)) / math.sqrt(3), np.arctan2(p[:, 0], p[:, 2]) / (2 * math.pi) % 1.0)
        return self.map

    def draw(self, values, audio, dt, out):
        """Change the picture ``out`` in place. ``values`` are the knobs, 0 to 1, by name."""
        turn = values.get("colour", 0.5) - 0.5
        if abs(turn) > 0.01:
            out[:] = turned_colours(out, turn)

        playing = {k: v < 1.6 for k, v in self.ago.items()}
        for k in self.ago:
            self.ago[k] = min(99.0, self.ago[k] + dt)
        for k in self.level:
            goal = float(k in self.held)
            self.level[k] += (goal - self.level[k]) * (1 - math.exp(-dt / (0.04 if goal else 0.18)))
            if self.level[k] < 0.004:
                self.level[k] = goal * self.level[k]
        busy = any(playing.values()) or any(self.level.values())
        if busy:
            if not self.busy:  # a pad has just been pressed: take the colour the picture is now
                total = np.ones(len(out), np.float32) @ out
                if total.max() > 0.01 * len(out):
                    self.tint = total / total.max()
            self._pads(audio, dt, out)
        self.busy = busy

        pump = values.get("pump", 0.0)
        if pump > 0.01:
            out *= 1 - 0.85 * pump * (1 - math.exp(-3.2 * (float(getattr(audio, "beat", 0.0)) % 1.0)))
        trails = values.get("trails", 0.0)
        if trails > 0.01:
            if self.old is None or self.old.shape != out.shape:
                self.old = out.copy()
            self.old *= math.exp(-dt / (0.05 + 1.6 * trails * trails))
            np.maximum(self.old, out, out=self.old)
            out[:] = self.old
        else:
            self.old = None
        power = values.get("power", 0.5)
        if abs(power - 0.5) > 0.01:
            out *= power * 2 if power < 0.5 else 1 + 1.6 * (power - 0.5)

    def _pads(self, audio, dt, out):
        far, round_ = self._places()
        span = 60.0 / (getattr(audio, "bpm", 0) or 125.0)
        flash = math.exp(-self.ago["flash"] / 0.22) if self.ago["flash"] < 1.6 else 0.0
        if flash > 0.01:
            out += self.tint * (0.85 * flash) + 0.15 * flash
        if self.ago["ring"] < 1.6:
            reach = 0.45 + self.ago["ring"] / (2 * span) * 0.75
            edge = np.clip(1.3 - np.abs(far - reach) / 0.05, 0, 1)
            out += (0.5 + 0.5 * self.tint) * edge[:, None]
        if self.level["spin"] > 0.004:
            self.where = (self.where + dt / (2 * span)) % 1.0
            behind = (self.where - round_) % 1.0
            beam = np.exp(-behind / 0.07) + np.exp(-((behind + 0.5) % 1.0) / 0.07)
            out *= 1 - 0.5 * self.level["spin"]
            out += (0.35 + 0.65 * self.tint) * (beam * self.level["spin"])[:, None].astype(np.float32)
        if self.level["sparks"] > 0.004:
            spark = self.rng.random(len(out)) < 0.03 * self.level["sparks"]
            out[spark] = np.maximum(out[spark], 1.0)
