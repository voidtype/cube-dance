"""A clapperboard as big as the cube, facing the crowd. The top rail is the fixed stick, striped black
and white; the loose stick hinges at the top left and comes down round the frame so slowly it takes the
whole build, thinning as it goes, while one crimson mark on the floor waits for the actor to breathe on it.
At the drop it claps shut, the red record light comes on and the scene plays: a fat crimson line races
round the front. Every phrase the board claps again and the line restarts from the same mark on another
take, a new way round. The snare flips the stripes, the kick hits the marks. In the second drop two lines
run at each other and cut through each other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Begin Again", "artist": "Knife Party", "bpm": 128.0, "seconds": 357}
SWATCHES = {"stick": "#f4f7ff", "line": "#ff0028", "record": "#ff1200", "hot": "#ffd9cf"}
KNOBS = {"line": Knob(2.0, 0.6, 3.0), "sticks": Knob(1.0, 0.3, 1.3)}
PADS = {"clap": Pad("fire", "stick")}


class Weight:
    """Finds this song's drops by weight alone: suddenly much louder than the last bar, with the full bass."""

    def __init__(self, ratio=1.42, loud=0.95, hold=40, still=0.0, start=56, bass=0.85, first=0.95, rest=6, wait=0):
        self.ratio, self.loud, self.hold, self.still, self.start, self.gap, self.under = ratio, loud, hold, still, start, 0.0, 0.0
        self.bass, self.first, self.rest = bass, first, rest
        self.wait = wait
        self.top, self.full, self.fast, self.low, self.ref, self.slow = 0.05, 0.03, 0.0, 0.0, 0.0, 0.0
        self.since, self.heard, self.drops, self.on, self.drop, self.quiet, self.act = 999.0, 0.0, 0, False, False, 0.0, 0

    def hear(self, f, beats, drop=False):
        if f.discontinuity:
            self.on, self.since, self.quiet, self.ref = False, 999.0, 0.0, 9.0
        wave = f.audio.wave
        if wave is None or len(wave) < 64 or beats <= 0:
            self.drop = False
            return self
        w = np.asarray(wave).mean(axis=1)
        rms = float(np.sqrt(np.square(w).mean()))
        bass = float(np.sqrt(np.square(np.abs(np.fft.rfft(w * np.hanning(len(w))))[1:6]).sum())) / len(w) * 2
        near, far = 1 - np.exp(-beats / 0.25), 1 - np.exp(-beats / 4)
        self.fast += (rms - self.fast) * near
        self.low += (bass - self.low) * near
        self.ref += (rms - self.ref) * far if self.ref < 5 else rms - self.ref
        self.slow += (bass - self.slow) * far
        self.top = max(self.top * np.exp(-beats / 900), self.top + (rms - self.top) * (1 - np.exp(-beats / 6)))
        self.full = max(self.full * np.exp(-beats / 900), self.full + (bass - self.full) * (1 - np.exp(-beats / 6)))
        self.since, self.heard = min(999.0, self.since + beats), self.heard + (rms > 0.03) * beats
        # A held breath: how long it was nearly silent just now
        self.gap = min(2.0, self.gap + beats) if self.fast < 0.52 * self.top else max(0.0, self.gap - 0.7 * beats)
        self.drop = drop or (self.heard > self.start and self.since > self.hold and self.fast > self.ratio * self.ref
                             and self.low > self.bass * self.full and self.fast > (self.loud if self.drops else self.first) * self.top and self.gap >= self.still
                             and (self.quiet >= self.wait or self.fast > 1.22 * self.top))
        if self.drop:
            self.on, self.since, self.drops = True, 0.0, self.drops + 1
        self.under = self.under + beats if self.slow < 0.4 * self.full else 0.0
        if self.since > 24 and self.under > self.rest:
            self.on = False
        self.quiet = 0.0 if self.on or self.slow > 0.6 * self.full else self.quiet + beats * (self.under > 0 or self.quiet > 0)
        self.act = int(self.since // 32) if self.on else 0
        return self


def setup(cube):
    at = Place(cube)
    # Seen from the front and drawn right through to the back: the angle round the hinge, top left
    along, down = (at.x + 1) / 2, (1 - at.y) / 2
    swing = np.arctan2(np.maximum(down - 0.08, 0), np.maximum(along - 0.04, 0.001)) / (np.pi / 2)
    reach = np.hypot(along, down)
    # Once round the picture frame from the mark, bottom left, clockwise: 0 to 4
    x, y = at.x, at.y
    lap = np.select([x < -0.7, y > 0.7, x > 0.7, y < -0.7],
                    [(y + 1) / 2, 1 + (x + 1) / 2, 2 + (1 - y) / 2, 3 + (1 - x) / 2], -1.0).astype(np.float32)
    front, back = at.z > 0.7, at.z < -0.7
    ring = np.flatnonzero(front | back)
    marks = [np.flatnonzero(at.gaps[:, i] < 0.19) for i in (1, 3, 5)]
    return {"hero": Hero("lead", 320, 1300), "score": Score(fade=False), "weight": Weight(), "at": at,
            "swing": swing.astype(np.float32), "reach": reach.astype(np.float32), "lap": lap,
            "ring": ring, "way": lap[ring], "behind": back[ring], "top": (y > 0.7) & (front | back),
            "far": np.where(front, 1.0, np.where(back, 0.6, 0.0)).astype(np.float32), "near": front.astype(np.float32),
            "marks": marks, "lamp": np.flatnonzero(at.gaps[:, 7] < 0.19),
            "open": 0.0, "clap": 99.0, "take": 0, "act": 0, "flip": 0, "run": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    w = st["weight"].hear(f, beats)
    if f.discontinuity:
        st.update(open=0.0, clap=99.0, act=0, run=0.0)
    st["clap"] += beats
    st["flip"] ^= int(ear.snap)

    again = w.on and w.act != st["act"]
    st["act"] = w.act
    if w.drop or again or f.pad["clap"].pressed:
        st["clap"] = st["run"] = 0.0
        st["take"] = st["take"] + 1 if again else 0
    clap = st["clap"]

    # The mouth: as long as the build to open, shut for the scene, a gulp before each new take
    if w.on:
        left = 32 - w.since % 32
        goal = 0.5 * float(np.clip((4 - left) / 3, 0, 1))
        st["open"] += (goal - st["open"]) * (1 - np.exp(-beats / (0.5 if goal > st["open"] else 0.06)))
    else:
        st["open"] = min(1.0, st["open"] + beats / (64 if w.drops else 230))
    wide = st["open"]

    white, reach = c["stick"], st["reach"]
    far = st["far"] if w.on else st["near"]  # only the front waits, the whole set plays
    sticks, busy = f.knob["sticks"], s.drive
    stripe = (reach * 4 + 0.5 * st["flip"] * (busy > 0.5)) % 1 < 0.5
    dim = 0.60 - 0.42 * wide if not w.on else 1.0
    level = st["top"] * stripe * (dim + 0.25 * ear.thump * busy)
    if wide > 0.01:
        part = (st["swing"] < wide) & ~st["top"] & (far > 0)
        level = level + part * ~stripe * dim
        level = level + (part & (st["swing"] > wide - 0.05)) * (0.25 + 0.4 * ear.thump * busy)  # the stick itself
    rgb += (level * far * sticks)[:, None] * white

    lap = st["lap"]
    if not w.on:
        # The mark breathes. The line rehearses up the near post, further for each held note, bigger with the beat
        rgb[st["marks"][0]] += (0.35 + 0.65 * h.shine * h.level) * c["line"]
        go = 0.25 + 0.75 * h.held + 0.5 * busy * ear.thump
        fade = 1 - 0.72 * wide
        rgb += (((lap >= 0) & (lap < go)) * far * fade * (0.25 + 0.35 * h.level * h.shine + 0.35 * busy * ear.thump))[:, None] * c["line"]
    else:
        # Recording. The kick stamps the marks
        rgb[st["lamp"]] = (1.0 if w.since % 2 < 1.25 else 0.12) * c["record"]
        for i in st["marks"]:
            rgb[i] += 0.9 * ear.thump * c["line"]

        # The scene. Each take goes round another way
        st["run"] += beats * (0.8 + 0.5 * h.level)
        run, kind, two = st["run"], (st["take"] + w.drops - 1) % 4, w.drops % 2 == 0
        size = min(f.knob["line"], 0.3 + run) * (0.8 + 0.35 * ear.rumble)
        ring = st["ring"]
        run = run - st["behind"] * (2.0 if kind > 1 else 0.5)  # the far side plays it late
        glow, tip = np.zeros(len(ring), np.float32), np.zeros(len(ring), bool)
        for j in range(2 if two else 1):
            way = st["way"] if (kind + j) % 2 == 0 else (4 - st["way"]) % 4
            tail = np.where(way <= run, (run - way) % 4, 99.0)
            long = size * (0.75 if two else 1.0)
            line = tail < long
            if kind == 1 or j:
                line = line & ((tail * 3.2) % 1 < 0.7)  # shot in jump cuts
            glow += line * (1.0 - 0.45 * tail / max(long, 0.1))
            tip |= tail < 0.22 + 0.14 * ear.thump
        far = far[ring]
        rgb[ring] += (glow * far)[:, None] * c["line"] + (tip * far)[:, None] * c["hot"]

    # Clap: the whole board for an instant, then only the top stick
    if clap < 1.6:
        jaw = float(np.exp(-clap / 0.55))
        rgb *= 1 - 0.7 * jaw
        shut = (st["swing"] < 1.05 - clap / 0.45) | st["top"]
        rgb += (shut * ((reach * 4) % 1 < 0.55) * jaw * st["far"])[:, None] * white
