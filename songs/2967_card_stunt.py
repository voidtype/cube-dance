"""A card stunt in a stadium, for a song called Anthem. The frame is a stand full of seats, each with a
card: violet one side, lime the other, and dark while it's down. You see every card turn. Pictures,
chevrons, bars, squares and diamonds, are made a flip at a time and jump on with each kick and snare,
a white row lifts to the height of the tune, and in the quiet parts a wave of standing people runs
along the front. Before the drop the cards go down from the roof to the floor; on it they all turn, from
the middle of the floor up both posts and over the roof, in one roar.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Anthem Feat. Camille (Original mix)", "artist": "Brookes Brothers", "bpm": 174, "seconds": 226}
SWATCHES = {"violet": "#7a18ff", "lime": "#a8ff10", "white": "#fff4ff"}
ROW = 0.25  # one seat, where 1 is half the frame


class Weight:
    """How loud and how low it really is, and the moment the bass lands, even if no deck says so."""

    def __init__(self):
        self.peak, self.top, self.low, self.slow, self.fast = 0.5, 0.10, 0.0, 0.05, 0.0
        self.amp, self.held, self.since = 0.3, 0.0, 0.0
        self.slam = False

    def hear(self, f, span):
        wave, dt = f.audio.wave, f.dt
        self.since += dt / span
        self.slam = False
        if wave is None or len(wave) < 64 or dt <= 0:
            self.amp += (min(1.0, f.energy) - self.amp) * 0.2
            self.low = f.audio.bass
            return self
        mono = np.asarray(wave).mean(axis=1)
        loud = float(np.sqrt(np.square(mono).mean()))
        total = np.cumsum(mono)
        n = max(2, len(mono) // 12)
        low = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
        self.fast += (low - self.fast) * (1 - np.exp(-dt / 0.05))
        self.top = max(self.fast, self.top * np.exp(-dt / 200))
        self.held = self.held + dt if self.fast > 0.5 * self.top else 0.0
        self.slam = self.held > 0.12 and self.slow < 0.32 * self.top and self.since > 24
        self.slow += (low - self.slow) * (1 - np.exp(-dt / 1.6))
        self.peak = max(0.3, self.peak * np.exp(-dt / 200), self.peak + (loud - self.peak) * (1 - np.exp(-dt / 0.4)))
        self.amp += (min(1.0, loud / self.peak) - self.amp) * (1 - np.exp(-dt / 0.35))
        self.low = min(1.0, self.fast / self.top)
        if self.slam:
            self.since = 0.0
        return self


def setup(cube):
    at = Place(cube)
    xyz = np.stack((at.x, at.y, at.z), 1)
    seat = np.round(xyz / ROW)
    names, which = np.unique(seat.astype(int), axis=0, return_inverse=True)
    which = np.asarray(which).reshape(-1)
    cx, cy, cz = (names * ROW).T
    side = (np.abs(cz) < 0.8) & (np.abs(cx) > 0.7)
    thin = np.abs(xyz).argmin(axis=1)  # the way the edge runs
    part = np.abs(xyz - seat * ROW)[np.arange(cube.n), thin] / (ROW / 2)
    part[at.corner] = 0.0
    m = len(names)
    return {
        "hero": Hero("lead", 420, 1300), "score": Score(), "ears": Weight(), "rng": cube.rng, "seat": which, "part": part,
        "u": np.where(side, cz, cx), "v": cy, "z": cz, "ring": np.where(cy < -0.7, np.abs(cx), np.where(cy > 0.7, 4 - np.abs(cx), 2 + cy)) / 4,  # floor, posts, roof
        "front": np.flatnonzero(cz > 0.6), "back": cz < -0.6, "level": np.where(cz < -0.6, 0.45, np.where(cz < 0.6, 0.75, 1.0)),
        "old": np.zeros(m, int), "new": np.zeros(m, int), "turn": np.ones(m), "snap": np.zeros(m),
        "clock": 0.0, "count": 0, "gap": 9.0, "wave": 0.0, "note": 0.0, "row": 0.0, "since": 999.0, "drops": 0, "beats": 0,
    }


def picture(act, u, v, n):
    """What each seat should hold up: 0 down, 1 violet, 2 lime."""
    if act == 0:  # chevrons climbing
        k = np.floor((v - np.abs(u)) * 2 - n + 0.01) % 4
        return np.where(k == 0, 1, np.where(k == 2, 2, 0))
    if act == 1:  # tall bars marching sideways
        k = np.floor((u + 1) * 2 - n + 0.01) % 4
        return np.where(k == 0, 2, np.where(k == 1, 1, 0))
    if act == 2:  # big squares that swap
        k = (np.floor(2 * u + 0.01) + np.floor(2 * v + 0.01) + 2 * (n % 2) + n // 4) % 4
        return np.where(k == 0, 1, np.where(k == 2, 2, 0))
    k = np.floor((np.abs(u) + np.abs(v)) * 2 - n + 0.01) % 4  # diamonds opening
    return np.where(k == 0, 2, np.where(k == 3, 1, 0))


def render(f, rgb):
    s, c = f.state, f.colour
    score = s["score"].follow(f, s["hero"])
    hero, ear, span = s["hero"], score.ear, score.span
    w, beats = s["ears"].hear(f, span), f.dt / span
    if f.discontinuity:
        s["old"][:] = s["new"][:] = 0
        s["turn"][:], s["snap"][:] = 1.0, 0.0
        s.update(since=999.0, drops=0)
    s["since"] += beats
    if (score.drop or w.slam) and s["since"] > 20:
        s["since"], s["beats"], w.since = 0.0, 0, 0.0
        s["drops"] += 1
        s["new"][:] = s["old"][:] = 0
        s["turn"][:] = 1.0
    since = s["since"]
    s["beats"] += ear.beat
    loud = w.amp ** 1.2
    if since < 3:
        loud = max(loud, 1.0)
    full = float(np.clip((loud - 0.55) / 0.2, 0, 1))  # the stand is full when the song is
    if since < 12:
        full = 1.0
    u, v = s["u"], s["v"]
    act = (s["beats"] // 32 + s["drops"]) % 4

    # Every kick and snare moves the picture on. In the quiet it's once a bar.
    s["gap"] += beats
    if (ear.kick or ear.snap) and s["gap"] > 0.8 and full > 0.3 or ear.beat and s["gap"] > 3.5:
        s["count"] += 1
        s["gap"] = 0.0
    s["clock"] = s["count"] + min(1.0, s["gap"] / 0.9)
    # the ends of the row are a moment late, as they always are
    n = np.floor(s["clock"] - 0.75 * np.abs(u)).astype(int)
    want = picture(act, u, v, n)
    want = np.where(s["back"] & (want == 1), 0, want)
    # The stand fills from the bottom with the song
    want = np.where(v > -0.55 + 1.6 * loud + 2 * full, 0, want)
    if score.togo < 9 and since > 20:  # cards down, from the roof to the floor
        want = np.where(s["ring"] > 0.15 + (score.togo - 1.5) / 8, 0, want)
    burst = 0.30 + since * 0.55  # and the roar, from the middle of the floor, up both posts and over the roof
    if since < 4:
        want = np.where(s["ring"] > burst, 0, np.where(want == 0, 2 if s["drops"] % 2 else 1, want))
    # Turning a card takes a third of a beat
    s["turn"] = np.minimum(1.0, s["turn"] + beats / (0.36 if since > 3 else 0.2))
    move = (s["turn"] >= 1) & (want != s["new"])
    s["old"][move], s["new"][move], s["turn"][move] = s["new"][move], want[move], 0.0
    face = np.where(s["turn"] < 0.5, s["old"], s["new"])
    width = np.abs(np.cos(np.pi * s["turn"]))

    # People on their feet, white cards up: a wave along the front
    s["wave"] += beats / (4.0 if full < 0.5 else 6.0)
    crest = -1.5 + 3.0 * (s["wave"] % 1.0)
    up = np.clip(1.6 - np.abs(u - crest) / 0.24, 0, 1) * (s["z"] > -0.3) * (1 - 0.75 * full)
    up = up * (1.0 if score.togo > 9 or since < 20 else 0.0)
    # The tune lifts one row, as high as the note
    if hero.note:
        s["row"] = np.round((-0.75 + 1.75 * np.clip(hero.pitch, 0, 1)) / ROW) * ROW
        s["note"] = 1.0
    s["note"] *= np.exp(-beats / (2.0 if hero.on else 0.6))
    up = np.maximum(up, s["note"] * (np.abs(v - s["row"]) < 0.13) * (s["z"] > 0.5) * (1 - 0.3 * full))
    # and somebody always has a flash on
    s["snap"] *= np.exp(-beats / 0.45)
    if ear.snap:
        s["snap"][s["rng"].choice(s["front"], 7, replace=False)] = 1.0
    up = np.maximum(up, s["snap"] * (0.4 + 0.6 * full))
    if since < 3:
        up = np.maximum(up, np.clip(1.5 - np.abs(s["ring"] - burst) / 0.10, 0, 1) * (s["z"] > 0.3))

    paint = np.stack((np.zeros(3), c["violet"], c["lime"]))[face]
    power = (0.20 + 0.80 * loud + 0.15 * ear.thump * full) * s["level"]
    white = np.clip(up, 0, 1) * s["level"] * (0.35 + 0.65 * loud)
    colour = paint * (power * (1 - np.clip(up, 0, 1)))[:, None] + white[:, None] * c["white"]
    width = np.where(up > 0.3, 1.0, width)
    seat = s["seat"]
    card = np.clip((0.84 * width[seat] - s["part"]) * 6, 0, 1)
    rgb += colour[seat] * card[:, None]
    np.clip(rgb, 0, 1, out=rgb)
    rgb *= score.light
