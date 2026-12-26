"""The last wall of a burnt house, seen from the street. Four charcoal uprights stand in the dark, and a
thin ember line crawls down each one in turn, leaving pale cold ash above it, until it goes out.

When the bass lands the lintel comes down: a burning beam hinged at one top corner of the front, falling
in one slow orange swing across the far post, the sill and home against its own post. All it touches
glows, reddens and goes to ash. While the bass plays, one falls from each side in turn, the growl drives
flames up from the sill, and the kicks split the charcoal open. In the hush only one grey post is left."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "In The End", "artist": "Culprate", "bpm": 140.0, "seconds": 308}
SWATCHES = {"ash": "#8ea6c4", "ember": "#c81400", "flame": "#ff5a00", "hot": "#ffd890"}
ORDER = (1, 2, 3, 0)  # which post burns next: a front one always goes first and last


class Weight:
    """How much low end there is, against the loudest lately. ``land`` is True when it comes back."""

    def __init__(self):
        self.low, self.full, self.gone, self.since, self.now, self.lately, self.land = 0.0, 1e-3, 0.0, 99.0, 0.0, 0.0, False
        self.loud = 0.0

    def hear(self, f):
        dt, wave, r = f.dt, f.audio.wave, 0.3 * f.audio.bass
        if f.discontinuity:
            self.gone, self.since, self.lately = 0.0, 99.0, 0.0
        if wave is not None and len(wave) >= 64:
            mono = np.asarray(wave).mean(axis=1, dtype=np.float64)
            c, n = np.cumsum(mono), len(mono) // 4
            total = float(np.sqrt(np.square(mono).mean()))
            self.loud = max(self.loud * np.exp(-dt / 120), self.loud + (total - self.loud) * (1 - np.exp(-dt)))
            r = float(np.sqrt(np.square((c[n:] - c[:-n]) / n).mean()))
        self.low = max(r, self.low * np.exp(-dt / 0.35))
        self.full = max(self.full * np.exp(-dt / 120), self.full + (self.low - self.full) * (1 - np.exp(-dt)), 0.3 * self.loud, 1e-3)
        self.now = min(1.0, self.low / self.full)
        self.lately += (self.now - self.lately) * (1 - np.exp(-dt / (1.0 if self.now > self.lately else 5.0)))
        self.since, self.land = self.since + dt, False
        if self.now < 0.5:
            self.gone += dt
        elif self.now > 0.72:
            self.land = self.gone > 0.7 and self.since > 5 and f.energy > 0.1
            self.since = 0.0 if self.land else self.since
            self.gone = 0.0
        return self


def setup(cube):
    at = Place(cube)
    x, y = at.x, at.y
    # The lintel's hinge is the left top corner (0) or the right one (1): how far round it each light is
    angle = np.stack([np.arctan2(np.maximum(0.93 - y, 0), np.maximum(0.93 + s * x, 0)) for s in (1, -1)])
    reach = np.stack([np.hypot(0.93 - y, 0.93 + s * x) for s in (1, -1)])
    which = np.where(at.z > 0, np.where(x < 0, 0, 1), np.where(x < 0, 2, 3))
    upright = at.post | at.corner & (np.abs(x) > 0.7) & (np.abs(at.z) > 0.7)
    depth = np.where(at.z > 0.7, 1.0, np.where(at.z < -0.7, 0.0, 0.42))
    return {"hero": Hero("bass", 45, 260), "score": Score(fade=False), "low": Weight(), "at": at,
            "angle": angle.astype(np.float32), "reach": reach.astype(np.float32), "which": which,
            "upright": upright, "depth": depth.astype(np.float32),
            "crack": (np.sin(at.up * 41 + 5 * at.lane * 6.28) + np.sin(at.up * 23 + 9 * at.lane)) > 0.75,
            "tongue": (0.55 + 0.45 * np.sin(x * 7 + at.z * 5 + 6.28 * at.lane)).astype(np.float32),
            "stud": (~at.post & ~at.corner & (at.z > 0.7) & (np.abs((x + 0.25) % 0.5 - 0.25) < 0.045)),
            "heat": np.zeros(cube.n, np.float32), "burnt": np.zeros(cube.n, np.float32),
            "swing": 99.0, "hinge": 1, "length": 6.0, "line": 0.0, "turn": 0, "kick": 0.0, "clock": 0.0,
            "raging": 0.0, "rise": 0.0, "crash": 0.0, "hit": False, "growl": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    at, h, up = st["at"], st["hero"], st["at"].up
    s, w = st["score"].follow(f, h), st["low"].hear(f)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["heat"][:] = 0
        st["burnt"][:] = 0
        st.update(swing=99.0, raging=0.0)
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    full = 1.0 if w.lately > 0.38 and w.gone < 6 * s.span and f.energy > 0.1 else 0.0
    st["raging"] += (full - st["raging"]) * (1 - np.exp(-beats / (0.3 if full else 2.0)))
    rage = st["raging"]
    # The bass stops for a moment: everything goes dark but the last embers
    room = 1 - 0.85 * float(np.clip(1.7 * (w.lately - w.now) - 0.2, 0, 1)) * (st["swing"] > 1)

    # --- the lintel falls
    st["swing"] += beats
    big = w.land or s.drop
    if big or rage > 0.6 and st["swing"] > 7.5 and (ear.kick or st["swing"] > 8.5):
        st["hinge"] ^= 1
        st["swing"], st["hit"], st["length"] = 0.0, False, 5.0 if big else 4.0
        if big:
            st["crash"] = 1.0
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.7)
    st["crash"] *= np.exp(-beats / 5)
    go = st["swing"] / st["length"]
    beam = 0.0
    if go < 1.35:
        fall = min(1.0, go) ** 1.7
        if go > 1:  # it bounces once against its own post
            fall = 1 - 0.13 * np.sin(np.pi * min(1.0, (go - 1) / 0.35))
        turn = fall * np.pi / 2
        off = np.abs(st["angle"][st["hinge"]] - turn) * st["reach"][st["hinge"]]
        thick = 0.17 + 0.07 * st["crash"]
        beam = np.clip((thick - off) * 16, 0, 1) * st["depth"] * min(1.0, (1.35 - go) * 5) * alive
        st["heat"] = np.maximum(st["heat"], beam.astype(np.float32))
    st["heat"] *= np.exp(-beats / (0.8 + 0.7 * st["crash"]))
    st["burnt"] = np.maximum(st["burnt"] * np.exp(-beats / 6), st["heat"])

    # --- the uprights: an ember line creeps down each in turn
    st["line"] += beats / 12
    if st["line"] > 1.12:
        st["line"], st["turn"] = 0.0, st["turn"] + 1
    now, last = ORDER[st["turn"] % 4], ORDER[(st["turn"] - 1) % 4]
    post = st["upright"] & (st["which"] == now)
    gone = 1.03 - st["line"]
    edge = post * np.clip(1 - np.abs(up - gone) / 0.035, 0, 1)
    glow = post * np.clip(1 - np.abs(up - gone + 0.05) / 0.13, 0, 1)
    pale = post * (up > gone) + st["upright"] * (st["which"] == last) * max(0.0, 1 - st["line"])
    quiet = 1 - rage
    # one grey post at the front never falls, and a few studs stay on the sill and the top rail
    stands = st["upright"] * (st["which"] == 0) * (1 - 0.8 * rage) * (0.30 + 0.12 * np.sin(st["clock"] * 0.39))
    dust = 0.45 + 0.55 * (at.grain > 0.35)
    ash = np.maximum(pale * 0.55, stands) * dust * (1 - 0.6 * rage)
    ash = ash + st["stud"] * (0.55 + 0.4 * st["kick"]) + 0.5 * st["burnt"] * (1 - st["heat"]) * (at.grain > 0.78)

    # --- the kicks split the charcoal, the growl pulls flames up from the sill
    split = st["upright"] * st["crack"] * st["kick"] * (0.35 + 0.75 * rage) * st["depth"]
    st["growl"] += (h.level * rage - st["growl"]) * (1 - np.exp(-dt / 0.05))
    height = st["growl"] * (0.12 + 0.42 * st["tongue"] * (0.8 + 0.3 * np.sin(st["clock"] * 3.1 + 9 * at.lane)))
    fire = np.clip((height - up) * 9, 0, 1) * (at.z > -0.7) * st["depth"]
    root = np.clip((height * 0.45 - up) * 12, 0, 1) * (at.z > -0.7) * st["depth"]
    # sparks go up on the snare
    st["rise"] += beats * (0.35 + 0.5 * rage)
    trail = (up - st["rise"] * (0.7 + 0.6 * at.lane) - at.lane) % 1.0
    spark = st["upright"] * (trail < 0.07) * (0.15 * quiet + rage * ear.crack) * alive

    heat = st["heat"]
    red = 0.9 * np.clip(heat * 2.2 - 0.35, 0, 1) * (1 - 0.5 * heat) + 0.55 * fire + 0.6 * glow * alive + 0.3 * split
    orange = np.clip(heat * 1.6 - 0.5, 0, 1) + 0.75 * root + 0.8 * split + spark + 0.5 * glow * alive
    hot = 0.22 * beam + 0.8 * edge * alive + 0.4 * spark
    layers = np.stack((ash * alive * (0.25 + 0.75 * room), red * room, orange * room, hot), 1).astype(np.float32)
    rgb += layers @ np.stack((c["ash"], c["ember"], c["flame"], c["hot"]))
