"""He doesn't love you: a silk rose stands beside a real one. Two green stems are neighbouring posts, two red blooms
sit on top. Every sung syllable opens another petal on the live rose, which leans after a small gold sun walking past
them both, blushes, tires and droops at dusk; the silk one stays the same flawless scarlet and never once turns.
The drop holds a flame to them. It climbs the silk stem, the perfect petals shrivel into black beads that drip off the
wire, and the live rose throws deep crimson petals right across the cube. Six bars on, and straight away at
the next drop, the live one has won: it's a briar that climbs edge by edge round the frame, and it flowers in a new corner every two bars."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "3 He Doesn't Love You (Hook N Sling Vocal Mix)", "artist": "", "bpm": 130.0, "seconds": 452}
SWATCHES = {"silk": "#FF1220", "blush": "#FF5C78", "crimson": "#C00028", "dusk": "#5A1048",
            "stem": "#1E8A2C", "sun": "#FFC040", "flame": "#FF6A08", "ember": "#FF2A00"}

SILK, LIVE = 7, 6                       # neighbours on top of two posts
SUNWAY = (3, 7, 5, 1)                   # the sun goes round this square, right past the silk one
BRIAR = (4, 6, 7, 3, 2, 0, 1, 5, 4)     # the way the briar climbs


class Turn:
    """Hears the track step up to full weight. This song has no map on the deck, so the ear has to do it."""

    def __init__(self, step=1.4):
        self.step = step
        self.clear()

    def clear(self):
        self.fast = self.slow = self.wide = self.full = 1e-3
        self.since, self.drops, self.heard = 999.0, 0, 0.0
        self.drop = self.heavy = False
        self.storm = 0.0

    def follow(self, f, s):
        beats = f.dt / s.span
        if f.discontinuity:
            self.clear()
        wave = f.audio.wave
        loud = f.audio.bass * 0.3 if wave is None or len(wave) < 16 else \
            float(np.sqrt(np.mean(np.square(np.asarray(wave).mean(axis=1)))))
        self.fast += (loud - self.fast) * (1 - np.exp(-beats / 0.8))
        self.wide += (loud - self.wide) * (1 - np.exp(-beats / 3))
        self.slow += (loud - self.slow) * (1 - np.exp(-beats / np.clip(self.heard, 1, 13)))
        self.full = max(self.wide, self.full * np.exp(-beats / 4000))
        self.heard = self.heard + beats if loud > 0.004 else 0.0
        self.since = min(999.0, self.since + beats)
        up = self.heard > 24 and self.fast > self.step * self.slow and self.fast > 0.86 * self.full and s.ear.rumble > 0.45
        self.drop = bool(self.since > 40 and f.audio.beat < 0.5 and up)
        if self.drop:
            self.since, self.heavy = 0.0, True
            self.drops += 1
        elif self.since > 12:
            self.heavy = self.drops > 0 and self.wide > (0.60 if self.heavy else 0.78) * self.full
        self.storm += (self.heavy - self.storm) * (1 - np.exp(-beats / (0.3 if self.heavy else 3)))
        return self


def setup(cube):
    at = Place(cube)
    path = [cube.route(a, b) for a, b in zip(BRIAR, BRIAR[1:])]
    way = np.full(cube.n, 99.0, np.float32)
    for k, (idx, along) in enumerate(path):
        way[idx] = np.minimum(way[idx], k + along)
    side = at.post & (at.x > 0)
    return {"hero": Hero("voice", 260, 1300), "score": Score(), "turn": Turn(1.4), "at": at, "way": way,
            "silkpost": side & (at.z > 0), "livepost": side & (at.z < 0),
            "corner": np.asarray(cube.corner_xyz, np.float32), "xyz": np.asarray(cube.xyz, np.float32),
            "thorn": (way * 9) % 1.0 < 0.22, "open": 0.35, "sun": 0.0, "lean": np.zeros(3, np.float32),
            "sap": [], "shells": [], "burn": 0.0, "beads": [], "grow": 0.0, "bloom": 0, "fresh": 0.0, "tired": 0.0}


def petals(xyz, centre, size, turn, layers=2.3):
    """A rose cut by the frame: overlapping hard-lipped petals wound in a spiral."""
    p = xyz - centre
    d = np.sqrt(np.square(p).sum(axis=1))
    near = np.flatnonzero(d < size)
    q, dn = p[near], d[near] / size
    angle = np.arctan2(q[:, 1], q[:, 0] + 0.7 * q[:, 2]) / TAU
    wound = (dn * layers - angle * 2 + turn) % 1.0
    lip = np.where(wound < 0.74, 0.22 + 0.95 * (wound / 0.74) ** 2, 0.0) * (1.1 - 0.35 * dn)
    return near, np.where(dn < 0.16, 1.0, lip)


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    tn = st["turn"].follow(f, s)
    ear, beats, xyz = s.ear, f.dt / s.span, st["xyz"]
    if f.discontinuity:
        st["sap"], st["shells"], st["beads"] = [], [], []
        st["burn"] = st["grow"] = 0.0
    won = tn.storm > 0.25 and (tn.drops >= 2 or 24 < tn.since < 999)
    if tn.drop:
        st["burn"], st["grow"], st["bloom"] = 0.0, 0.0, 0
        st["shells"] = [[0.0, 1.0]]
        st["beads"] = []

    # --- the sun walks the front square, an edge every eight beats ------------------------------
    st["sun"] = (st["sun"] + beats / 8) % 4
    k = int(st["sun"])
    a, b = st["corner"][SUNWAY[k]], st["corner"][SUNWAY[(k + 1) % 4]]
    sun = a + (b - a) * (st["sun"] - k)
    far = np.sqrt(np.square(xyz - sun).sum(axis=1))
    high = 0.5 + 0.5 * sun[1] / 1.3     # low sun, dusk
    rgb += c["sun"] * (np.clip((0.17 - far) / 0.04, 0, 1) * 0.9 + np.clip(1 - far / 0.5, 0, 1) ** 2 * 0.25)[:, None]

    # --- stems. Sap climbs the live one on each beat, the silk one is only wire ------------------
    silk_here = max(0.0, 1 - st["burn"] / 6) if tn.since < 64 else 1.0
    if won:
        silk_here = 0.0
    rgb[st["silkpost"]] += c["stem"] * (0.16 * silk_here)
    rgb[st["livepost"]] += c["stem"] * 0.26
    if ear.beat and s.drive > 0.4:
        st["sap"].append(0.0)
    st["sap"] = [v + beats * 0.45 for v in st["sap"] if v < 1.1][-4:]
    for v in st["sap"]:
        rgb[st["livepost"]] += (c["stem"] * 1.6 * np.clip(1 - np.abs(g.up[st["livepost"]] - v) / 0.07, 0, 1)[:, None])

    # --- the drop: a flame up the silk stem, petals into beads -----------------------------------
    burning = tn.since < 24 and not won
    if burning:
        st["burn"] += beats
        top = min(1.0, st["burn"] / 4)
        idx = np.flatnonzero(st["silkpost"] | ((g.gaps[:, SILK] < 0.42) & (top >= 1)))
        lick = (g.up[idx] * 5 - st["burn"] * 2.0 + g.lane[idx]) % 1.0
        body = (g.up[idx] < top) * (lick < 0.55) * np.clip(1.4 - st["burn"] / 16, 0, 1)
        tip = np.clip(1 - np.abs(g.up[idx] - top) / 0.09, 0, 1) * (st["burn"] < 5)
        rgb[idx] += c["flame"] * body[:, None] * (0.75 + 0.35 * ear.thump) + c["sun"] * tip[:, None] * 1.2
        if ear.beat and st["burn"] > 3:
            st["beads"].append([1.0, len(st["beads"]) % 3])
    for bead in st["beads"]:
        bead[0] -= beats * 0.16
        where = np.array([1.3, bead[0] * 2.6 - 1.3, 1.3], np.float32)
        if bead[1]:                     # off along the two rails first, then gone
            where = st["corner"][SILK] + (st["corner"][3 if bead[1] == 1 else 6] - st["corner"][SILK]) * (1 - bead[0]) * 0.5
        gap = np.sqrt(np.square(xyz - where).sum(axis=1))
        rgb += c["ember"] * (np.clip((0.085 - gap) / 0.03, 0, 1) * max(0.0, bead[0]))[:, None]
    st["beads"] = [v for v in st["beads"] if v[0] > 0.02][-9:]

    # --- after the second drop: the briar and its flowers ----------------------------------------
    if won:
        st["grow"] = min(8.0, st["grow"] + beats / 4)
        head = st["grow"]
        drawn = st["way"] < head
        rgb += c["stem"] * (drawn * (0.10 + 0.9 * st["thorn"] * (0.35 + 0.65 * ear.thump)))[:, None]
        rgb += c["sun"] * (np.clip(1 - np.abs(st["way"] - head) / 0.07, 0, 1) * (head < 8))[:, None]
        if ear.beat and int(tn.since + 0.5) % 8 == 0:
            st["bloom"] += 1
            st["fresh"] = 0.0
        st["fresh"] = min(1.0, st["fresh"] + beats / 1.2)
        for back in (0, 1, 2):
            n = st["bloom"] - back
            if n < 0:
                continue
            here = BRIAR[1 + n % 7]
            size = (0.95 * (1 - (1 - st["fresh"]) ** 3) if back == 0 else 0.62 - 0.17 * back) * (0.92 + 0.14 * h.level)
            idx, w = petals(xyz, st["corner"][here], max(size, 0.05), 0.12 * tn.since * (back == 0))
            rgb[idx] += (c["silk"] * 0.35 + c["crimson"] * 0.65) * (w * (1.0, 0.5, 0.25)[back])[:, None]

    # --- petals thrown off by the live rose: scalloped shells across the frame --------------------
    if tn.storm > 0.6 and not won and (h.note or ear.beat) and (not st["shells"] or st["shells"][-1][0] > 1.15):
        st["shells"].append([0.0, 1.0 if h.note else 0.8])
    root = st["corner"][BRIAR[1 + st["bloom"] % 7] if won else LIVE]
    if st["shells"]:
        away = np.sqrt(np.square(xyz - root).sum(axis=1))
        angle = np.arctan2(xyz[:, 1] - root[1], xyz[:, 0] - root[0] + 0.7 * (xyz[:, 2] - root[2]))
        for shell in st["shells"]:
            shell[0] += beats * 0.62
            r = shell[0]
            cup = r * (0.86 + 0.14 * np.cos(angle * 5 + r))
            w = np.clip((0.15 + 0.06 * r - np.abs(away - cup)) / 0.03, 0, 1) * shell[1] * max(0.0, 1.25 - r / 4.0)
            rgb += (c["crimson"] + (c["silk"] - c["crimson"]) * 0.5 * shell[1]) * w[:, None]
        st["shells"] = [v for v in st["shells"] if v[0] < 4.4][-4:]
    rgb *= s.light

    # --- the two blooms, last. The silk one never changes; the live one lives --------------------
    if silk_here > 0.01:
        size = 0.62 * (0.35 + 0.65 * silk_here)
        idx, w = petals(xyz, st["corner"][SILK], size, 0.0)
        shade = c["silk"] * silk_here ** 0.5
        rgb[idx] = shade * (w * 0.85 * s.hero_light)[:, None]
    if not won:
        st["tired"] += (np.clip((s.calm - 6) / 24, 0, 1) - st["tired"]) * (1 - np.exp(-beats / 3))
        tired = st["tired"] * (1 - 0.6 * h.level)
        goal = 0.30 + 0.30 * h.level + 0.45 * tn.storm + 0.08 * high - 0.08 * tired
        st["open"] += (goal - st["open"]) * (1 - np.exp(-beats / (0.18 if goal > st["open"] else 1.1)))
        st["fresh"] = 1.0 if h.note else st["fresh"] * np.exp(-beats / 0.6)
        to = (sun - st["corner"][LIVE]) * 0.14
        to[1] = min(0.0, to[1]) - 0.75 * tired
        st["lean"] += ((to - st["lean"]) * (1 - np.exp(-beats / 2.5))).astype(np.float32)
        idx, w = petals(xyz, st["corner"][LIVE] + st["lean"], st["open"] * 1.05, 0.5 * st["open"] + 0.03 * f.t)
        mix = np.clip(0.75 * high + 0.3 * h.level - 0.8 * tn.storm - tired, 0, 1)
        shade = c["crimson"] + (c["blush"] - c["crimson"]) * mix
        shade = shade + (c["dusk"] - shade) * min(0.75, 0.8 * tired)
        rgb[idx] = shade * (w * (0.6 + 0.6 * h.shine + 0.35 * st["fresh"]) * s.hero_light)[:, None]
