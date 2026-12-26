"""He doesn't love you: a silk rose stands beside a real one. Two green stems are neighbouring posts, two red blooms
sit on top. Every sung syllable opens another petal on the live rose, which leans after a small gold sun walking past
them both, blushes, tires and droops at dusk; the silk one stays the same flawless scarlet and never once turns.
When the bottom falls out of the track there's one bare stem left. On the beat it comes back a rose the size of the cube
bursts open from that corner, crimson with gold lips, over the floor and the far side. The first time a flame then
climbs the silk stem and its petals shrivel into black beads. After that the live one has won: it's a briar that climbs
edge by edge round the frame, each landing blooms out of a different corner, and it flowers in a new one every two bars."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "3 He Doesn't Love You (Hook N Sling Vocal Mix)", "artist": "", "bpm": 130.0, "seconds": 452}
SWATCHES = {"silk": "#FF1220", "blush": "#FF5C78", "crimson": "#C00028", "dusk": "#5A1048",
            "stem": "#1E8A2C", "sun": "#FFC040", "flame": "#FF6A08", "ember": "#FF2A00"}

SILK, LIVE = 7, 6                       # neighbours on top of two posts
SUNWAY = (3, 7, 5, 1)                   # the sun goes round this square, right past the silk one
BRIAR = (4, 6, 7, 3, 2, 0, 1, 5, 4)     # the way the briar climbs
BURSTS = (6, 1, 3, 4, 2, 5)              # the corner each landing blooms from


class Land:
    """Hears the weight of the track arrive. There's no map of this song on the deck, so the ear has to do it.

    ``drop`` is True on the frame it lands, ``drops`` counts them, ``since`` is beats since, ``count`` whole beats
    since, ``storm`` 0-1 while the weight lasts, ``cut`` the light left while the bottom has just fallen out, and
    ``turn`` picks a new version of the drop each time. It carries on over jumps, so a cue never repeats itself.
    """

    def __init__(self, leap=1.35, rest=40, floor=0.62, hold=1.0, box=16, keep=0.45, least=0.02):
        self.leap, self.rest, self.floor, self.hold, self.box = leap, rest, floor, hold, box
        self.keep, self.least, self.turn = keep, least, -1
        self.clear()

    def clear(self):
        self.past, self.clock, self.top, self.now, self.wide, self.low, self.gap = [], 0.0, 1e-3, 0.0, 0.0, 0.0, 0.0
        self.since, self.quiet, self.drops, self.count, self.storm, self.hush, self.cut = 999.0, 0.0, 0, 0, 0.0, 0.0, 1.0
        self.hit, self.drop, self.heavy = 9.0, False, False

    def follow(self, f, s):
        if f.discontinuity:
            self.clear()
        beats, wave, self.drop = f.dt / s.span, f.audio.wave, False
        x = f.audio.bass * 0.3
        if wave is not None and len(wave) >= 64:  # only the bottom end
            total = np.cumsum(np.asarray(wave, np.float32).mean(axis=1))
            x = float(np.sqrt(np.square((total[self.box:] - total[:-self.box]) / self.box).mean()))
        self.clock += beats
        self.since = min(999.0, self.since + beats)
        self.past.append((self.clock, x))
        while self.past[0][0] < self.clock - 14:
            self.past.pop(0)
        self.now = max(v for at, v in self.past if at > self.clock - 1.1)  # the loudest hit of the last beat
        before = max((v for at, v in self.past if at < self.clock - 0.6), default=9.0)
        self.top = max(self.now, self.top * np.exp(-beats / 1500))
        back = self.gap > 0 and x > 0.8 * self.top  # straight back in after a gap
        leapt = x > self.leap * before and x > self.floor * self.top
        due = self.since > self.rest or self.since > 8 and x > 2.5 * self.hit  # or far bigger than the last one
        if self.clock > 24 and due and x > self.least and (back or leapt):
            self.drop = self.heavy = True
            self.since, self.count, self.low, self.hit = 0.0, 0, 0.0, x
            self.drops += 1
            self.turn += 1
        self.wide += (self.now - self.wide) * (1 - np.exp(-beats / 2))
        if self.since > 10:
            self.heavy = self.heavy and self.wide > self.keep * self.top
        self.quiet = 0.0 if self.heavy else self.quiet + beats
        self.count += s.ear.beat and self.since > 0.5
        self.storm += (self.heavy - self.storm) * (1 - np.exp(-beats / (0.05 if self.heavy else 3)))
        self.low = self.low + beats if self.since > 8 and self.now < 0.55 * before else 0.0
        gone = self.low > self.hold and f.energy > 0.02
        self.gap = 2.0 if gone else self.gap - beats
        self.hush += (gone - self.hush) * (1 - np.exp(-beats / (0.15 if gone else 0.4)))
        if self.drop:
            self.hush = 0.0
        self.cut = 1 - 0.94 * self.hush * float(np.clip(2 - self.low / 8, 0, 1))
        return self


def setup(cube):
    at = Place(cube)
    path = [cube.route(a, b) for a, b in zip(BRIAR, BRIAR[1:])]
    way = np.full(cube.n, 99.0, np.float32)
    for k, (idx, along) in enumerate(path):
        way[idx] = np.minimum(way[idx], k + along)
    side = at.post & (at.x > 0)
    return {"hero": Hero("voice", 260, 1300), "score": Score(fade=False), "turn": Land(1.35, hold=0.8), "at": at, "way": way,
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
    won = tn.storm > 0.25 and (tn.turn % 3 != 0 or tn.since > 24)
    if tn.drop:
        st["burn"], st["grow"], st["bloom"] = 0.0, 0.0, 0
        st["shells"] = []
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
    silk_here = (max(0.0, 1 - st["burn"] / 6) if tn.since < 64 else 1.0) * (1 - tn.hush)
    if won:
        silk_here = 0.0
    rgb[st["silkpost"]] += c["stem"] * (0.50 * silk_here)
    rgb[st["livepost"]] += c["stem"] * 0.62
    if ear.beat and s.drive > 0.4:
        st["sap"].append(0.0)
    st["sap"] = [v + beats * 0.45 for v in st["sap"] if v < 1.1][-4:]
    for v in st["sap"]:
        rgb[st["livepost"]] += (c["stem"] * 2.2 * np.clip(1 - np.abs(g.up[st["livepost"]] - v) / 0.07, 0, 1)[:, None])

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
        rgb += c["stem"] * (drawn * (0.18 + 0.9 * st["thorn"] * (0.35 + 0.65 * ear.thump)))[:, None]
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
    if tn.hush > 0.01:                  # one bare stem is all that's left
        keep = np.full(g.n, 1 - tn.hush, np.float32)
        keep[st["livepost"]] = 1
        rgb *= keep[:, None]

    # --- the two blooms, last. The silk one never changes; the live one lives --------------------
    if silk_here > 0.01:
        size = 0.62 * (0.35 + 0.65 * silk_here)
        idx, w = petals(xyz, st["corner"][SILK], size, 0.0)
        shade = c["silk"] * silk_here ** 0.5
        rgb[idx] = shade * (w * 0.85 * (1 - tn.hush))[:, None]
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
        rgb[idx] = shade * (w * (0.6 + 0.6 * h.shine + 0.35 * st["fresh"]) * (1 - tn.hush))[:, None]

    # --- the landing: a rose as big as the cube, open on the beat, then closing back to its corner --------
    if tn.since < 14 and tn.heavy:
        root = st["corner"][BURSTS[tn.turn % 6]]
        size = 0.9 + 3.2 * min(1.0, tn.since / 0.8) ** 0.7
        size = size - 3.0 * np.clip((tn.since - 5) / 9, 0, 1) ** 1.5
        away = np.sqrt(np.square(xyz - root).sum(axis=1))
        angle = np.arctan2(xyz[:, 1] - root[1], xyz[:, 0] - root[0] + 0.7 * (xyz[:, 2] - root[2])) / TAU
        wound = (away / 0.85 - (2 if tn.turn % 2 == 0 else -3) * angle - 0.12 * tn.since) % 1.0      # petals wound round each other
        on = away < size
        rgb *= np.where(on, 0.0, 0.5)[:, None]
        petal = on * (wound < 0.62) * (0.40 + 0.60 * (wound / 0.62) ** 2) * (0.85 + 0.15 * ear.thump)
        lip = on * (wound > 0.50) * (wound < 0.62)
        near = np.clip(1 - away / 3.2, 0, 1)[:, None]
        rgb += (c["silk"] + (c["crimson"] - c["silk"]) * near) * (petal * (1 - 0.8 * lip))[:, None]
        rgb += (c["sun"] if tn.turn % 2 == 0 else c["blush"] * 1.1) * (lip * 1.0)[:, None]
