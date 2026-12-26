"""An ice lolly the size of the frame, in raspberry and lime with a line of cream, drawn in its mould ribs.
Every stab of the hook is a lick: a wide wet stripe goes up one side of the block, glossy pink at the front,
and takes the ice with it, so the lolly wears away as you listen and freezes over again behind. Sticky drips
run down the posts. When the beat goes it melts away to a single lime drip. The drop slams two whole lollies onto
the front, one raspberry and one lime, each a solid post with its half of the floor, and on the beats that follow
cream-edged bites are taken out of them. Then a top corner is bitten clean off and every two bars the next one.
Each drop is another lolly: a rocket in bands, a twister, a split.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "3426606_Lick_It_Extended", "artist": "", "bpm": 128.0, "seconds": 271}
SWATCHES = {"raspberry": "#ff0a48", "lime": "#6dff00", "cream": "#ffe6b8", "tongue": "#ff8fb0"}
KNOBS = {"ice": Knob(1.0, 0.2, 1.5), "drips": Knob(1.0, 0, 1.5)}
PADS = {"bite": Pad("fire", "cream")}
SIDES = 8          # four posts and four sides to lick
TOP = [7, 2, 6, 3]  # corners in the order they're bitten
NIPS = [(1.3, 0.75, 1.3), (-1.3, 0.05, 1.3), (0.35, -1.3, 1.3), (1.3, -0.45, 1.3),
        (-1.3, 0.95, 1.3), (1.3, 0.15, 1.3), (-1.3, -0.70, 1.3), (1.3, 1.2, 1.3)]  # one a beat after the drop
SLAM = 24  # beats the two lollies last


class Impact:
    """Hears the moment the weight lands, and the gap before it, from nothing but the sound.

    ``hit``   True on the frame it lands: louder than anything in the last few beats.
    ``age``   beats since then, 999 before the first.   ``count``  how many so far.
    ``heavy`` 0-1, the full weight is there.   ``hush``  0-1, it has just gone quiet.
    ``gone``  beats since the full weight left.   ``bass``  how much of the sound is low.
    ``dark``  the same as hush, but it lets go when the quiet turns out to be a long one.
    """

    def __init__(self, ratio=1.35, share=0.3, quiet=8.0, gap=12.0, low=0.5, dip=0.72, back=9.0):
        self.ratio, self.share, self.quiet, self.gap, self.low, self.dip = ratio, share, quiet, gap, low, dip
        self.back, self.full = back, 1e-3  # back: this share of full weight straight after a hush is a hit too
        self.clear()

    def clear(self):
        self.fast = self.loud = self.bass = self.dark = self.still = self.usual = self.clock = self.heavy = self.hush = self.gone = 0.0
        self.past, self.hit, self.age, self.count = [], False, 999.0, 0

    def hear(self, wave, dt, span):
        self.hit = False
        if wave is None or len(wave) < 64 or dt <= 0:
            return self
        beats = dt / span
        self.clock, self.age = self.clock + beats, min(999.0, self.age + beats)
        mono = np.asarray(wave).mean(axis=1)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024))[7:35] / len(mono)
        rms = float(np.sqrt(np.square(mono).mean()))
        deep = float(np.sqrt(np.square(spec).sum()))
        self.bass += (min(1.5, deep / (rms + 1e-4)) - self.bass) * (1 - np.exp(-dt / 0.06))
        now = self.low * deep + (1 - self.low) * rms
        self.fast += (now - self.fast) * (1 - np.exp(-dt / 0.05))
        self.loud += (now - self.loud) * (1 - np.exp(-dt / 0.30))
        self.usual += (self.loud - self.usual) * (1 - np.exp(-beats / (4 if self.loud > self.usual else 16)))
        self.full = max(self.fast, self.full * np.exp(-dt / 900))
        self.past = [one for one in self.past if one[0] > self.clock - self.quiet]
        before = max((v for at, v in self.past if at < self.clock - 0.75), default=9.0)
        recent = max((v for at, v in self.past if at > self.clock - 2.2), default=0.0)
        self.past.append((self.clock, self.fast))
        lands = self.age > self.gap and self.fast > max(self.ratio * before, self.share * self.full)
        self.still = self.still + beats if self.hush > 0.5 else max(0.0, self.still - 2 * beats)
        if self.clock > self.quiet and (lands or self.still > 1 and self.age > 6 and self.fast > self.back * self.full):
            self.hit, self.age, self.count = True, 0.0, self.count + 1
        on = recent > 0.62 * self.full or self.age < 2
        self.gone = 0.0 if on else self.gone + beats
        self.heavy += (on - self.heavy) * (1 - np.exp(-beats / (0.15 if on else 1.0)))
        quiet = float(np.clip((self.dip - self.loud / (self.usual + 1e-4)) / 0.15, 0, 1)) if self.age > 6 else 0.0
        self.hush += (quiet - self.hush) * (1 - np.exp(-beats / (0.5 if quiet > self.hush else 0.12)))
        if self.hit:
            self.hush, self.still, self.heavy = 0.0, 0.0, 1.0
        self.dark = self.hush * float(np.clip((13 - self.still) / 4, 0, 1))
        return self


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32).copy()
    bites = []
    for k in TOP:
        dx, dy, dz = (v - np.float32(p) for v, p in zip((x, y, z), cube.corner_xyz[k]))
        teeth = 0.09 * np.abs(np.sin(9 * (np.abs(dx) - np.abs(dz)) + 7 * dy))  # scallops, so it isn't a plain ball
        bites.append((np.sqrt(dx * dx + dy * dy + dz * dz) + teeth).astype(np.float32))
    around = g.around.astype(np.float32)
    side = np.stack([np.abs((around - i / SIDES + 0.5) % 1 - 0.5) < 0.5 / SIDES for i in range(SIDES)])
    nips = []
    for px, py, pz in NIPS:
        dx, dy, dz = x - np.float32(px), y - np.float32(py), z - np.float32(pz)
        nips.append(np.sqrt(dx * dx + dy * dy + dz * dz) + 0.05 * np.abs(np.sin(16 * dy + 9 * dx)))
    floor = (g.up < 0.15) & (z > -0.2)
    pair = ((g.post & (g.quarter == 0)) | floor & (x > 0.06) | g.corner & (x > 0.8) & (z > 0.8),
            (g.post & (g.quarter == 1)) | floor & (x < -0.06) | g.corner & (x < -0.8) & (z > 0.8))
    corner = int(np.argmin(np.square(cube.corner_xyz - np.array([1.3, -1.3, -1.3])).sum(axis=1)))
    return {"hero": Hero("stab", 350, 1900), "score": Score(fade=False), "lane": g.lane.astype(np.float32),
            "up": g.up.astype(np.float32), "around": around, "x": x, "z": z, "side": side, "bites": bites, "post": g.post,
            "stick": np.isin(np.arange(cube.n), cube.route(corner, corner ^ 2)[0]), "grain": g.grain,
            "thaw": np.zeros(cube.n, np.float32), "licks": [], "n": 0, "bitten": [], "big": 999.0, "rest": 0.0,
            "nips": np.array(nips, np.float32), "pair": pair, "front": g.post & (g.quarter == 0),
            "main": Impact(1.35, 0.3, 6.0, 8.0, 0.5, 0.80), "soft": Impact(1.2, 0.3, 3.0, 24.0, 1.0), "size": 1.0, "party": 0.0, "flavour": 0, "frozen": 1.0, "turn": 0.0, "run": 0.0, "next": 8.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, up, lane = st["hero"], st["up"], st["lane"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["licks"].clear(), st["bitten"].clear()
        st["thaw"][:] = 0
        st.update(big=999.0, rest=0.0, party=0.0, frozen=1.0)
    alive = float(min(1.0, 3 * f.energy))
    main, soft = st["main"], st["soft"]
    if f.discontinuity:
        main.clear(), soft.clear()
    gone = main.gone
    main.hear(f.audio.wave, f.dt, s.span), soft.hear(f.audio.wave, f.dt, s.span)
    big = main.hit or soft.hit and gone > 8 and st["big"] > 12
    st["big"] = 0.0 if big else st["big"] + beats
    if big:
        st["size"] = float(np.clip(2 * max(main.fast / main.full, soft.fast / soft.full), 0.5, 1))
    st["rest"] = min(main.gone, st["big"])
    calm = st["rest"] > 1.5 and st["big"] > 20
    st["party"] = 1.0 if big else st["party"] + ((s.drive if st["big"] < 128 else 0.0) - st["party"]) * (1 - np.exp(-beats / 3))
    party = float(st["party"])
    red, lime, cream, pink = (np.zeros(f.cube.n, np.float32) for _ in range(4))

    # Bites: one on the drop, then the next corner every two bars, and after four a new lolly
    if f.pad["bite"].pressed and not big:
        st["big"], st["size"] = 0.0, 1.0
    if big or f.pad["bite"].pressed:
        st["flavour"] += big
        st["bitten"] = [[0.0, 0]]
        st["thaw"][:] = 0
        st["next"], st["frozen"] = 8.0, 1.0
    elif st["bitten"]:
        st["next"] -= beats
        if st["next"] < 0 and (ear.beat or st["next"] < -1):
            st["next"] = 8.0 + min(0.0, st["next"])
            if party < 0.4:
                st["bitten"] = []
            elif len(st["bitten"]) < 4:
                st["bitten"].append([0.0, len(st["bitten"])])
            else:
                st["bitten"] = [[0.0, 0]]
                st["flavour"] += 1
    # Melted in a breakdown, and frozen again over about twelve bars
    goal = np.clip((st["rest"] - 10) / 40, 0.0, 0.92) if calm else 1.0
    st["frozen"] += (goal - st["frozen"]) * (1 - np.exp(-beats / (1.5 if goal < st["frozen"] else 0.6)))

    # The ice: ribs of the mould, in one of three flavours
    st["turn"] += beats * (0.02 + 0.10 * party)
    kind = st["flavour"] % 3
    if kind == 0:  # a rocket: bands, that hop up a little on the kick
        level = up + 0.05 * ear.thump * s.drive
        cut = (level > 0.55), (level < 0.47)
        line = (level >= 0.47) & (level <= 0.55)
    elif kind == 1:  # a twister, turning
        wind = (st["around"] + 0.75 * up - np.float32(st["turn"])) * 2 % 1.0
        cut = (wind < 0.44), ((wind > 0.50) & (wind < 0.94))
        line = ~(cut[0] | cut[1])
    else:  # a split, half and half
        lean = st["x"] * np.float32(np.cos(st["turn"] * 3)) + st["z"] * np.float32(np.sin(st["turn"] * 3))
        cut = (lean > 0.12), (lean < -0.12)
        line = np.abs(lean) <= 0.12
    ribs = lane < 0.42 + 0.45 * party
    st["thaw"] = np.maximum(st["thaw"] - np.float32(beats), 0)
    ice = ribs & (st["thaw"] <= 0) & (up < 1.02 * st["frozen"] + 0.10 * (lane - 0.4))
    for one in st["bitten"]:
        one[0] += beats
        d = st["bites"][one[1]] - np.float32(1.12 * min(1.0, 0.75 + one[0] * 1.5))
        ice &= d > 0
        edge = np.abs(d) < 0.12
        snap = float(np.exp(-one[0] / 0.5))
        cream += edge * float(alive * (0.55 + 0.9 * snap))
        if one[0] < 1.2:  # the bitten piece flies off as crumbs
            red += ((d < 0) & (st["grain"] > 0.55 + 0.4 * one[0])) * float(1.1 * alive * (1 - one[0] / 1.2))
    glow = alive * k["ice"] * (0.24 + 0.14 * s.drive + 0.35 * party + 0.30 * ear.thump * max(party, 0.5 * s.drive))
    if calm:
        glow *= 0.5
    slam = st["size"] * float(np.clip((SLAM - st["big"]) / 6, 0, 1))
    glow *= 1 - 0.75 * slam
    red += (ice & cut[0]) * float(glow)
    lime += (ice & cut[1]) * float(glow * 0.8)
    cream += (ice & line) * float(glow * 0.9)

    # The stick: always there where the ice is gone
    if len(st["bitten"]) >= 3 and not calm:
        cream += (st["stick"] & ~ice & (up < 0.86)) * float(0.5 * alive * (1 - slam))

    # Drips down the posts: they hang, then run
    st["run"] += beats * (0.10 + 0.12 * ear.rumble)
    phase = (up + np.float32(st["run"]) + 7.3 * lane) % 1.0
    wet = st["post"] & (lane > 0.72)
    drop = wet & (phase < 0.035)
    trail = wet * np.clip(1 - phase / 0.32, 0, 1) * 0.55
    sour = lane > 0.86
    power = float(alive * k["drips"] * (0.9 - 0.4 * party))
    red += (trail * ~sour) * power
    lime += (trail * sour) * (0.8 * power)
    cream += drop * (0.9 * power)

    # Gone quiet: it all melts to one drip on one post, unless the quiet turns out to be long
    melt = float(np.clip((st["rest"] - 1.5) / 5, 0, 1) * np.clip((24 - st["rest"]) / 4, 0, 1)) if calm else 0.0
    if melt > 0:
        for sheet in (red, lime, cream):
            sheet *= 1 - 0.97 * melt
        behind = up - 1.05 + (st["rest"] * 0.16) % 1.25
        lime += (st["front"] & (behind > 0) & (behind < 0.16)) * float(0.75 * alive * melt)

    # The drop: two whole lollies on the front, and a bite on every beat
    if slam > 0.01:
        size = float(alive * slam * (0.82 + 0.35 * np.exp(-st["big"] / 1.2)))
        one, two = st["pair"]
        solid = np.ones(f.cube.n, bool)
        taken = int(min(st["big"] % 8, 7.99))  # the first is whole for a beat, and after eight there's a new pair
        for k in range(taken):
            d = st["nips"][k] - 0.48
            solid &= d > 0
            fresh = float(np.exp(-(st["big"] % 8 - k - 1) / 0.5))
            cream += ((one | two) & (np.abs(d) < 0.075)) * (size * (0.55 + 0.6 * fresh))
        for sheet in (red, lime):
            sheet *= ~(one | two)
        gloss = (up * 3 - np.float32(st["run"]) * 2) % 1.0 < 0.22
        red += (one & solid & ~gloss) * size
        pink += (one & solid & gloss) * size
        lime += (two & solid) * (size * np.where(gloss, 0.45, 1.0).astype(np.float32))

    # The hook: every stab a lick up one side
    if h.note:
        st["n"] += 1
        st["licks"] = st["licks"][-3:] + [[0.0, (st["n"] * 3) % SIDES]]
    for one in st["licks"]:
        front = np.float32(one[0] / 0.75 * 1.25)
        one[0] += beats
        if one[0] > 1.6:
            continue
        here = st["side"][one[1]]
        gone = front - up
        st["thaw"][here & (gone > 0) & (gone < 0.4)] = 2.5
        fade = float(alive * np.exp(-max(0.0, one[0] - 0.8) / 0.25) * (1 - 0.95 * melt) * (1 - 0.8 * slam))
        if fade < 0.02:
            continue
        tip = here & (gone > 0) & (gone < 0.20)
        wetness = here & (gone >= 0.20) & (gone < 0.62)
        for sheet in (red, lime):
            sheet *= 1 - fade * (tip | wetness)
        cream += tip * (0.75 * fade)
        pink += (tip * 0.9 + wetness * 0.55) * fade
    rgb += np.stack((red, lime, cream, pink), 1).astype(np.float32) @ np.stack([c[v] for v in ("raspberry", "lime", "cream", "tongue")])
    f.light("bite", c["cream"], 0.3 + 0.7 * st["frozen"])
