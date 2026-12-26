"""A dinner plate sent out of orbit: one silver disc with a lime lip tumbles end over end through the empty
cube, lit only where the frame cuts it, and throws a long violet shadow behind it. When the beat drops away
gravity turns to syrup: the plate melts into one thick run of honey that creeps down a front post and pools along
the floor, bulging with every word of the sample. The bass coming back smashes it on the spot: six solid wedges of white
and lime, one flung up or down each post and two across the floor. They spin on their own, and later the pieces glue
themselves back together, or fly as a stack of three broken saucers. Whenever the breaks run, each kick rings the plate
and a silver or lime hoop flies off it through the frame, each snare throws chips of crockery on to the next arm of every
corner, and the bass swells the shadow.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "5727783_Out_Of_Space_Original_Mix", "artist": "", "bpm": 147.08, "seconds": 301}
SWATCHES = {"silver": "#dfe6f2", "lime": "#9dff00", "gold": "#ffa310", "honey": "#ff6a00", "shadow": "#4a12c8"}
KNOBS = {"tumble": Knob(1.0, 0.2, 2.0), "thickness": Knob(1.0, 0.5, 2.0)}
PADS = {"smash": Pad("fire", "lime"), "syrup": Pad("hold", "gold")}
TAU = 2 * np.pi
SIX = np.arange(6) * TAU / 6
WAY = np.array([1, -1, 1, 1, -1, -1.0])  # which way each wedge spins
PACE = np.array([1.0, 0.7, 1.3, 0.8, 1.15, 0.6])


class Weight:
    """Hears the bass leave and come back, on the very frame it does. ``gone`` is seconds without it."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.peak = self.usual = self.heard = self.gone = self.away = 0.0
        self.full, self.since, self.count, self.hit = 0.02, 999.0, 0, False

    def follow(self, f, s):
        dt, wave, loud = f.dt, f.audio.wave, 0.3 * f.audio.bass
        if f.discontinuity:
            self.clear()
        if wave is not None and len(wave) >= 32:
            run = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
            n = len(run) // 16
            loud = float(np.sqrt(np.mean(np.square((run[n:] - run[:-n]) / n))))
        self.heard += dt if f.energy > 0.05 else 0.0
        self.since = min(999.0, self.since + dt / s.span)
        self.away = max(self.gone, self.away - 3 * dt)  # remembered for a moment while the bass swells
        self.peak = max(loud, self.peak * np.exp(-dt / 0.5))
        self.full = max(loud, self.full * np.exp(-dt / 120), 0.02)
        jump = loud > 0.5 * self.full and loud > 0.03 and loud > 2.5 * self.usual
        back = self.heard > 4 and jump and (self.away > 1.2 or loud > 4.5 * self.usual)
        self.hit = bool(self.since > 5 and (back or s.drop))
        self.usual += (self.peak - self.usual) * (1 - np.exp(-dt / 1.3))
        self.gone = self.gone + dt if self.peak < 0.42 * self.full and self.heard > 4 else 0.0
        if self.hit:
            self.since, self.gone, self.away = 0.0, 0.0, 0.0
            self.count += 1
        return self


def add(rgb, tone, much, where=None):
    """Add a colour where there's any of it. ``where`` says which lights ``much`` is about."""
    lit = np.flatnonzero(much > 0.004)
    if lit.size:
        spot, much = lit if where is None else where[lit], much[lit].astype(np.float32)
        for k in range(3):
            rgb[spot, k] += tone[k] * much


def setup(cube):
    g = Place(cube)
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "weight": Weight(), "at": g,
            "p": np.array(cube.xyz, np.float32), "pt": np.ascontiguousarray(cube.xyz.T, np.float32),
            "hoops": [], "count": 0, "chip": 9.0, "arm": 0, "bass": 0.0, "nook": g.gaps.min(axis=1).astype(np.float32),
            "way": np.abs(np.asarray(cube.corner_xyz)[g.near] - cube.xyz).argmax(axis=1), "sort": g.near % 2 + g.near // 4,
            "posts": [np.flatnonzero((g.quarter == q) & (np.minimum(np.abs(g.x), np.abs(g.z)) > 0.70)) for q in range(4)],
            "yards": np.array(cube.xyz.T, np.float32) / 1.3,
            "floor": [np.flatnonzero((g.y < -0.70) & (g.z * way > 0.70)) for way in (1, -1)], "smash": 9.0, "honey": 0.0,
            "turn": 0.6, "yaw": 0.4, "own": 0.0, "spin": np.zeros(6), "broken": 0.0, "apart": 0.0, "stack": 0.0,
            "lamp": 0.85, "syrup": 0.0, "shown": 0.0, "hit": 0.0, "lumps": []}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt, up = s.ear, f.dt, st["weight"].follow(f, s)
    beats = dt / s.span * (0 if f.freeze else -1 if f.reverse else 1)
    if f.discontinuity:
        st["lumps"] = []
        st.update(hit=0.0, smash=9.0, honey=0.0)
        st["hoops"] = []

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-dt / s.span / (up if to > st[name] else down or up)))
        return st[name]

    alive = min(1.0, 4 * f.energy)
    drive = 1.0 if up.since < 16 and up.gone < 0.4 else s.drive  # sure of itself as soon as it lands
    go = drive * alive
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.15)))
    going = drive > 0.5
    begun = s.opened >= 8 or up.count > 0
    syrup = ease("syrup", 1.0 if f.pad["syrup"].held or begun and s.calm > 2 and drive < 0.5 else 0.0, 2.0, 0.4)
    shown = ease("shown", 1.0 if up.count else min(0.35, s.opened / 90) + 0.65 * np.clip((s.opened - 90) / 40, 0, 1), 4.0, 4.0)
    if up.hit:
        shown = st["shown"] = 1.0
    st["smash"] += abs(beats)
    if up.hit or f.pad["smash"].pressed:  # on the very hit that brings the bass back
        st["hit"], st["smash"], st["syrup"], st["hoops"] = 1.0, 0.0, 0.0, []
        syrup = 0.0
    st["hit"] *= np.exp(-dt / s.span / 1.2)
    # In the thick of it: smashed, glued, a stack of saucers, smashed the other way
    act = (int(up.since // 32) + up.count - 1) % 4 if up.count else -1
    loose = going and act in (0, 3) or st["hit"] > 0.1
    broken = ease("broken", 1.0 if loose else 0.0, 0.15, 1.0)
    ease("apart", (0.42 if act == 0 else 0.15) if loose else 0.0, 0.2, 1.0)
    stack = ease("stack", 1.0 if going and act == 2 else 0.0, 0.5)

    # --- the tumble: a shove from every kick, hardly any of it in syrup
    slow = 1 - 0.86 * syrup
    st["turn"] += beats * f.knob["tumble"] * slow * TAU * (0.075 + 0.085 * ear.thump * going)
    st["yaw"] += beats * slow * 0.09
    st["own"] += beats * slow * (0.12 + 0.35 * (act == 1))
    st["spin"] += beats * WAY * PACE * TAU * (0.07 + 0.30 * ear.crack) * broken
    if not loose:  # a glued plate is flat again: unwind to the nearest half turn
        st["spin"] += (np.round(st["spin"] / np.pi) * np.pi - st["spin"]) * (1 - np.exp(-dt / s.span / 0.5))
    a, th = st["yaw"], st["turn"]
    A = np.array([np.cos(a), 0, np.sin(a)])
    B = np.cos(th) * np.array([-np.sin(a), 0, np.cos(a)]) + np.array([0, np.sin(th), 0])
    N = np.cross(A, B)
    centre = np.array([0.35 * np.sin(th * 0.31), 0.25 * np.sin(th * 0.23) - 0.45 * syrup, 0.35 * np.cos(th * 0.27)])

    # --- the six wedges. Whole, they are the plate
    phi = SIX + st["own"]
    R = np.outer(np.cos(phi), A) + np.outer(np.sin(phi), B)
    T = np.outer(-np.sin(phi), A) + np.outer(np.cos(phi), B)
    cs, sn = np.cos(st["spin"])[:, None], np.sin(st["spin"])[:, None]
    side, face = T * cs + N * sn, N * cs - T * sn
    move = centre + st["apart"] * R + stack * 0.75 * ((np.arange(6) % 3) - 1)[:, None] * N
    axes = np.concatenate((R, side, face)).astype(np.float32)
    q = axes @ st["pt"] - (axes * np.tile(move, (3, 1))).sum(axis=1).astype(np.float32)[:, None]
    out, across, flat = q[:6], np.abs(q[6:12]), q[12:]
    if syrup > 0.02:  # it sags at the rim
        flat = flat + np.float32(0.10 * syrup) * out * out * np.float32(np.sign(N[1]) or 1)
    half = f.knob["thickness"] * f.size * (0.34 + 0.06 * going + 0.07 * ear.thump * going + 0.04 * broken)
    # Hard sides. A smashed wedge is narrower, so there is dark between the pieces
    d = np.maximum(np.abs(flat) - np.float32(half), across - np.float32(0.60 - 0.07 * broken) * out - np.float32(0.02))
    least = d.min(axis=0)
    lit = np.flatnonzero(least < 0.02)
    best = d[:, lit].argmin(axis=0)
    bright, reach = np.clip(0.5 - least[lit] * np.float32(25), 0, 1), out[best, lit]
    if act == 1 and going:  # glued: every other wedge is polished, and they swap on the beat
        bright = bright * np.where((np.arange(6) + ear.beats) % 2, 1.0, 0.25).astype(np.float32)[best]
    lip = np.clip((reach - 1.98) / 0.05, 0, 1)
    if broken > 0.5:  # broken pieces: lime edges on some, silver on others
        lip = np.maximum(lip, np.array([1, 0, 0, 1, 0, 0], np.float32)[best])

    # --- the shadow, thrown away from a lamp that circles once in 64 beats
    st["lamp"] += beats * slow * TAU / 64
    lamp = np.array([0.78 * np.cos(st["lamp"]), -0.62, 0.78 * np.sin(st["lamp"])])
    lean = float(lamp @ N)
    lean = np.sign(lean or 1) * max(0.18, abs(lean))
    p = st["p"] - centre.astype(np.float32)
    far = (p @ N.astype(np.float32)) / np.float32(lean)
    foot = p - far[:, None] * lamp.astype(np.float32)
    near = np.square(foot).sum(axis=1)
    shade = np.clip((0.80 + 0.9 * st["bass"] * go - near) / 0.06, 0, 1) * (far > 0.35)
    add(rgb, c["shadow"], shade * ((0.45 + 0.35 * st["bass"] * go) * shown * alive * (1 - 0.4 * broken)))

    # --- the breaks: hoops off the plate on the kick, chips in the corners on the snare
    if ear.kick and go > 0.3:
        st["count"] += 1
        st["hoops"] = st["hoops"][-2:] + [[0.0, np.sqrt(np.square(p).sum(axis=1)), st["count"] % 2]]
    for one in st["hoops"]:
        one[0] += abs(beats)
        behind = 0.5 + 1.7 * one[0] - one[1]
        ring = np.clip(behind * 14, 0, 1) * np.clip(1.15 - behind / 0.34, 0, 1)
        add(rgb, c["lime"] if one[2] else c["silver"], ring * np.clip(1.6 - one[0], 0, 1) * 0.85 * go * (0.3 + 0.7 * shown))
    st["hoops"] = [one for one in st["hoops"] if one[0] < 1.6]
    st["chip"] += abs(beats)
    if ear.snap and go > 0.3:
        st["chip"], st["arm"] = 0.0, st["arm"] + 1
    if go > 0.1:  # one arm of every corner at a time, broken into three pieces
        here = (st["way"] + st["sort"] + st["arm"]) % 3 == 0
        jump = 0.05 * np.exp(-st["chip"] / 0.25)
        bits = here * (st["nook"] < 0.29) * ((st["nook"] + jump) * 9 % 1.0 < 0.68)
        bits = bits * ((0.10 + 0.90 * np.exp(-st["chip"] / 0.5)) * go * (0.3 + 0.7 * shown))
        outer = st["nook"] > 0.19                       # the last piece of each has the lime glaze on it
        add(rgb, c["silver"], bits * ~outer)
        add(rgb, c["lime"], bits * outer)

    body = bright * (1 - lip) * (0.15 + 0.85 * shown)
    power = alive * (0.72 + 0.28 * max(ear.thump, st["hit"])) * (1 - 0.35 * syrup)
    add(rgb, c["silver"], body * power * (1 - syrup), lit)
    add(rgb, c["lime"], bright * lip * power * (1 - syrup), lit)
    rgb *= s.light

    # --- the honey: one thick run down a front post, then along the floor, with a lump in it for every word
    if syrup < 0.02:
        st["honey"], st["lumps"] = 0.0, []
    else:
        st["honey"] = min(2.0, max(st["honey"], 0.35) + abs(beats) * 0.10)
        if h.note and (not st["lumps"] or st["lumps"][-1][0] > 0.16):
            st["lumps"] = st["lumps"][-4:] + [[0.0, 0.6 + 0.4 * h.level]]
        q = up.count % 2                                # the right front post, then the left
        post, pool = st["posts"][q], st["floor"][0]
        x, y, _ = st["yards"]
        gone = np.concatenate(((1 - y[post]) / 2, 1 + (1 - x[pool] * (1 - 2 * q)) / 2))
        spot = np.concatenate((post, pool))
        much = (gone < st["honey"]) * 0.62
        for lump in st["lumps"]:
            lump[0] += abs(beats) * 0.17
            much += (np.abs(gone - lump[0]) < 0.09 * lump[1]) * (gone < st["honey"]) * 0.5
        st["lumps"] = [one for one in st["lumps"] if one[0] < 2]
        head = np.clip(1 - np.abs(st["honey"] - 0.05 - gone) / 0.07, 0, 1) * (st["honey"] < 2)
        rgb[spot] = 0.0
        glow = syrup * alive * s.hero_light * (0.8 + 0.3 * h.level)
        add(rgb, c["gold"], much * glow, spot)
        add(rgb, c["silver"], head * 0.6 * glow, spot)

    # --- the smash: six solid wedges, flung along the four posts and the floor
    b = st["smash"]
    if b < 2.4:
        rgb *= np.float32(np.clip((b - 1.7) / 0.7, 0.06, 1))
        fade = 1.15 * min(1.0, (2.4 - b) / 0.5)
        fly = 1 - np.exp(-(b + 0.06) / 0.45)
        x, y, _ = st["yards"]
        for k, there in enumerate(st["posts"] + st["floor"]):
            along = (x if k > 3 else y)[there] * (1 if k % 2 else -1)
            tip = -0.35 + 1.4 * fly - along             # how far behind its point, 2 is one edge
            solid = (tip > 0) & (tip < 1.35)
            lime = tip > 0.62 if k % 3 else tip < 0.72
            add(rgb, c["silver"], (solid & ~lime) * fade, there)
            add(rgb, c["lime"], (solid & lime) * fade, there)
