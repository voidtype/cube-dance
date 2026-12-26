"""Two fangs hang from the front top edge: the front posts, bone white, wide at the gum and stepping down to a point on
the inside. Each bass note squeezes a fat bead of yellow venom out of the gum. It runs down one fang, then the next, drips
off the tip and splashes along the floor.

As the drop comes the fangs draw back up into the gum. Then they strike: every kick drives both into the floor together,
every snare rips them out, and two bruise-violet stains creep from the holes, along the floor and up the sides, a little
further each bar. After eight bars the snake itself comes by, a thick banded body winding round the front, and after that
the whole jaw snaps shut from above and below. In the quiet part the snake sleeps, coiling slowly in the dark. When the
drums come back the venom has won: the stains return in acid yellow and the bone has gone violet.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Two Fang", "artist": "Spor", "bpm": 174.0, "seconds": 184}
SWATCHES = {"bone": "#ffeccb", "gum": "#8a0630", "venom": "#e8ff00", "bruise": "#6a10e0", "deep": "#c01fd0", "acid": "#a8e000",
            "scale": "#0fae3c"}


def setup(cube):
    g = Place(cube)
    beam = (np.abs(g.x) > .7) & (np.abs(g.z) > .7)
    down = np.clip(.5 - cube.xyz[:, 1] / 2.64, 0, 1).astype(np.float32)      # 0 at the gum, 1 at the floor
    front = g.z > .7
    short = (.2 * (np.abs(g.x) > .86) + .11 * (g.z < .86)).astype(np.float32)  # outer strips stop sooner: a point
    fangs = [np.flatnonzero(beam & front & (g.x < 0)), np.flatnonzero(beam & front & (g.x > 0))]
    gaps = np.minimum(g.gaps[:, 1], g.gaps[:, 5]).astype(np.float32)          # to the nearer hole
    hill = np.arctan2(g.y, g.x) / TAU
    return {"hero": Hero("bass", 45, 300), "score": Score(), "at": g, "down": down, "short": short, "fangs": fangs,
            "front": np.where(front, 1.0, .5).astype(np.float32), "gum": ((down < .14) & front).astype(np.float32),
            "floor": ((down > .86) & front).astype(np.float32), "u": np.abs(g.x), "side": (g.x > 0).astype(int), "hole": gaps,
            "ragged": gaps + .10 * g.lane.astype(np.float32), "wind": (hill + .22 * (1 - g.z)).astype(np.float32),
            "teeth": (.13 * np.abs(((g.x + g.z * .5) * 3) % 1 - .5) * 2).astype(np.float32),
            "len": .55, "lenv": 0.0, "beads": [], "splash": [9.0, 9.0], "which": 0, "stain": 0.0, "act": 0, "beat": 0, "last": 0.0,
            "calm": 0.0, "since": 99.0, "crawl": 0.0, "jaw": 0.0, "flow": 0.0, "heat": 0.0, "pull": 0.0, "loud": 0.0}


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    g, h, down = st["at"], st["hero"], st["down"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats, step = dt / s.span, min(dt, .04)
    if f.discontinuity:
        st["beads"], st["stain"], st["act"], st["since"], st["calm"] = [], 0.0, 0, 99.0, 0.0
    p = float(a.beat)
    tick = p < st["last"] - .5
    st["last"] = p
    st["beat"] += tick
    st["since"] += beats
    st["calm"] = st["calm"] + beats if s.drive < .4 else st["calm"]
    # A drop by the deck, or the full weight coming back after a rest, which this tune does without calling it a chorus
    if s.drop or (st["calm"] > 10 and st["since"] > 20 and s.drive > .75 and (ear.kick or tick)):
        if st["since"] > 8:
            st["act"] += 1
            st["beat"], st["since"], st["stain"], st["beads"] = 0, 0.0, .4, []
            st["pull"], st["lenv"] = 1.0, 25.0                  # the first strike
        st["calm"] = 0.0
    st["loud"] = max(0.0, st["loud"] + (beats if s.drive > .6 else -beats))
    if not st["act"] and st["loud"] > 40:                       # started in the middle of the song
        st["act"], st["beat"], st["since"] = 1, 0, 0.0
    n = st["beat"]
    want = max(s.storm, s.drive) if st["act"] else .5 * s.drive
    want = 1.0 if st["act"] and st["since"] < 12 else want
    st["heat"] += (want - st["heat"]) * (1 - np.exp(-beats / (.15 if want > st["heat"] else 2)))
    heat = st["heat"]
    hot = heat > .45 and st["act"] > 0
    scene = (n // 32) % 3 if hot else -1
    won = st["act"] > 1
    draw = float(np.clip((8 - s.togo) / 6, 0, 1)) if s.togo < 90 else 0.0
    bone = c["bone"] if not (won and hot) else c["bone"] * .45 + c["deep"] * .75
    ink, ink2 = (c["acid"], c["venom"]) if won and hot else (c["bruise"], c["deep"])

    # --- the stains
    st["flow"] += beats * (.12 + .5 * ear.rumble * heat)
    if hot:
        st["stain"] = min(1.55, st["stain"] + beats * .045 + (.05 if ear.snap else 0))
        if tick and n % 32 == 0:
            st["stain"] = .4
    else:
        st["stain"] += (.55 * (st["act"] > 0) - st["stain"]) * (1 - np.exp(-beats / 6))
    size = st["stain"] * (1 - draw)
    if size > .02:
        far = st["ragged"]
        cells = (far * 5 - st["flow"]) % 1 < .5
        body = (far < size) * cells
        rim = np.clip((.07 - np.abs(far - size)) * 30, 0, 1)
        level = (.35 + .55 * h.level * heat + .2 * (1 - heat)) * (0 if scene > 0 else 1)
        rgb += ink * (body * level * st["front"])[:, None] + ink2 * (rim * (.5 + .5 * ear.crack) * st["front"] * (scene < 1))[:, None]

    # --- the snake: awake in the second scene, asleep in the quiet
    sleep = np.clip(1.2 - 1.5 * heat, 0, 1) * (1 - draw) * (.6 + .4 * (st["act"] > 0))
    awake = 1.0 if scene == 1 else 0.0
    if sleep + awake > .02:
        st["crawl"] += beats * ((.13 + .16 * ear.thump) if awake else 1 / 24)
        along = (st["crawl"] - st["wind"]) % 1                   # 0 at the head, growing towards the tail
        length = .64 if awake else .45
        band = (along * 9) % 1
        fat = (along < length)
        skin = fat * np.where(band < .6, 1.0, 0.0)
        power = (.75 + .5 * ear.thump) * awake + (.28 + .3 * h.level) * sleep
        rgb += (c["scale"] * .9 if awake else c["bruise"]) * (skin * power * st["front"])[:, None]
        if awake:
            rgb += c["venom"] * (fat * (np.abs(band - .8) < .1) * (.5 + .7 * ear.crack) * st["front"])[:, None]
        head = along < .035
        rgb += c["bone"] * (head * (awake + .5 * sleep) * st["front"])[:, None]

    # --- the gum
    rgb += c["gum"] * (st["gum"] * (.5 + .6 * h.level) * (1 - .8 * draw) * (.15 if scene == 1 else 1))[:, None]
    rgb *= s.light

    # --- the jaw, third scene: teeth from above and below that meet on the snare
    if scene == 2:
        if ear.snap or tick and n % 2:                          # the snare, or where it belongs
            st["jaw"] = 1.0
        st["jaw"] *= np.exp(-beats / .8)
        shut = .16 + .33 * min(1, st["jaw"] * 1.5) + .05 * ear.thump
        edge = shut + st["teeth"] - st["short"] * .5
        gone = np.minimum(down, 1 - down)
        bite = np.clip((edge - gone) * 30, 0, 1)
        stripe = np.where((g.x * 2.5 + g.z) % 1 < .6, 1, 0)
        rgb += bone * (bite * np.where(g.post | g.corner, 1, stripe) * (.5 + .5 * st["jaw"]) * st["front"])[:, None]
    # --- the fangs
    goal = .55 + .06 * h.level + .16 * ear.thump * s.drive
    if hot and scene == 0:
        if ear.kick or tick and n % 2 == 0:
            st["pull"] = 1.0
        st["pull"] *= np.exp(-beats / .9)
        if ear.snap and not ear.kick and st["pull"] < .7:
            st["pull"] = 0.0
        goal = .5 + .72 * min(1, st["pull"] * 1.8)
    elif scene > 0:
        goal = (.24 if scene == 1 else .42) + .12 * ear.thump
    goal = goal * (1 - draw) + .2 * draw
    st["lenv"] += ((goal - st["len"]) * 700 - st["lenv"] * 36) * step
    st["len"] = float(np.clip(st["len"] + st["lenv"] * step, .05, 1.35))
    glow = (.55 + .45 * heat + .3 * h.level) * s.hero_light * (1 if scene != 2 else .6) * (1 if scene != 1 else .35)
    for idx in st["fangs"]:
        d = down[idx]
        tip = st["len"] - st["short"][idx]
        rgb[idx] *= 1 - .9 * (d < tip)[:, None]
        rgb[idx] += bone * (np.clip((tip - d) * 40, 0, 1) * (.35 + .65 * np.clip(d / .5, 0, 1)) * glow)[:, None]

    # --- the venom
    if h.note and (not st["beads"] or st["beads"][-1][0] > .16):
        st["which"] ^= 1
        st["beads"] = st["beads"][-5:] + [[0.0, st["which"]]]
    for bead in st["beads"]:
        bead[0] += beats * (.55 + .85 * heat) * (1 + 1.2 * (bead[0] > st["len"]))
        if bead[0] >= 1:
            st["splash"][bead[1]] = 0.0
        else:
            idx = st["fangs"][bead[1]]
            drop = np.clip((.085 - np.abs(down[idx] - bead[0])) * 40, 0, 1) * s.hero_light
            rgb[idx] *= 1 - drop[:, None]
            rgb[idx] += c["venom"] * (1.25 * drop)[:, None]
    st["beads"] = [b for b in st["beads"] if b[0] < 1]
    for i in (0, 1):
        st["splash"][i] += beats
        x = st["splash"][i]
        if x < 1.6:
            run = 1 - st["u"]
            wet = (run < x * 1.1) & (run > x * 1.1 - .35) & (st["side"] == i)
            rgb += c["venom"] * (st["floor"] * wet * np.exp(-x / .7) * s.hero_light)[:, None]
