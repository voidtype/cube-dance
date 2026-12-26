"""Two callers on two mountain tops, a sky-blue one and a cherry one on the two front posts, with a river between them. The
voices are the hero: each phrase belongs to one caller, and every syllable throws a wide ring of that colour right across the
front while everything else dims for it. The ground is a map in mustard, one bright contour line for each level. When the
chorus lands a whole level falls at once with a flash along the new ground, and it happens again and again until there's no
mountain left. Between verses the callers change sides, one over the top and one along the bottom. On flat ground they simply
walk to each other, a step to a beat, and stand together in the middle."""
import math
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ain't No Mountain High Enough", "artist": "Marvin Gaye, Tammi Terrell", "bpm": 129.5, "seconds": 151}
SWATCHES = {"sky": "#26b4ff", "cherry": "#ff1038", "mustard": "#ffb000", "river": "#0050ff", "cream": "#fff0c4"}
KNOBS = {"mountains": Knob(1.0, 0.2, 1.4)}
PADS = {"both": Pad("fire", "cream")}
LEVELS = 4                          # each a quarter of the post
FALLS = (1, 1, 2, 3, 3)             # how many levels are gone, every eight bars from the chorus. Then all four
SIDE, TOP = 1.22, 1.22              # metres: the posts, the rails


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.astype(np.float32).T
    front, back = z > 0.98, z < -0.98
    up = (y / 1.3 + 1) / 2
    return {"hero": Hero("voice", 260, 1300), "score": Score(fade=False), "x": x, "y": y, "up": up.astype(np.float32),
            "face": front | back, "near": np.where(front, 1.0, np.where(back, 0.42, 0.0)).astype(np.float32), "front": front,
            "column": ((g.post | g.corner) & (front | back)).astype(np.float32), "wide": np.abs(x) > 0.95,
            "floor": (up < 0.13) & front, "lid": (up > 0.87) & front, "level": np.clip((up * LEVELS), 0, LEVELS - 0.01).astype(int),
            "height": 0.0, "gone": -1, "base": 0, "fell": 99.0, "calls": [], "who": 0, "talked": 0.0, "quiet": 9.0,
            "swap": 0, "cross": 0.0, "walk": 0.0, "stride": 0.0, "steps": 0, "glow": [0.0, 0.0], "flow": 0.0, "dim": 0.0, "clap": 0}


def along(way, height, over):
    """A place on the front: from the left post to the right one, over the top or along the bottom."""
    rail = TOP if over else -TOP
    rise, flat = abs(rail - height), 2 * SIDE
    d = way * (2 * rise + flat)
    if d < rise:
        return -SIDE, height + (rail - height) * d / max(rise, 1e-3)
    if d < rise + flat:
        return d - rise - SIDE, rail
    return SIDE, rail + (height - rail) * (d - rise - flat) / max(rise, 1e-3)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, x, y, up = st["hero"], st["x"], st["y"], st["up"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["calls"].clear()
        st.update(gone=-1, base=0, fell=99.0, walk=0.0, steps=0)
    alive = min(1.0, 3 * f.energy)
    st["fell"] += beats

    # --- the ground: it builds itself before the chorus, then drops a whole level at a time
    if s.drops:
        if s.drop and s.drops > 1:
            st["base"] = min(LEVELS, st["gone"])  # a later chorus carries on from there
        gone = min(LEVELS, max(st["base"] + 1, FALLS[s.scene] if s.scene < len(FALLS) else LEVELS))
        goal = 1 - gone / LEVELS
        if gone != st["gone"]:
            st["gone"], st["fell"] = gone, 0.0
        st["height"] += (goal - st["height"]) * (1 - math.exp(-beats / 0.10))  # it goes in one beat
    else:
        goal = min(1.0, (1 + s.opened // 8) / LEVELS)
        st["height"] += (goal - st["height"]) * (1 - math.exp(-beats / 0.5))
    height, fell = st["height"], st["fell"]
    flat = st["gone"] >= LEVELS
    flash = math.exp(-fell / 1.6) if s.drops else 0.0
    hold = 1.0 if s.drops else (0.35 if s.togo < 4 else 0.7)  # held back until the chorus

    # --- where the callers stand. They change sides every sixteen bars, over the top and along the bottom
    swap = (s.scene // 2) % 2 if s.drops and not flat else 0 if flat else 0
    st["cross"] += float(np.clip(swap - st["cross"], -beats / 6, beats / 6))
    if flat:
        if ear.beat:
            st["stride"], st["steps"] = 1.0, st["steps"] + 1
        go = min(st["stride"], beats / 0.4)
        st["stride"] -= go
        if fell > 8:
            st["walk"] = min(1.0, st["walk"] + go / 16)
    else:
        st["walk"] = 0.0
    walk = st["walk"]
    tall = 2 * TOP * height - TOP + 0.10
    if flat:
        gap = SIDE + (0.24 - SIDE) * walk
        stroll = 0.7 * math.sin(max(0, st["steps"] - 26) * math.pi / 16) * (walk >= 1)
        hop = 0.10 * math.sin(math.pi * min(1.0, st["stride"]))
        places = ((stroll - gap, -TOP + hop), (stroll + gap, -TOP + hop))
    else:
        places = along(st["cross"], tall, True), along(1 - st["cross"], tall, False)

    # --- who is calling
    st["quiet"] = 0.0 if h.on else st["quiet"] + beats
    st["talked"] += beats
    together = walk >= 1 or s.since < 6
    if h.note:
        if st["talked"] > 1.5 and st["quiet"] > 0.7 or st["talked"] > 8:
            st["who"] ^= 1
            st["talked"] = 0.0
        st["quiet"] = 0.0
        if not st["calls"] or st["calls"][-1][0] > 0.45:
            for who in ((0, 1) if together else (st["who"],)):
                st["calls"].append([0.0, who, places[who]])
        for who in ((0, 1) if together else (st["who"],)):
            st["glow"][who] = 1.0
    if s.drop or f.pad["both"].pressed:
        for who in (0, 1):
            st["calls"].append([0.0, who, places[who]])
            st["glow"][who] = 1.0
    st["calls"] = [v for v in st["calls"] if v[0] < 1.7][-4:]
    st["glow"] = [v * math.exp(-beats / 0.7) for v in st["glow"]]
    st["dim"] += ((0.62 if h.on else 0.0) - st["dim"]) * (1 - math.exp(-beats / (0.12 if h.on else 0.6)))

    near, column = st["near"], st["column"]
    sky, cherry, mustard, river, cream = light = np.zeros((5, len(x)), np.float32)

    # --- open air above the ground takes the colour of whoever stands on that side, more of it each time
    here = x < 0 if places[0][0] <= places[1][0] else x >= 0
    air = column * (up > height + 0.05) * (0.17 + 0.10 * ear.thump * s.drive) * hold * (s.drops > 0)
    sky += air * here
    cherry += air * ~here

    # --- the contours, one line to a level. The top one is the ground and jumps with the kick
    k = f.knob["mountains"] * hold
    if not flat:
        for n in range(1, LEVELS + 1):
            at = n / LEVELS
            if at < height + 0.06:
                mark = min(at, height) - 0.05
                top = n == round(height * LEVELS)
                line = np.clip((0.045 - np.abs(up - mark)) * 60, 0, 1) * column
                mustard += line * (0.85 + 0.4 * ear.thump * s.drive if top else 0.45 + 0.3 * (ear.beats % LEVELS == n - 1)) * k
    else:  # a flat road, one long line, and a step lights where they tread
        mustard += st["floor"] * (0.34 + 0.25 * ear.thump * s.drive + 0.5 * (np.abs(x - (places[0][0] + places[1][0]) / 2) < 0.6) * walk)
    # A level falling: the whole slab lights, drops, and flashes out along the new ground
    if fell < 5 and s.drops:
        slab = ((up > height - 0.02) & (up < height + 0.27 * math.exp(-fell / 0.5))) * column
        line = np.clip((0.07 - np.abs(up - max(height, 0.06))) * 50, 0, 1)
        run = st["floor"] * (np.abs(x) > 1.3 - 1.1 * fell)
        mustard += (slab * 1.1 + line * column * 1.2 + run * 1.0) * flash * near.clip(0.42)
        cream += (line * column + run * 0.5) * flash ** 2 * 0.8

    # --- the river: one long swell crossing the front on the bass, until the ground is too low for it
    if height > 0.3 and not flat and fell > 2:
        st["flow"] += beats * 0.22
        off = (x / 1.3 + 1) / 2 - (st["flow"] % 1.4 - 0.2)
        river += st["floor"] * (np.abs(off) < 0.16 + 0.10 * ear.rumble) * ~st["wide"] * (0.6 + 0.4 * ear.rumble) * hold

    # --- the tambourine: one half of the top rail and then the other
    if ear.snap:
        st["clap"] ^= 1
    cream += st["lid"] * (np.abs(np.abs(x) - 0.45) < 0.17) * ((x > 0) == st["clap"]) * (ear.crack * 0.6 * s.drive * hold)

    # --- the calls: each goes right across the front, and the rest gives way
    light *= 1 - st["dim"] * (1 - 0.7 * flash)
    for age, who, place in st["calls"]:
        r = 0.2 + 2.3 * age
        ring = np.clip((0.26 - np.abs(np.hypot(x - place[0], y - place[1]) - r)) * 16, 0, 1) * near
        ring *= (1.15 - 0.45 * age) * (0.75 if not s.drops else 1.0) * s.hero_light
        np.maximum(light[who], ring, out=light[who])
        light[1 - who] *= 1 - 0.7 * np.minimum(ring, 1)
        mustard *= 1 - 0.8 * np.minimum(ring, 1)
    for call in st["calls"]:
        call[0] += beats

    # --- the callers themselves, always there
    for who in (0, 1):
        glow = st["glow"][who]
        size = 0.40 + 0.14 * glow
        ball = np.clip((size - np.hypot(x - places[who][0], y - places[who][1])) * 18, 0, 1) * near
        light *= 1 - ball
        light[who] += (0.8 + 0.35 * glow) * ball
        cream += 0.35 * glow * ball
    light *= alive
    rgb += light.T @ np.stack([c[n] for n in ("sky", "cherry", "mustard", "river", "cream")])
    f.light("both", c["sky" if st["who"] == 0 else "cherry"], 0.3 + 0.7 * h.level)
