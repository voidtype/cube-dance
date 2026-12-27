"""Avernus, the lake no bird gets across. A black disc on the floor in a smouldering ring of sulphur.

One at a time a small ash-white bird sets out along the top edge, a body and two wings that beat
with the hats. Halfway over it stops beating, hangs there, and drops straight down a post. Nothing
happens when it lands: the disc never ripples. The kick only stirs the sulphur. At the drop a
whole flock bursts from one corner round the top, stops together and comes down like hail, and
the lake lifts, flat and lightless, to meet it halfway. After that a V of birds crosses the cube
and is swallowed, and then the lake stands high with a single bird over it. The next drop starts
with the V, from the other side, and the lake comes higher.

While the drums play the lake breathes: slabs of sulphur smoke climb the posts, the kick shoves them up, and
they reach higher with every act. That's what no bird gets across. Birds then come in threes, one string along
the front and its twin along the back. The smoke is held down before a drop and let go on it.
"""

import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Avernian", "artist": "Kobosil", "bpm": 133.0, "seconds": 323}
SWATCHES = {"ash": "#ffdcd4", "bone": "#c8584a", "sulphur": "#ff0c04", "ochre": "#7a0600"}

FLIGHT, HANG = 6.0, 0.9  # beats on the wing, then beats without beating
FLOCK = 12


def setup(cube):
    at = Place(cube)
    # Once round the top, 0 to 4, with a post at every whole number, in the order of the quarters
    wall = np.abs(at.z) >= np.abs(at.x)
    ring = np.where(wall, np.where(at.z > 0, (1 - at.x) / 2, 2 + (1 + at.x) / 2),
                    np.where(at.x < 0, 1 + (1 - at.z) / 2, 3 + (1 + at.z) / 2)).astype(np.float32) % 4
    top = np.flatnonzero(at.y > 0.8)
    tall = at.post | at.corner
    lane = cube.rng.random((3, len(cube.runs)))[:, at.run].astype(np.float32)
    return {
        "hero": Hero("lead", 330, 900), "score": Score(), "at": at, "tall": tall,
        "top": top, "ring": ring[top], "shore": np.hypot(cube.xyz[:, 0], cube.xyz[:, 2]) > 1.42,
        "smoke": (0.45 + 0.55 * at.grain).astype(np.float32), "phase": (6.28 * at.lane).astype(np.float32),
        "hail": (lane[0] * 1.2, 1.0 + lane[1] * 1.3, 2.1 + lane[2] * 1.4),
        "vent": np.flatnonzero(tall), "puff": lane[1][tall], "slow": 0.7 + 0.6 * lane[2][tall],
        "climb": 0.0, "fume": 0.0, "birds": [], "wait": 0.0, "next": 0, "pos": 0.0, "lake": -1.0, "flap": 0.0,
    }


def _drop(age):
    """Height of something let go at the top, beats ago."""
    return 0.98 - 0.24 * max(0.0, age) ** 2


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, g = s.ear, st["at"]
    y, top, ring = g.y, st["top"], st["ring"]
    if f.discontinuity:
        st["birds"], st["wait"] = [], 0.0
    beats = f.dt / s.span
    st["pos"] += beats
    if ear.beat:
        st["pos"] += (round(st["pos"]) - st["pos"]) * 0.7
    if s.drop:
        st["birds"], st["wait"] = [], 0.0
    storm = float(np.clip(1.6 * s.storm - 0.45, 0, 1))
    if s.drops == 0 and s.togo > 90 and f.track is not None and s.storm < 0.7:
        storm = 0.0
    second = s.drops > 0 and s.drops % 2 == 0
    scene = (s.scene + (1 if second else 0)) % 3
    raging = storm > 0.35
    heard = 0.45 + 0.55 * min(1.0, 2 * f.energy)
    since = s.since if s.since < 900 else st["pos"]
    turn = since % 16  # the flock's day: out, still, down, swallowed

    # Wings: down on the beat and between, wider when the hats and the lead are there
    beat = abs(np.sin(np.pi * st["pos"]))
    st["flap"] = float(beat * (0.55 + 0.45 * max(ear.air, h.level)))
    flap = st["flap"]

    # --- the lake, how high it stands -----------------------------------------------------------
    high = -1.0
    if raging:
        if scene == 0:  # it lifts to meet what falls, and sinks again
            lift = np.clip((turn - 7.5) / 2.5, 0, 1) * np.clip((16 - turn) / 1.5, 0, 1)
            high = -1.0 + (1.3 if second else 1.0) * lift
        elif scene == 2:  # it stands high and each bar takes a little more
            high = -0.45 + 0.09 * (since % 32 // 4) + 0.06 * ear.thump
    st["lake"] += (high - st["lake"]) * float(1 - np.exp(-beats / 0.25))
    lake = float(st["lake"])
    smoulder = st["smoke"] * (0.75 + 0.25 * np.sin(st["phase"] + 0.4 * st["pos"]))
    rim = np.clip(1.5 - np.abs(y - lake - 0.02) / 0.05, 0, 1) if lake > -0.97 else (y < -0.88).astype(np.float32)
    # Bass opens two valleys in the sulphur rim, kicked out into waves.
    across = abs(g.x if int(since // 8) % 2 == 0 else g.z)
    wave = abs(across - (1 - ear.thump)) < 0.10 + 0.16 * ear.rumble
    rim = rim * st["shore"] * smoulder * (1 - 0.64 * s.drive * ~wave)
    rgb += c["sulphur"] * ((y < -0.89) * wave * s.drive * ear.rumble * 0.66)[:, None]
    stir = 0.22 + 0.78 * ear.thump
    rgb += c["ochre"] * (rim * (0.9 * heard))[:, None]
    rgb += c["sulphur"] * (rim * (0.95 * stir * heard))[:, None]

    # The fumes: hard slabs of sulphur smoke that climb out of the lake, a shove on every kick
    act = min(3, s.opened // 48) if not s.drops else 3
    reach = 0.0 if s.togo < 8 and s.drops + act > 0 and not raging else s.drive * (0.55 + 0.45 * act / 3)
    st["fume"] += (reach - st["fume"]) * float(1 - np.exp(-beats / (0.3 if s.since < 4 else 1.5)))
    st["climb"] += beats * (0.05 + 0.30 * ear.thump)
    if st["fume"] > 0.05:
        v, vy = st["vent"], y[st["vent"]]
        # A backbeat tears the two banks apart, reversing with the flock.
        bank = np.where(g.x[v] > 0, 1.0, -1.0) * (-1 if int(since // 16) % 2 else 1)
        ceiling = -1.0 + (1.43 + 0.52 * ear.rumble) * st["fume"] + 0.33 * ear.thump - 0.5 * st["puff"]
        ceiling += 0.61 * ear.crack * bank
        slab = (vy * 0.62 - st["climb"] * st["slow"] + 5 * st["puff"]) % 1.0
        on = (slab < 0.52 + 0.16 * storm) & (vy < ceiling) & (vy > lake + 0.05)
        hot = on & (slab > 0.42 + 0.16 * storm)  # the leading edge glows
        thin = 1.0 - 0.45 * np.clip((vy + 1) / 2, 0, 1)
        rgb[v] += c["ochre"] * (on * thin * ((0.62 + 0.15 * storm + 0.30 * ear.thump) * heard))[:, None]
        rgb[v] += c["sulphur"] * (hot * (0.45 * heard))[:, None]

    def bird(off, wings, light, size=1.0):
        """A body and two wings on the top edge, from how far each light is from the body."""
        body = off < 0.035 * size
        span = (0.07 + 0.13 * wings) * size
        wing = np.abs(off - span) < 0.045 * size
        return (body * 1.0 + (wing & ~body) * 0.85) * light

    # --- the drop -----------------------------------------------------------------------------------
    white = np.zeros(len(y), np.float32)
    if raging:
        if scene == 0:
            out = 1 - (1 - min(1.0, turn / 3)) ** 3  # they burst out of one corner, all round the top
            home = float(since // 16 % 4)
            still = turn > 6
            if turn < 7:
                apart = max(0.02, 4 / FLOCK * out)
                place = ((ring - home + 2) % 4 - 2) / apart + (FLOCK - 1) / 2
                which = np.clip(np.round(place), 0, FLOCK - 1)
                beating = 0.15 if still else np.where(which % 2 == 0, flap, 1 - flap)
                white[top] = bird(np.abs(place - which) * apart, beating, 1.0, 1.25)
            if turn > 6.7:
                for late in st["hail"]:  # hail: every strip of every post has its own few
                    age = np.maximum(0, turn - 6.7 - late)
                    stone = np.abs(y - (1.0 - 0.24 * age * age)) < 0.05 + 0.07 * age
                    white += stone & (age > 0) & st["tall"]
        elif scene == 1:  # a V crosses the cube and is taken as it goes
            way = -1 if second else 1
            for k in (0, 1):
                gone = (since / 8 + 0.5 * k) % 1.0
                nose = way * (2.9 * gone - 1.1)
                along, aside = (g.x + g.z) / 2, np.abs(g.x - g.z) / 2
                vee = nose - way * (0.75 + 0.35 * flap) * aside - along
                sinks = 1.0 - 3.2 * max(0.0, gone - 0.55)  # past halfway it can't stay up
                body = (np.abs(vee) < 0.075) & (y < sinks + 0.02) & (y > lake)
                white += body * (1.0 if k == 0 else 0.6)
        if s.since < 4:  # the first beat of a drop: the lake's edge flares as they leave
            rgb += c["sulphur"] * ((y < -0.88) * float(np.exp(-s.since / 1.1)))[:, None]

    # --- one bird, then another ----------------------------------------------------------------------
    alone = not raging or scene == 2
    st["wait"] -= beats
    if h.note and st["wait"] < 2.6:
        st["wait"] = 0.0
    if alone and st["wait"] <= 0 and s.togo > 6:
        act = 0 if raging else min(3, s.opened // 56)
        st["wait"] = (10.0, 8.0, 5.0, 4.0)[act]
        way = 1 if st["next"] % 2 else -1
        post = (0, 1, 3, 2, 1, 0, 3, 1)[st["next"] % 8]
        st["birds"] = st["birds"][-4:] + [[0.0, post, way]]
        st["next"] += 1
    alive = []
    for one in st["birds"]:
        one[0] += beats
        age, post, way = one
        if age < FLIGHT + HANG:
            q = post - way * 1.5 * (1 - min(1.0, age / FLIGHT))
            hanging = age > FLIGHT
            seen = min(1.0, age * 2) * (0.75 + 0.25 * h.level)
            wide = 0.1 if hanging else max(flap, ear.crack)
            white[top] = np.maximum(white[top], bird(np.abs((ring - q + 2) % 4 - 2), wide, seen, 1.5))
            if s.drive > 0.5 and not hanging:  # two more behind it, and the same three across the lake
                for lag in (0.0, 0.42, 0.84):
                    if lag:
                        white[top] = np.maximum(white[top], bird(np.abs((ring - q + way * lag + 2) % 4 - 2), 1 - wide, 0.8 * seen, 1.5))
                    white[top] = np.maximum(white[top], bird(np.abs((ring - q + way * lag) % 4 - 2), wide, 0.55 * seen, 1.5))
            alive.append(one)
            continue
        fall = age - FLIGHT - HANG
        height = _drop(fall)
        if height > lake - 0.2:
            alive.append(one)
            white += (np.abs(y - height) < 0.07 + 0.06 * fall) & (g.quarter == post) & st["tall"]
    st["birds"] = alive

    # The lake gives nothing back: no light below its face
    white *= y > lake + 0.05
    rgb *= s.light
    white = np.minimum(white, 1.0) * s.hero_light
    rgb *= (1 - white)[:, None]
    rgb += (c["bone"] + (c["ash"] - c["bone"]) * min(1.0, 0.5 + h.level)) * white[:, None]
