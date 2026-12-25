"""A man falls slowly past the windows of a building that has no ground floor.

He is one small warm light, and he is the voice: he swells on each syllable, and every note he
sings drops off him like a spark, falls past him down the post, hits the floor and runs away along
it. Everything else is cold, but wherever the building passes through his lamplight, a hard ball
around him that opens as he sings, it turns to ember.

Intro: him, one post, a torn floor, and the building's lights going out one by one, until
only single storeys, hard and blue, still slide up past him on the other posts.
Drop: the top storey, white, breaks loose, falls the height of the cube and hits the ground. Then the
floor rips under him, later whole tilted floors sweep up past him, white where two cross.
When the bass cuts out it all goes black but him, in free fall, and it lands again as rooms tumbling through the
frame. Breakdown: he hangs in the air by one tall window whose blind goes up until it's dark.
When he sings again, two half walls light at once, front and back, and their blinds come up in steps.
Second drop: the building topples over sideways, and "down" is another side of the cube. In the last
chorus down keeps changing, two rooms tumble through each other, and every window he has sung to stays warm.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, box, turned

API = 1
SONG = {"title": "Falling Down", "artist": "", "bpm": 0, "seconds": 255}
SWATCHES = {"floor": "#0a4dff", "pane": "#1626b8", "torn": "#a8e4ff", "man": "#ff8a24", "coat": "#ff3a08"}
ROUND = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], np.float32)  # posts, going round


def setup(cube):
    at = Place(cube)
    ways = []
    for up, a, b, axes in ((at.y, at.x, at.z, ((0, 1, 0), (1, 0, 0), (0, 0, 1))),
                           (at.x, at.z, at.y, ((1, 0, 0), (0, 0, 1), (0, 1, 0))),
                           (-at.z, at.x, at.y, ((0, 0, -1), (1, 0, 0), (0, 1, 0)))):
        away = np.stack([np.abs(a - p) + np.abs(b - q) for p, q in ROUND]) / 4  # 0 at a post, 1 at the far one
        post, floor = away < 0.075, up < -0.91
        ways.append({"up": up.astype(np.float32), "away": away.astype(np.float32),
                     "a": a.astype(np.float32), "b": b.astype(np.float32),
                     "post": post, "roof": up > 0.91, "floor": floor, "side": away.argmin(axis=0),
                     # how far a spark has come: down its post, then out along the floor
                     "way": np.where(floor, 2 + 4 * away, np.where(post, 1 - up, 99)).astype(np.float32),
                     "axes": np.array(axes, np.float32)})
    return {"hero": Hero("voice", 250, 1100), "score": Score(), "ways": ways,
            "xyz": np.stack([at.x, at.y, at.z], 1).astype(np.float32),
            "lit": cube.rng.random((4, 64)), "warm": np.zeros((4, 64), np.float32),
            "sparks": np.full(6, 99.0), "from": np.zeros(6, int), "next": 0,
            "fallen": 0.35, "rise": 0.0, "hush": 0.0, "lurch": 0.0, "crack": 0.0, "sung": 0.0, "lamp": 0.0,
            "fast": 0.0, "mean": 0.0, "slow": 1.0, "full": 0.0, "gone": 0.0, "stepped": 9.0, "passing": 99.0,
            "since": 999.0, "count": 0.0, "act": 0, "storm": 0.0, "heavy": 0.0,
            "mute": 0.0, "again": 99.0, "jump": 99.0}


def paint(rgb, on, colour, power):
    """Add a colour to just the lights in a shape, which is quicker than to all of them."""
    i = np.flatnonzero(on)
    rgb[i] += np.asarray(colour * power, np.float32)


def listen(st, f, beats):
    """This song's drops are a leap in weight: the band is suddenly three times as loud as the last
    few seconds. That leap is the floor going, whether or not a deck announces it. The bass also cuts out
    for a bar halfway through each chorus: "gone" counts that, and its return lands again."""
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean())) if wave is not None and len(wave) else 0.0
    fast = st["fast"] = st["fast"] + (loud - st["fast"]) * (1 - np.exp(-beats / 0.18))
    st["mean"] += (loud - st["mean"]) * (1 - np.exp(-beats))
    st["since"] += beats
    drop = st["since"] > 40 and fast > 2.5 * st["slow"] and fast > 0.04
    swell = not drop and st["act"] == 0 and 8 < st["count"] < 48 and fast > 1.7 * st["slow"] and st["passing"] > 12
    st["slow"] += (fast - st["slow"]) * (1 - np.exp(-beats / 6))
    st["full"] = max(st["full"] * np.exp(-beats / 400), st["slow"] if st["act"] else 0.0)
    thin = st["act"] > 0 and st["since"] > 16 and st["mean"] < 0.72 * st["full"]
    land = st["gone"] > 1.5 and fast > 0.9 * st["full"] and not drop
    blip = st["gone"] and st["gone"] <= 1.5 and fast > 0.9 * st["full"]
    st["gone"] = 0.0 if drop or land or blip else st["gone"] + beats if thin or st["gone"] else 0.0
    if swell:
        st["passing"] = 0.0
    if 0 < st["gone"] <= beats:  # black: he's in free fall, alone, from the top of the front post
        st["fallen"] = np.floor(st["fallen"] / 4) * 4 + 6.05
    if drop or land:
        # a drop opens act 1 or 3, a landing the act after it
        st["act"] = (1 if st["act"] == 0 else 3) if drop else min(4, st["act"] + 1)
        st.update(since=0.0, storm=1.0, hush=0.0, rise=float(np.ceil(st["rise"])))
        st["fallen"] = np.floor(st["fallen"]) + 1.0  # the floor goes, now
    # Mixed in halfway through a chorus there's no leap to hear, so eight heavy beats will do
    st["heavy"] = st["heavy"] + beats if st["act"] == 0 and st["mean"] > 0.3 else 0.0
    if st["heavy"] > 8:
        st.update(act=1, since=8.0, storm=1.0)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, span = s.ear, s.span
    while span < 0.5:  # it's heard at 87 or at 174, and he falls at one speed
        span *= 2
    beats = f.dt / span
    if f.discontinuity:
        st["warm"][:], st["sparks"][:] = 0, 99
        st["jump"] = 0.0
        if not st["act"]:
            st.update(slow=1.0, since=999.0, count=0.0, passing=99.0, heavy=0.0)
    # A loop inside a chorus stays a chorus. Only if it has gone quiet after a jump is it the intro again.
    was, st["jump"] = st["jump"], min(99.0, st["jump"] + beats)
    if was < 4 <= st["jump"] and st["act"] and 0 < st["gone"] < 6 and st["mean"] < 0.5 * st["full"]:
        st.update(slow=1.0, since=999.0, act=0, storm=0.0, gone=0.0, full=0.0, count=0.0, passing=99.0, hush=0.0, heavy=0.0)
    alive = min(1.0, 3 * f.energy)
    st["count"] += beats * (alive > 0.3)
    listen(st, f, beats)
    since, act, gone = st["since"], st["act"], st["gone"]
    scene = int(since // 32) % 2
    goal = (s.drive if act else 0.0) if since > 16 else 1.0
    st["storm"] += (goal - st["storm"]) * (1 - np.exp(-beats / 3))
    playing = act > 0 and not gone and since < 900
    storm = st["storm"] if playing else 0.0
    turn = 0 if act < 3 or gone else 1 + scene if act == 3 else int(since // 16 + 2) % 3
    g = st["ways"][turn]
    up, away, side = g["up"], g["away"], g["side"]

    # How fast he falls. A kick is a lurch, a breakdown hangs him in the air.
    st["hush"] += (float(gone > 5) - st["hush"]) * (1 - np.exp(-beats / 1.5))
    hush = st["hush"] if gone else 0.0
    st["again"] += beats
    if h.held > 0.25:
        if gone > 5 and st["mute"] > 6:  # he has been silent in the air, and now he sings
            st["again"] = 0.0
        st["mute"] = 0.0
    else:
        st["mute"] += beats
    st["stepped"] += beats
    step_now = (ear.beat or ear.kick) and st["stepped"] > 0.7
    if step_now:
        st["stepped"] = 0.0
    st["lurch"] = 1.0 if step_now else st["lurch"] * np.exp(-beats / 0.4)
    st["crack"] = 1.0 if ear.snap else st["crack"] * np.exp(-beats / 0.5)
    st["sung"] = 1.0 if h.note else st["sung"] * np.exp(-beats / 0.7)
    lurch = st["lurch"]
    pace = (0.18 if gone else 0.07 + 0.18 * storm) * (1 - 0.93 * hush) * (0.45 + 1.4 * lurch * (1 - hush))
    step = beats * pace * (0 if f.freeze else 1)
    st["fallen"] += step
    st["rise"] += 5.0 * step  # never wrapped: the rooms and floors would jump
    st["passing"] += beats
    storey, q, rise = int(st["fallen"]), st["fallen"] % 1.0, st["rise"]
    here, before = storey * 3 % 4, (storey - 1) * 3 % 4
    height = 1.05 - 2.1 * q
    spin = away[here]
    loud = max(h.level * h.shine, st["sung"])
    st["lamp"] += (loud - st["lamp"]) * (1 - np.exp(-beats / 0.15))

    # Every note falls off him
    st["sparks"] += beats * (0.35 + 0.5 * st["sparks"]) * (0.6 + 0.8 * storm) * (0 if f.freeze else 1)
    if h.note:
        k = st["next"] = (st["next"] + 1) % 6
        st["sparks"][k], st["from"][k] = 1.0 - height, here

    # Which of the building's shapes this is
    rooms = act in (2, 4) and scene == 0
    floors = act in (1, 3, 4) and scene == 1
    ripping = not rooms and not floors

    # Windows on the other posts slide up past him. In the intro they go out one by one.
    row = (up + 1) * 2.6 - rise
    number = np.floor(row).astype(int) % 64
    pane = g["post"].any(axis=0) & (row % 1.0 < 0.58) & (side != here)
    many = 0.55 * max(0.0, 1 - st["count"] / 48) if not act else 0.5 if ripping else 0.0
    shown = pane & (st["lit"][side, number] < many) & ((side == (here + 2) % 4) | (act > 0))
    warm = st["warm"]
    warm *= np.exp(-beats / 48)
    if h.note:
        level = int(np.floor((height + 1) * 2.6 - rise)) % 64
        warm[(here + 1 + storey % 3) % 4, level] = 1.0
    kept = pane & (warm[side, number] > 0.3) & (act == 4)  # lamps left on by the voice
    dark = 0.0 if gone else 1.0
    paint(rgb, shown, c["pane"], dark * alive * (0.55 + 0.3 * ear.rumble + 0.3 * storm))

    if ripping:
        # The floor under him tears at his corner. Once he's through it's the ceiling, still tearing.
        under = 0.62 * np.clip((q - 0.45) / 0.55, 0, 1) ** 1.6
        over = 0.62 + 1.1 * q
        if since < 7:  # it holds until the storey lands on it, then rips from end to end
            under = np.clip((since - 3) / 3, 0, 1) ** 1.3
        old = away[before]
        fade = 1.0 if act else np.clip(1.15 - st["count"] / 60, 0.6, 1)
        power = alive * dark * fade * (0.32 + 0.60 * storm + 0.30 * lurch)
        paint(rgb, g["floor"] & (spin > under), c["floor"], power)
        far = g["post"][(before + 2) % 4]
        path = np.where(g["roof"], old, np.where(far, 1 + (1 - up) / 4, -9))  # round the roof, down the far post
        if act:  # it comes down in pieces: hard slabs run both ways round and off down the far post
            piece = (path >= 0) & (path < over) & ((2.5 * path - 0.7 * rise) % 1.0 < 0.42)
            rgb[piece] = c["floor"] * power
        tear = g["floor"] * (np.abs(spin - under) < 0.05) * (under > 0.02) + (np.abs(path - over) < 0.05)
        rgb += c["torn"] * (tear * power * (0.6 + 0.7 * st["crack"]))[:, None]
    elif playing:
        if floors:  # whole floors, tilted two ways, sweep up past him
            one = ((up + 0.55 * g["a"] - 0.40 * rise) / 2.1) % 1.0 < 0.17
            two = ((up - 0.75 * g["b"] - 0.55 * rise) / 2.9) % 1.0 < 0.14
        else:  # rooms tumble through the frame, end over end
            spun = 0.55 * rise
            one = box(turned(st["xyz"], 0.6, spun, 0.4, (0.35, 0.0, 0.25)), 0.62, 1.9, 0.80) < 0
            if act == 4:
                two = box(turned(st["xyz"], 2.1, -0.8 * spun, 0.9, (-0.3, 0.1, -0.3)), 1.9, 0.46, 0.66) < 0
            else:
                two = g["floor"] & (away[(here + 2) % 4] < 0.3)
        both = one & two
        power = alive * (0.62 + 0.38 * lurch)
        paint(rgb, one & ~both, c["floor"], power)
        paint(rgb, two & ~both, c["pane"], 1.1 * power)
        paint(rgb, both, c["torn"], power)

    # Intro: once the windows are out, one lit storey at a time still slides up the other posts
    if not act and st["count"] > 20:
        last = g["post"].any(axis=0) & (side != here) & (row % 6.5 < 1.7 * min(1.0, (st["count"] - 20) / 8))
        paint(rgb, last, c["floor"], alive * (0.7 + 0.3 * lurch))

    # Intro: when the band swells, one lit storey slides up past him and is gone
    if st["passing"] < 6 and not act:
        passes = np.abs(up - (-1.05 + 2.4 * (st["passing"] / 5) ** 0.8)) < 0.16
        passes &= (away[here] > 0.2) | (away[before] < 0.2)
        paint(rgb, passes, c["floor"], 0.75 * alive)

    # What his lamp reaches turns to ember, with a hard edge
    man = (g["axes"][0] * height + g["axes"][1] * ROUND[here, 0] + g["axes"][2] * ROUND[here, 1])
    lit = (np.square(st["xyz"] - man).sum(axis=1) < (0.45 + 0.85 * st["lamp"]) ** 2) & (act > 0)
    rgb[lit] = c["coat"] * rgb[lit].max(axis=1)[:, None]
    if act == 4:
        rgb[kept] = c["man"] * dark * alive * 0.7

    # The hit. Everything else goes black for it.
    if since < 6 and playing:
        rgb *= 0.0 if since < 3 else (since - 3) / 3
        t = min(1.0, since / 3)
        if act == 1:  # the top storey breaks loose and falls to the ground
            low, high = 0.30 - 1.5 * t ** 1.8, 2.0 if since < 0.6 else 1.1 - 2.0 * ((since - 0.6) / 2.4) ** 1.5
            hit = (up > low) & (up < max(high, low + 0.3))
        elif act == 3:  # the building topples: a slope that swings over on to its side
            lean = 0.6 + 1.0 * t ** 1.6
            tall = np.cos(lean) * st["xyz"][:, 1] - np.sin(lean) * st["xyz"][:, 0]
            hit = tall > -0.05 + 0.6 * t
        elif rooms and act == 2 and since < 1.2:  # it lands: a white room, floor, ceiling and one wall
            hit = one | g["floor"] | g["roof"]
        else:
            hit = (one | (two if act == 4 else g["floor"])) if rooms else g["floor"]
        if since < 3:
            paint(rgb, hit, c["torn"], alive * (1 - 0.35 * t))
        else:  # and the ground it lands on
            paint(rgb, g["floor"] & (spin > (since - 3) / 3), c["torn"], alive * (6 - since) / 3)

    # Breakdown: one tall window. His voice lets the light down it, and beat by beat the blind goes up.
    if hush > 0.01:
        left = max(0.0, 1 - (gone - 5) / 28)
        x, y, z = st["xyz"].T
        blind = (z > 0.9) & (y > 0.96 - 2.0 * left * (0.45 + 0.55 * h.held)) & (x < 2.2 * left - 1.0 + 0.1)
        paint(rgb, blind, c["floor"], hush * alive * (0.55 + 0.45 * h.level))
        if st["again"] < 12:
            shut = -1.1 + 2.1 * np.floor(st["again"] / 2) / 6
            walls = ((z > 0.9) & (x > -0.2) | (z < -0.9) & (x < 0.2)) & (y > shut) & ~blind
            first = np.clip(1.5 - st["again"] / 4, 0, 1)  # white as it opens, then the building's blue
            paint(rgb, walls, c["torn"] * first + c["floor"] * (1 - first), alive)
    rgb *= (1 - 0.25 * h.shine) * s.light

    # The man
    see = min(1.0, 0.25 + 2 * alive) * s.hero_light
    for d, k in zip(st["sparks"], st["from"]):
        if d < 6:
            rgb[np.abs(g["way"][k] - d) < 0.085] = c["man"] * see * min(1.0, (6 - d) / 2)
    size = (0.12 + 0.12 * loud + 0.05 * storm) * f.size
    above = up - height
    mine = spin < 0.10
    body = mine * np.clip((size - np.abs(above)) * 14, 0, 1)
    tail = 0.25 + 0.55 * h.shine + 0.5 * storm
    coat = mine * (above > 0) * np.clip(1 - above / tail, 0, 1) ** 1.5
    # He lands on nothing: his light spills a little way along the floor as it opens
    spill = g["floor"] * np.clip(1 - spin / 0.14, 0, 1) * np.clip(1 - (height + 1) / 0.5, 0, 1)
    i = np.flatnonzero(body + coat + spill)
    body, coat, spill = body[i, None], coat[i, None], spill[i, None]
    rgb[i] = (rgb[i] * (1 - np.clip(body + coat, 0, 1) * see) + c["coat"] * ((coat * (0.25 + 0.55 * loud) + spill * 0.5) * see)
              + (c["man"] + 0.25 * loud) * (body * (0.55 + 0.6 * loud) * see))
