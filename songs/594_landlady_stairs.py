"""A strict landlady on the stairs. Three edges of the cube make a zigzag flight (floor rail, post, top
rail) cut into chunky cream treads. She's a square black shadow with a tweed-brown outline, and goes up
one heavy tread for each broken kick. A ring of silver keys jangles ahead of her on the snares, and
only the treads by the keys are lit. When the beat stops, so does she, and the hall light times out tread
by tread. At the drop she throws the fuse: the treads flip over like dominoes into a slide and down she
comes in a shower of sparks, a pair of pink slippers clattering down the flight opposite. Every other
eight bars she's back on her feet, stamping up both flights with doors slamming on the snare. After the
second drop the slippers are running up as she comes down."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mrs Macintyre (Original Mix)", "artist": "Skope, Disprove", "bpm": 134, "seconds": 254}
SWATCHES = {"cream": "#ffdc9c", "tweed": "#a84a10", "silver": "#c4dcff", "spark": "#ff9a14", "slipper": "#ff3c96"}
BINS, STEPS = 540, 18                       # a flight is three edges long with six treads on each
RING = (0, 1, 5, 4)                         # the floor corners in order. Add 2 for the one above


def setup(cube):
    ways = []
    for r in range(4):
        far, which = np.full(cube.n, -1.0), np.zeros(cube.n, int)
        for z in (0, 1):
            a, b, d = (RING[(r + 2 * z + k) % 4] for k in range(3))
            for leg, (start, end) in enumerate(((a, b), (b, b + 2), (b + 2, d + 2))):
                idx, along = cube.route(start, end)
                far[idx], which[idx] = leg + np.clip(along, 0, 0.999), z
        on = np.flatnonzero(far >= 0)
        ways.append((on, which[on], (far[on] / 3 * BINS).astype(int), far[on]))
    at = Place(cube)
    x, z = at.x, at.z
    doors = [np.flatnonzero(m > 0.9) for m in (z, x, -z, -x)]
    return {"hero": Hero("drums"), "score": Score(), "ways": ways, "doors": doors, "grain": at.grain,
            "u": (np.arange(BINS) + 0.5) / BINS * 3, "top": np.flatnonzero(at.corner & (at.y > 0)),
            "turn": 0, "step": 0, "pos": 0.0, "stamp": 0.0, "jangle": 0.0, "keys": np.array([0.2, 0.5, 0.8]),
            "door": 0.0, "side": 0, "slide": 3.0, "slip": 0.0, "flow": 0.0, "patter": 0.0, "hall": 1.0, "sliding": 0.0, "tick": 0.0}


def render(f, rgb):
    st, c, u = f.state, f.colour, f.state["u"]
    s = st["score"].follow(f, st["hero"])
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(step=0, pos=0.0, sliding=0.0, door=0.0, hall=1.0)
    down = s.storm > 0.45 and s.scene % 2 == 0          # the slide, or the stairs
    if s.drop:
        st["slide"], st["slip"], st["sliding"] = 3.0, 3.0, 0.0
        st["turn"] = (st["turn"] + 1) % 4
    st["sliding"] = min(1.2, st["sliding"] + beats) if down else 0.0
    both = s.storm > 0.45
    chase = s.drops >= 2

    # --- what the drums do ---------------------------------------------------------------
    st["stamp"] *= np.exp(-beats / 0.45)
    st["jangle"] *= np.exp(-beats / 0.5)
    st["door"] *= np.exp(-beats / 0.35)
    st["patter"] *= np.exp(-beats / 0.4)
    if ear.kick:
        st["stamp"] = 1.0
        if not down:
            st["step"] += 1
            if st["step"] >= STEPS:                      # the top of this flight. On to the next
                st["step"], st["pos"], st["turn"] = 0, -1.0, (st["turn"] + 1) % 4
    if ear.snap:
        st["jangle"], st["patter"] = 1.0, 1.0
        if both:
            st["door"], st["side"] = 1.0, (st["side"] + (1 if s.scene % 2 else 2) + (ear.beats % 4 == 0)) % 4
    st["tick"] += beats * 4
    if st["tick"] >= 1:                                  # the keys never quite hang still
        st["tick"] %= 1.0
        swing = 0.10 + 0.55 * st["jangle"] + 0.25 * ear.air
        st["keys"] = np.clip(np.array([0.2, 0.55, 0.9]) + swing * (rng.random(3) - 0.5), 0, 1.3)
    st["pos"] += (st["step"] - st["pos"]) * (1 - np.exp(-beats / 0.07))
    st["hall"] = min(1.0, st["hall"] + beats / 2) if s.drive > 0.5 or not s.drops else max(0.0, st["hall"] - beats / 28)

    on, which, bins, far = st["ways"][st["turn"]]
    tex = np.zeros((2, BINS, 3))

    def put(flight, tone, v):
        tex[flight] += np.multiply.outer(v, tone)

    # --- the stairs ----------------------------------------------------------------------------
    tread, part = np.floor(u * 6), u * 6 % 1
    wood = (part > 0.16) & (part < 0.72)
    front = 3 - 3.2 * st["sliding"]                      # the flip runs down from the top
    stairs = u < front if down else np.ones(BINS, bool)
    for z in (0, 1) if both else (0,):
        gap = tread - st["pos"]
        near = np.clip(1 - np.abs(gap - 1.5) / 4.5, 0, 1)
        lamp = 0.10 * (tread < st["hall"] * STEPS) + 0.60 * near * (0.45 + 0.55 * st["jangle"])
        if both:
            lamp = 0.14 + 0.45 * near + 0.45 * st["stamp"] * ((tread + st["step"]) % 3 == 0)
        put(z, c["cream"], stairs * wood * lamp * alive)

    # --- her, going up ------------------------------------------------------------------------------
    if not down:
        mid = u * 6 - (st["pos"] + 0.5)
        big = 1.05 + 0.40 * st["stamp"] + 0.35 * s.storm
        for z in (0, 1) if both else (0,):
            tex[z][np.abs(mid) < big + 0.45] = 0.0
            put(z, c["tweed"], ((np.abs(mid) < big + 0.45) & (np.abs(mid) > big)) * (0.75 + 0.75 * st["stamp"]) * alive)
            put(z, c["cream"], ((mid < -big - 0.45) & (mid > -big - 1.35)) * st["stamp"] * 1.2 * alive)   # the tread she just hit
            for k in st["keys"]:
                key = np.abs(mid - big - 1.1 - 2.4 * k) < 0.17
                put(z, c["silver"], key * (0.40 + 1.1 * st["jangle"]) * alive * s.hero_light)

    # --- the slide ------------------------------------------------------------------------------------
    else:
        fast = 0.55 + 0.35 * chase
        st["flow"] += beats * 1.1
        ramp = (u * 1.5 + st["flow"]) % 1.0
        shine = np.where(ramp < 0.5, (1 - ramp / 0.5) ** 1.3, 0) * (u >= front)
        for z in (0, 1):
            put(z, c["cream"], shine * (0.55 + 0.50 * ear.rumble + 0.25 * st["stamp"]) * alive)
        put(0, c["silver"], (np.abs(u - front) < 0.12) * 1.3)
        put(1, c["silver"], (np.abs(u - front) < 0.12) * 1.3)
        if st["sliding"] > 0.3:
            st["slide"] -= beats * fast * (0.55 + 0.45 * (3 - max(0, st["slide"])))
            st["slip"] -= beats * fast * 1.2
        if st["slide"] < -0.35:                           # off the bottom, and down the next one
            st["slide"], st["slip"] = 3.2, 3.2
            st["turn"] = (st["turn"] + (3 if chase else 1)) % 4
        mid = u - st["slide"]
        size = 0.38 + 0.08 * st["stamp"]
        tex[0][np.abs(mid) < size] = 0.0
        roll = np.floor((mid / size + 1) * 2.5 + 2 * st["flow"]) % 2      # head over heels
        put(0, c["tweed"], (np.abs(mid) < size) * np.where(np.abs(mid) > 0.72 * size, 1.9, 1.2 * roll) * alive)
        run = 3 - st["slip"] if chase else st["slip"]    # later they run up past her
        for k, foot in enumerate((0.0, 0.34)):
            hop = 0.10 * np.sin(np.pi * (4 * st["flow"] + k))
            shoe = np.abs(u - run - foot - hop) < 0.12
            tex[1][np.abs(u - run - foot - hop) < 0.17] = 0.0
            put(1, c["slipper"], shoe * (1.4 + 0.6 * st["patter"]) * alive * s.hero_light)

    hot = tex.max(axis=2)[which, bins] > 0.004
    rgb[on[hot]] += tex[which[hot], bins[hot]].astype(np.float32)

    if down:                                             # sparks where she scrapes, thinning out behind her
        trail = far - st["slide"]
        spit = (which == 0) & (trail > 0.34) & (trail < 1.25)
        hit = (st["grain"][on] * 97 + np.floor(st["flow"] * 7) * 0.377) % 1 < 0.6 * np.clip(1.4 - trail, 0, 1)
        rgb[on[spit & hit]] += c["spark"] * (1.3 * alive)
    if both and st["door"] > 0.03:                       # a door slams on one side of the house
        door = st["doors"][st["side"]]
        rgb[door] += c["silver"] * (0.75 * st["door"] * alive)
    if s.since < 1.5:                                    # the fuse
        t = s.since / 1.5
        top = st["top"]
        crack = (st["grain"][top] * 53 + np.floor(s.since * 8) * 0.618) % 1 < 0.7 * (1 - t)
        rgb[top[crack]] += c["spark"] * 1.4
    rgb *= s.light
