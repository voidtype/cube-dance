"""A standoff in heat haze. Two gunslingers are two posts at opposite corners, everything between them is dark.

The guitar is the stare: every note is a white slit of eyes on one post, then on the other, as high
as the note, with a turquoise mirage of it below. The sun is four white dashes in the top square.
They creep towards the corners as a drop comes near, and when the square closes it's noon. Spurs
glint in the bottom corners and a tumbleweed bounces round the floor in the breakdown.
The drop is one shot: a hard cone of muzzle light from one post, a bullet along the rails, and a
red shell bursting out of the corner it hits, while that post bleeds out. Then the bass is the gun.
It duels from post to post, turns a six-chamber cylinder a notch a note, ricochets round the frame,
or swings the long noon shadows. Each drop is shot from the other side, every third from both
at once, and the duel, cylinder, ricochets and shadows come in a new order after each.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, Walkers, ball, skin, turned

API = 1
SONG = {"title": "High Noon", "artist": "Feed Me", "bpm": 114, "seconds": 256}
SWATCHES = {"noon": "#fff4d8", "dust": "#e88a3a", "blood": "#e01020", "mirage": "#18c8c0"}
ORDER = ((0, 1, 2, 3), (1, 3, 0, 2), (2, 0, 1, 3))  # what the bass does, eight bars each
WAYS = ((3, 7, 6), (1, 5, 4), (3, 2, 6), (1, 0, 4))  # from the first gunslinger to the second


def setup(cube):
    at = Place(cube)
    a, b = np.asarray(cube.corner_xyz[1]) * [1, 0, 1], np.asarray(cube.corner_xyz[4]) * [1, 0, 1]
    side = [np.hypot(cube.xyz[:, 0] - p[0], cube.xyz[:, 2] - p[2]) for p in (a, b)]
    legs = []
    for way in WAYS:
        there = [(i, d + k) for k, (p, q) in enumerate(zip(way, way[1:])) for i, d in [cube.route(p, q)]]
        back = [(i, d + k) for k, (p, q) in enumerate(zip(way[::-1], way[-2::-1])) for i, d in [cube.route(p, q)]]
        legs.append((there, back))
    # A cone from each gunslinger's chest, pointing across the cube at the other
    muzzle = []
    for p, sign in ((a, 1), (b, -1)):
        q = cube.xyz - p
        ahead = sign * (q[:, 0] - q[:, 2]) / np.sqrt(2)
        off = np.hypot((q[:, 0] + q[:, 2]) / np.sqrt(2), q[:, 1])
        muzzle.append((ahead.astype(np.float32), off.astype(np.float32)))
    return {
        "hero": Hero("lead", 300, 900), "gun": Hero("bass", 60, 260), "score": Score(), "at": at,
        "post": [s < 0.34 for s in side], "legs": legs, "muzzle": muzzle, "walk": Walkers(cube, 3),
        "roof": at.up > 0.9, "floor": at.up < 0.1, "mid": np.minimum(np.abs(at.x), np.abs(at.z)),
        "low": [np.linalg.norm(cube.xyz - cube.corner_xyz[i], axis=1) for i in (5, 1, 0, 4)],
        "wave": np.float32([26 * at.up**0.7, 43 * at.up + 2 * at.x]),
        "lake": np.float32([9 * (at.x + at.z), 14 * (at.x - at.z)]),
        "teeth": 5 * np.arctan2(at.y + 1, np.abs(at.x) - np.abs(at.z) + 1e-3), "haze": 0.0, "roll": 0.0, "eyes": [], "who": 0, "shots": [], "side": 0, "notch": 0, "turn": 0.0,
        "spur": [0.0, 0], "sun": 0.2, "swing": 0.0, "kicked": 0.0, "bang": 0.0, "weed": 0.0,
    }


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h, gun = st["hero"], st["gun"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, f.cube.xyz
    beats = f.dt / s.span
    gun.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["eyes"].clear(), st["shots"].clear()
        st.update(sun=0.2, weed=0.0, bang=0.0)
    alive = min(1.0, 4 * f.energy)
    storm, calm = s.storm, (1 - s.storm) * min(1.0, s.calm / 6)

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    st["haze"] += beats * (0.16 + 0.5 * gun.level * storm)
    st["kicked"] = 1.0 if ear.kick else st["kicked"] * np.exp(-beats / 0.35)
    # Haze: slices of a post slide out of sight and back. Thinner near the ground.
    sway = float(st["haze"])
    ripple = np.sin(st["wave"][0] - 7 * sway) + 0.8 * np.sin(st["wave"][1] - 11 * sway)

    def add(tone, amount):  # most lights are off, so only touch the others
        on = np.flatnonzero(amount)
        rgb[on] += tone * amount[on, None].astype(np.float32)

    def hit(bullets, speed, length, tone, power):
        for one in bullets:
            for idx, along in st["legs"][one[1]][one[2]]:
                behind = one[0] * speed - along
                lit = (behind > 0) * np.clip(1 - behind / length, 0, 1)
                rgb[idx] += (c["noon"] * ((behind > 0) & (behind < 0.16))[:, None] * 1.3 + tone * lit[:, None]) * power

    # --- the desert between shots ------------------------------------------------
    quiet = (1 - storm) * alive
    if quiet > 0.02:
        # the lake that isn't there: broken dashes sliding both ways along the floor
        lake = st["floor"]
        dash = np.sin(st["lake"][0] + 5 * sway) + np.sin(st["lake"][1] - 8 * sway)
        add(c["mirage"], lake * (dash > 1.15) * quiet * (0.22 + 0.4 * calm))
        # the two of them, barely there, and boots on the kick
        for k, post in enumerate(st["post"]):
            add(c["dust"], post * (ripple > 0.75) * (g.up < 0.72) * quiet * 0.22)
            if ear.beats % 2 == k:
                add(c["blood"], post * (g.up < 0.26) * st["kicked"] * quiet)
    # tumbleweed
    ease("weed", calm * alive, 2.0)
    if st["weed"] > 0.02:
        st["roll"] += beats * (0.13 + 0.08 * ear.air)
        way = st["roll"] % 4
        i, u = int(way), way % 1
        ring = np.asarray(f.cube.corner_xyz)[[0, 1, 5, 4, 0]]
        here = ring[i] + (ring[i + 1] - ring[i]) * u
        here = here + np.array([0, 0.3 + 0.55 * abs(np.sin(st["roll"] * np.pi * 2.5)), 0])
        p = turned(xyz, i * np.pi / 2, st["roll"] * 7, 0.4, at=here)
        twigs = np.abs(np.sin(9 * p[:, 1] + 4 * p[:, 0])) * np.abs(np.sin(8 * p[:, 2] - 5 * p[:, 0]))
        add(c["dust"], (ball(p, 0.62) < 0) * (twigs > 0.28) * st["weed"] * 0.95)

    # --- spurs --------------------------------------------------------------------
    if ear.snap and st["spur"][0] < 0.3:
        st["spur"] = [1.0, st["spur"][1] + 1]
    st["spur"][0] *= np.exp(-beats / 0.4)
    if st["spur"][0] > 0.03:
        far = st["low"][st["spur"][1] % 4]
        teeth = np.sin(st["teeth"] + 12 * st["spur"][0]) > 0
        add(c["noon"], (far < 0.42) * teeth * st["spur"][0] * alive * 0.9)

    # --- the bass is the gun ---------------------------------------------------------
    scene = ORDER[max(0, s.drops - 1) % 3][s.scene % 4]
    armed = storm * (s.since > 3) * alive
    if gun.note and armed > 0.3:
        st["side"] ^= 1
        st["notch"] += 1
        if scene in (0, 3):
            st["shots"] = st["shots"][-3:] + [[0.0, int(f.cube.rng.integers(4)), st["side"]]]
    for one in st["shots"]:
        one[0] += beats
    st["shots"] = [one for one in st["shots"] if one[0] < 1.5]
    growl = gun.level**1.5
    if armed > 0.02:
        if scene == 0:  # the duel: whoever fires stands lit, the other is an outline of haze
            me, you = st["post"][st["side"]], st["post"][1 - st["side"]]
            add(c["noon"], me * (ripple > 1.1 - 2.4 * growl) * (0.25 + 0.75 * growl) * armed)
            add(c["blood"], you * (ripple > 0.5) * 0.55 * armed)
        elif scene == 1:  # the cylinder: six chambers, a notch a note, one of them loaded
            st["turn"] += (st["notch"] - st["turn"]) * (1 - np.exp(-beats / 0.10))
            place = (g.around * 6 - st["turn"]) % 6
            gap = np.abs(place % 1 - 0.5)
            loaded = place < 1
            rim = np.abs(g.y) > 0.86
            add(c["dust"], rim * (gap < 0.27) * ~loaded * 0.42 * armed)
            add(c["noon"], loaded * (gap < 0.12 + 0.38 * growl) * (0.3 + 0.8 * growl) * armed)
            across = (place >= 3) & (place < 4)
            add(c["blood"], across * ~rim * (gap < 0.45) * growl * 0.9 * armed)
        elif scene == 2:  # ricochets: three slugs flung round the frame by every growl
            st["walk"].move(beats * (0.10 + 1.7 * growl))
            lit = st["walk"].light(0.55 + 0.40 * growl).max(axis=1)
            add(c["dust"], np.minimum(1, 1.8 * lit) * 0.8 * armed)
            add(c["noon"], (lit > 0.55) * (0.35 + 0.9 * growl) * armed)
            # and each one leaves a ring where the kick finds it
            spot = st["walk"].at[ear.beats % 3].astype(np.float32)
            add(c["mirage"], skin(ball(xyz - spot, 0.3 + 1.5 * (1 - st["kicked"])), 0.09) * st["kicked"] * armed)
        else:  # noon has passed: two long shadows tick round, only their edges and floor alight
            ease("swing", ear.beats * 0.125, 0.12)
            wedge = np.abs(((g.around - st["swing"] * 0.5) * 2) % 1 - 0.5)
            add(c["blood"], (wedge < 0.17) * (np.abs(g.y) > 0.86) * (0.45 + 0.4 * st["kicked"]) * armed)
            add(c["mirage"], (np.abs(wedge - 0.19) < 0.022) * 0.9 * armed)
            me = st["post"][st["side"]]
            add(c["noon"], me * (np.abs(g.y) < 0.15 + 0.8 * growl) * (0.2 + 0.8 * growl) * armed)
    hit(st["shots"], 2.4, 0.7, c["dust"], 0.9 * armed)

    # --- one shot ------------------------------------------------------------------------
    now = s.since
    if now < 12:
        both = s.drops % 3 == 0
        fires = (0, 1) if both else ((s.drops - 1) % 2,)
        rgb *= np.clip((now - 2.5) / 1.5, 0, 1)
        for who in fires:
            if now < 0.9:
                ahead, off = st["muzzle"][who]
                reach = 0.7 + 6 * now
                spread = 0.62 * np.exp(-now / 0.6)
                flare = (ahead > -0.25) & (ahead < reach) & (off < 0.45 + spread * np.maximum(ahead, 0) * 2.2)
                burn = np.exp(-now / 0.35)
                add(c["dust"] * (1 - burn) + c["noon"] * burn, flare * min(1.0, 2.2 * np.exp(-now / 0.4)))
                add(c["noon"], st["post"][who] * (np.abs(g.y) < 1.1 - now) * 1.1)
            hit([[now, 0 if not who else 2, who], [now, 1 if not who else 3, who]], 2.6, 0.8, c["dust"], np.clip(3 - now * 2, 0, 1))
            hurt = now - 0.75
            if hurt > 0:
                post = st["post"][1 - who]
                spot = np.asarray(f.cube.corner_xyz[4 if who == 0 else 1]) * np.float32([1, 0, 1])
                shell = skin(ball(xyz - spot, 0.25 + 1.25 * hurt), 0.20) * np.clip(1.3 - hurt / 3, 0, 1)
                add(c["blood"], shell * 1.3)
                drain = 1.0 - hurt / 9  # he bleeds out, top to bottom, in slices
                add(c["blood"], post * (g.up < drain) * np.clip(hurt * 4, 0, 1) * 0.9)
                add(c["noon"], post * (np.abs(g.up - drain) < 0.025) * (hurt < 9))

    rgb *= (1 - 0.5 * h.shine * (1 - 0.7 * storm)) * s.light

    # --- the sun, closing on noon ---------------------------------------------------------
    near = max(np.clip(1 - s.togo / 24, 0, 1), 0.8 * ear.lift * (1 - s.drive))
    ease("sun", 0.13 + 0.12 * min(1, s.opened / 48) + 0.8 * near, 1.0)
    glare = (1 - storm) * alive * s.hero_light
    disc = st["roof"] * (st["mid"] < st["sun"]) * (g.up > 0.93)
    add(c["noon"], disc * glare * (0.5 + 0.35 * near + 0.15 * ear.air))

    # --- the stare ------------------------------------------------------------------------
    if h.note:
        st["who"] ^= 1
        st["eyes"] = st["eyes"][-3:] + [[0.0, st["who"], 0.36 + 0.5 * float(np.clip(h.pitch, 0, 1))]]
    for one in st["eyes"]:
        one[0] += 0.0 if h.on and one is st["eyes"][-1] else beats
        glow = np.exp(-one[0] / 0.45) * alive * s.hero_light * (1 - 0.75 * storm)
        if glow < 0.03:
            continue
        post, wobble = st["post"][one[1]], 0.02 * np.sin(8 * sway + 5 * g.x)
        add(c["noon"], post * (np.abs(g.up - one[2] + wobble) < 0.075) * 1.3 * glow)
        add(c["mirage"], post * (np.abs(g.up - 0.62 * one[2] + 0.08) < 0.12) * (ripple > 0.1) * 0.75 * glow)
