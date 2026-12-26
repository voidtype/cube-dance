"""A standoff in heat haze. Two gunslingers are two posts at opposite corners, everything between them is dark.

The guitar is the stare: every note is a white slit of eyes on one post, then on the other, as high
as the note, with a turquoise mirage of it below, and a glance crosses the rails to the other man.
The sun is four hollow dashes in the top square. They creep towards the corners as a drop comes near,
and when the square closes it's noon: everything goes black. The intro is only men, sun and boots.
In the breakdown they're gone: a turquoise horizon tips slowly round the whole frame, and burns white
where a tumbleweed rolls through it.
The drop is a shot: a hard cone of muzzle light flies across the cube and out the other side, and a
red shell bursts from the corner it hits. The first drop is one shot, the second is fanned, three
from alternate sides, and in the third both fire two guns, high along the rails and low along the
floor, orange against red, white where the blasts meet.
Then the bass is the gun. It duels from post to post, turns a six-chamber cylinder a notch a note,
ricochets round the frame and lights the post it strikes, or swings the long noon shadows, in a new order after each drop. Later
on the duel reaches further, the cylinder's two rims turn against each other and slugs leave twin rings.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, Walkers, ball, skin, turned

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "High Noon", "artist": "Feed Me", "bpm": 114, "seconds": 256}
SWATCHES = {"noon": "#fff4d8", "dust": "#e88a3a", "blood": "#e01020", "mirage": "#18c8c0"}
ORDER = ((0, 1, 2, 3), (1, 3, 0, 2), (2, 0, 1, 3))  # what the bass does, eight bars each
WIDE = (0.62, 0.48, 0.45)  # each drop's muzzle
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
        # aimed level, at his hat, and at his boots
        off = [np.hypot((q[:, 0] + q[:, 2]) / np.sqrt(2), q[:, 1] - tilt * ahead) for tilt in (0, 0.42, -0.42)]
        muzzle.append((ahead.astype(np.float32), np.float32(off)))
    return {
        "hero": Hero("lead", 300, 900), "gun": Hero("bass", 60, 260), "score": Score(), "at": at,
        "post": [s < 0.34 for s in side], "legs": legs, "muzzle": muzzle, "walk": Walkers(cube, 3),
        "roof": at.up > 0.9, "floor": at.up < 0.1, "mid": np.minimum(np.abs(at.x), np.abs(at.z)),
        "low": [np.linalg.norm(cube.xyz - cube.corner_xyz[i], axis=1) for i in (5, 1, 0, 4)],
        "struck": [np.hypot(cube.xyz[:, 0] - q[0], cube.xyz[:, 2] - q[2]) < 0.34 for q in np.asarray(cube.corner_xyz)[[5, 1, 0, 4]]],
        "corner": np.asarray(cube.corner_xyz)[[5, 1, 0, 4]][:, [0, 2]], "mark": 0, "wave": np.float32([26 * at.up**0.7, 43 * at.up + 2 * at.x]),
        "lake": np.float32([9 * (at.x + at.z), 14 * (at.x - at.z)]),
        "teeth": 5 * np.arctan2(at.y + 1, np.abs(at.x) - np.abs(at.z) + 1e-3), "haze": 0.0, "roll": 0.0, "eyes": [], "who": 0, "shots": [], "side": 0, "notch": 0, "turn": 0.0,
        "spur": [0.0, 0], "glance": [], "fired": 9.0, "sun": 0.2, "swing": 0.0, "kicked": 0.0, "bang": 0.0, "weed": 0.0,
    }


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h, gun = st["hero"], st["gun"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, f.cube.xyz
    beats = f.dt / s.span
    gun.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["eyes"].clear(), st["shots"].clear(), st["glance"].clear()
        st.update(sun=0.2, weed=0.0, bang=0.0, fired=9.0)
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
    near = max(np.clip(1 - s.togo / 24, 0, 1), 0.8 * ear.lift * (1 - s.drive))
    quiet = (1 - storm) * alive
    ease("weed", calm * alive * (s.drops > 0), 2.0)
    lost = st["weed"]  # only the breakdown is a mirage, the intro is two men and the sun
    if quiet > 0.02:
        # the lake that isn't there: broken dashes sliding both ways along the floor
        if s.opened > 28:
            dash = np.sin(st["lake"][0] + 5 * sway) + np.sin(st["lake"][1] - 8 * sway)
            add(c["mirage"], st["floor"] * (dash > 1.15) * quiet * 0.4 * (1 - lost))
        # the two of them, barely there, and boots on the kick
        for k, post in enumerate(st["post"]):
            if s.opened > 14:  # at first there's only the sun and the stare
                add(c["dust"], post * (ripple > 0.75) * (g.up < 0.72) * quiet * 0.22 * (1 - lost))
            if ear.beats % 2 == k and s.opened > 14:
                add(c["blood"], post * (g.up < 0.26) * st["kicked"] * quiet * (1 - 0.7 * lost))
    if lost > 0.02:
        # the horizon: one tilted sheet through the frame, sinking as noon comes
        tip = turned(xyz, 1.7 * sway, 0.5 * np.cos(0.9 * sway), 0.0, at=(0, 0.25 - 1.2 * near, 0))
        sky = np.abs(tip[:, 1]) < 0.085
        # and under it the lake that isn't there, all broken glints. Above it, nothing.
        glint = np.sin(st["lake"][0] + 5 * sway) + np.sin(st["lake"][1] - 8 * sway)
        water = (tip[:, 1] < -0.2) & (np.where(np.abs(g.y) > 0.86, glint, ripple) > 0.95)
        add(c["mirage"], water * lost * 0.42)
        # tumbleweed, burning where it rolls through the horizon
        st["roll"] += beats * (0.13 + 0.08 * ear.air)
        way = st["roll"] % 4
        i, u = int(way), way % 1
        ring = np.asarray(f.cube.corner_xyz)[[0, 1, 5, 4, 0]]
        here = ring[i] + (ring[i + 1] - ring[i]) * u
        here = here + np.array([0, 0.3 + 0.75 * abs(np.sin(st["roll"] * np.pi * 2.5)), 0])
        p = turned(xyz, i * np.pi / 2, st["roll"] * 7, 0.4, at=here)
        twigs = np.abs(np.sin(9 * p[:, 1] + 4 * p[:, 0])) * np.abs(np.sin(8 * p[:, 2] - 5 * p[:, 0]))
        bush = ball(p, 0.66) < 0
        add(c["mirage"], sky * ~bush * lost * 0.7)
        add(c["dust"], bush * ~sky * (twigs > 0.28) * lost * 0.95)
        add(c["noon"], bush * sky * lost * 1.2)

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
    bold = s.drops > 1  # the later choruses are fought harder
    st["fired"] += beats
    if gun.note and armed > 0.3:
        st["side"] ^= 1
        st["notch"] += 1
        st["fired"] = 0.0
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
            # and his gun spits a short hard cone that flies off the muzzle
            ahead, off = st["muzzle"][st["side"]]
            front = 1.6 + 2.6 * st["fired"]
            spit = (ahead > front - 1.2) & (ahead < min(front, 2.5 + 0.8 * bold)) & (off[1 + st["side"]] < 0.5 + 0.5 * ahead)
            add(c["blood"] if st["side"] and bold else c["dust"], (spit & ~me) * (0.7 + 0.3 * growl) * armed)
        elif scene == 1:  # the cylinder: six chambers, a notch a note, one of them loaded
            st["turn"] += (st["notch"] - st["turn"]) * (1 - np.exp(-beats / 0.10))
            spin = np.where(g.y > 0, st["turn"], -st["turn"]) if bold else st["turn"]
            place = (g.around * 6 - spin) % 6
            gap = np.abs(place % 1 - 0.5)
            loaded = place < 1
            rim = np.abs(g.y) > 0.86
            add(c["dust"], rim * (gap < 0.27) * ~loaded * 0.75 * armed)
            add(c["noon"], loaded * (gap < 0.34 + 0.16 * growl) * (0.55 + 0.55 * growl) * armed)
            across = (place >= 3) & (place < 4)
            add(c["blood"], across * ~rim * (gap < 0.45) * growl * 0.9 * armed)
        elif scene == 2:  # ricochets: three slugs flung round the frame by every growl
            st["walk"].move(beats * (0.10 + 1.7 * growl))
            lit = st["walk"].light(0.55 + 0.40 * growl).max(axis=1)
            add(c["dust"], np.minimum(1, 1.8 * lit) * 0.8 * armed)
            add(c["noon"], (lit > 0.55) * (0.35 + 0.9 * growl) * armed)
            # every note one of them hits a post, which stands solid till the next (the far one bleeds, later on)
            if st["fired"] == 0.0:
                gone = ((st["corner"] - st["walk"].at[st["notch"] % 3][[0, 2]]) ** 2).sum(axis=1)
                gone[st["mark"]] += 99  # never the same post twice
                st["mark"] = int(gone.argmin())
            add(c["noon"], st["struck"][st["mark"]] * (0.5 + 0.5 * growl) * armed)
            if bold:
                add(c["blood"], st["struck"][(st["mark"] + 2) % 4] * 0.75 * armed)
            # and each one leaves a ring where the kick finds it
            wide = 0.35 + 1.5 * (1 - st["kicked"])
            spots = st["walk"].at.astype(np.float32)
            one = np.abs(ball(xyz - spots[ear.beats % 3], wide)) < 0.12
            if bold:  # two at once, red against turquoise, white where they cross
                two = np.abs(ball(xyz - spots[(ear.beats + 1) % 3], wide)) < 0.12
                add(c["blood"], (two & ~one) * st["kicked"] * armed)
                add(c["noon"], (two & one) * st["kicked"] * armed)
                one = one & ~two
            add(c["mirage"], one * st["kicked"] * armed)
        else:  # noon has passed: two long shadows tick round, only their edges and floor alight
            ease("swing", ear.beats * 0.125, 0.12)
            wedge = np.abs(((g.around - st["swing"] * 0.5) * 2) % 1 - 0.5)
            add(c["blood"], (wedge < 0.17) * (np.abs(g.y) > 0.86) * (0.45 + 0.4 * st["kicked"]) * armed)
            add(c["mirage"], (np.abs(wedge - 0.19) < 0.022) * 0.9 * armed)
            me = st["post"][st["side"]]
            add(c["noon"], me * (np.abs(g.y) < 0.15 + 0.8 * growl) * (0.2 + 0.8 * growl) * armed)
    hit(st["shots"], 2.4, 0.7, c["dust"], 0.9 * armed)

    # --- the shot: once, fanned, or both at once ---------------------------------------------
    now, kind = s.since, (s.drops - 1) % 3
    if now < 12:
        turn = (s.drops - 1) // 3 % 2
        fires = (((0, turn, 0),), ((0, 1, 1), (1.0, 0, 2), (2.0, 1, 0)), ((0, 0, 1), (0, 1, 1)))[kind]
        rgb *= np.clip((now - 2.5 - 0.8 * (kind == 1)) / 1.0, 0, 1)
        blasts, shells = [], []
        for start, who, aim in fires:
            u = now - start
            if u < 0:
                continue
            ahead, off = st["muzzle"][who]
            if u < 1.3:  # a hard block of light leaves the muzzle, crosses the cube and is gone
                blast = (ahead > max(-0.5, 5 * (u - 0.55))) & (ahead < 1.9 + 9 * u) & (
                    (np.minimum(off[1], off[2]) if kind == 2 else off[aim]) < WIDE[kind] + 0.5 * np.maximum(ahead, 0))
                blasts.append(((blast | (st["post"][who] & (u < 0.8))), who, u))
            hit([[u, 0 if not who else 2, who], [u, 1 if not who else 3, who]], 2.6, 0.8, c["dust"], np.clip(3 - u * 2, 0, 1))
            hurt = u - 0.55
            if hurt > 0:
                post = st["post"][1 - who]
                if hurt < 3.4:
                    spot = np.asarray(f.cube.corner_xyz[4 if who == 0 else 1]) * np.float32([1, 0, 1])
                    shells.append((np.abs(ball(xyz - spot, 0.35 + 1.15 * hurt)) < 0.24, min(1, 2 * (3.4 - hurt))))
                if start == fires[-1][0]:  # he bleeds out, top to bottom
                    drain = 1.0 - hurt / 9
                    add(c["blood"], post * (g.up < drain) * 0.9)
                    add(c["noon"], post * (np.abs(g.up - drain) < 0.025) * (hurt < 9))
        for blast, who, u in blasts:
            alone = blast if len(blasts) < 2 else blast & ~blasts[1 - who][0] if kind == 2 else blast
            hot = np.exp(-max(0.0, u - 0.25) / 0.15) if kind != 2 else 0.0
            tone = c["blood"] if kind == 2 and who else c["dust"]
            add(tone * (1 - hot) + c["noon"] * hot, alone * 1.1)
        if kind == 2 and len(blasts) == 2:
            add(c["noon"], (blasts[0][0] & blasts[1][0]) * 1.1)
        for shell, power in shells:
            add(c["blood"], shell * power * 1.2)
        if len(shells) > 1:  # where two shells cross, the mirage shows through
            both = np.flatnonzero(shells[-1][0] & shells[-2][0])
            rgb[both] = c["mirage"] * 1.2 * shells[-2][1]

    rgb *= (1 - 0.5 * h.shine * (1 - 0.7 * storm)) * s.light

    # --- the sun, closing on noon ---------------------------------------------------------
    ease("sun", 0.13 + 0.12 * min(1, s.opened / 48) + 0.8 * near, 1.0)
    glare = (1 - storm) * alive * s.hero_light * (s.togo > 1.1)  # noon: the sun goes out
    gap = st["sun"] - st["mid"]
    disc = st["roof"] * (g.up > 0.93) * (gap > 0) * np.where(gap < 0.10, 1.0, 0.16 + 0.12 * ear.air)
    add(c["noon"], disc * glare)

    # --- the stare ------------------------------------------------------------------------
    if h.note:
        st["who"] ^= 1
        st["eyes"] = st["eyes"][-3:] + [[0.0, st["who"], 0.36 + 0.5 * float(np.clip(h.pitch, 0, 1))]]
        if not st["glance"] or st["glance"][-1][0] > 0.4:
            st["glance"] = st["glance"][-2:] + [[0.0, 0 if h.pitch > 0.45 else 1, st["who"]]]
    # each look crosses to the other man, by the high road or the low one
    for one in st["glance"]:
        one[0] += beats
        shown = (1 - storm) * alive * s.hero_light * (s.togo > 1.1)
        if one[0] < 2 and shown > 0.03:
            for idx, along in st["legs"][one[1] + 2 * one[2]][one[2]]:
                rgb[idx] += c["noon"] * ((np.abs(along - one[0]) < 0.07) * shown)[:, None]
    for one in st["eyes"]:
        one[0] += 0.0 if h.on and one is st["eyes"][-1] else beats
        glow = np.exp(-one[0] / 0.45) * alive * s.hero_light * (1 - 0.6 * storm) * (s.togo > 1.1 or storm > 0.9)
        if glow < 0.03:
            continue
        post, wobble = st["post"][one[1]], 0.02 * np.sin(8 * sway + 5 * g.x)
        add(c["noon"], post * (np.abs(g.up - one[2] + wobble) < 0.075) * 1.3 * glow)
        add(c["mirage"], post * (np.abs(g.up - 0.62 * one[2] + 0.08) < 0.12) * (ripple > 0.1) * 0.75 * glow * (1 - lost))
