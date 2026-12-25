"""The last tree in the city. A dead steel scaffold, one living corner.

1. THE VINE. Everything green grows out of a single root corner and climbs by twining: a hard
   diagonal stripe screwing its way round each truss edge, lunging forward on every kick. The
   intro is one shoot on black, and every eight bars another sets off by a different way.
2. THE LEAF (hero). Each note of the lead snaps open a pointed leaf on a vine, low notes by the
   root and high ones out at the tips. It opens white-lime, holds with the note, and shrivels.
   As the build goes on, moonlight falls through the scaffold: a hard sheet, then a shaft, then
   two sheets crossing. It's cold blue on steel, and lime wherever it touches a vine.
3. THE JUNGLE. First drop: the root throws out a solid lime claw, all three edges at once, which
   leaps a whole edge further on each beat and bursts into great magenta flowers, two at a time on opposite corners.
   Then a banded yellow snake, the owner of the eyes, hunts round the frame through the vines. Then
   only eyes and undergrowth. Then a machete on the snare fells everything above its cut.
4. THE FIRE. Second drop: the far half goes up at once, with green in front, a white-orange lip and
   char and sparks behind. Then two fireballs roll through the frame, white where they meet, then the
   crown burns from the top down, and last the root and the fire strike at each other from opposite
   corners. In a breakdown only fireflies and one leaf by the root are left.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, inside, skin, slab, tube, turned

API = 1
SONG = {"title": "Last Jungle", "artist": "Sub Focus", "bpm": 145, "seconds": 219}
SWATCHES = {"vine": "#0ac22a", "moss": "#00502c", "leaf": "#d8ff6a", "flower": "#ff1a8c", "eye": "#ffc800",
            "flame": "#ff5a00", "coal": "#b01000", "steel": "#3a5a78", "lip": "#ffe2a0"}
KNOBS = {"growth": Knob(1.0, 0.3, 2.0), "leaves": Knob(1.0, 0.0, 1.4)}
PADS = {"burst": Pad("fire", "vine"), "burn": Pad("hold", "flame")}
# Turns each vine takes from the root: which axis bit of the corner number to flip next
WAYS = ((2, 4, 1, 2, 4), (4, 1, 2, 4, 2), (1, 2, 4, 1, 2), (2, 1, 4, 2, 1))
ROOT = 5
LAIR = (0, 4, 6, 7, 5, 1, 3, 2)  # the snake's way round, through every corner once


def setup(cube):
    at = Place(cube)
    for name in ("x", "y", "z", "up", "lane", "gaps"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    corners = np.asarray(cube.corner_xyz)
    dist = np.full((len(WAYS), cube.n), 99.0, np.float32)
    twist = np.zeros((len(WAYS), cube.n), np.float32)
    stops = []
    for v, way in enumerate(WAYS):
        here, seen = ROOT, [ROOT]
        for k, bit in enumerate(way):
            there = here ^ bit
            pixels, along = cube.route(here, there)
            fresh = dist[v, pixels] > 90
            px, al = pixels[fresh], along[fresh]
            axis = (4, 2, 1).index(bit)
            side = [j for j in range(3) if j != axis]
            off = cube.xyz[px][:, side]
            strip = off - np.median(cube.xyz[pixels][:, side], axis=0)
            dist[v, px] = k + al
            twist[v, px] = np.arctan2(strip[:, 1], strip[:, 0])
            here = there
            seen.append(here)
        stops.append(seen)
    # How far a flame has to creep along the frame from the root's far corner
    far = np.abs(cube.xyz - corners[7 - ROOT]).sum(axis=1) / 2.6
    near = np.abs(cube.xyz - corners[ROOT]).sum(axis=1) / 2.6
    trail = np.full(cube.n, 99.0, np.float32)  # how far round the snake's way each light is
    for k, here in enumerate(LAIR):
        pixels, along = cube.route(here, LAIR[(k + 1) % 8])
        fresh = trail[pixels] > 90
        trail[pixels[fresh]] = k + along[fresh]
    return {"near": near.astype(np.float32), "trail": trail, "snake": 0.0, "hit": 99.0, "sway": 0.0, "stage": -1,
            "fall": (3.1 * (1 - at.up) + 0.35 * at.x).astype(np.float32), "hero": Hero("lead", 370, 950), "score": Score(), "at": at, "dist": dist, "twist": twist, "coil": twist - np.float32(9.425) * dist,
            "stops": stops, "far": far.astype(np.float32), "flies": Walkers(cube, 5),
            "lick": (0.10 * np.sin(9 * at.x + 5 * at.z) + 0.12 * at.lane).astype(np.float32),
            "grown": np.zeros(len(WAYS)), "leaf": [], "turn": 0.0, "burn": 0.0, "puff": 0.0, "slash": 9.0,
            "cut": 0, "count": 0, "bloom": np.zeros(8), "rise": 0.0, "eyes": 0.0, "pair": 0, "act": -1, "storms": 0, "held": False, "caught": 99.0}


def stem(st, v, grown, fat, turn):
    """One twining vine up to its growing tip, and how close each light is to that tip."""
    d = st["dist"][v]
    here = np.flatnonzero(d < grown)
    body = np.zeros(len(d), np.float32)
    body[here] = np.cos(st["coil"][v][here] + np.float32(turn % 6.2832)) > 1 - 2 * fat
    return body, np.clip(1 - np.abs(d - grown + 0.07) / 0.09, 0, 1)


def moonlight(f, st, act):
    """The scaffold in the moon: sheets and a shaft with hard sides. Returns the light and where two cross."""
    w, xyz = st["sway"], f.cube.xyz
    if act % 4 < 2:
        one = inside(slab(turned(xyz, 0.3 * w, 0.0, 0.95, (0, 0.5 * np.sin(0.7 * w), 0)), 0.15))
        return one, None
    if act % 8 < 4:
        lean = 0.75 + 0.2 * np.sin(0.8 * w)
        return inside(tube(turned(xyz, 0.45 * w, 0.0, lean, (0.75 * np.cos(w), 0, 0.75 * np.sin(w))), 0.42)), None
    one = inside(slab(turned(xyz, 0.5 * w, 0.0, 0.85), 0.17))
    two = inside(slab(turned(xyz, 1.9 - 0.4 * w, 0.0, -1.0), 0.17))
    return np.maximum(one, two), one * two


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["leaf"].clear()
        st["grown"][:] = 0
        st["bloom"][:] = 0
        st["act"], st["burn"], st["slash"] = -1, 0.0, 9.0
    held = f.pad["burn"].held
    alive = max(min(1.0, 3 * f.energy), 0.7 * held)
    storming = s.drops > 0 and (s.storm > 0.6 or s.drive > 0.5)  # loose until the next breakdown
    st["storms"] += s.drop
    fire = (storming and st["storms"] % 2 == 0) or f.pad["burn"].held
    scene = 0 if f.pad["burn"].held else s.scene % 4
    burst = s.drop or f.pad["burst"].pressed

    # --- growing ---------------------------------------------------------------
    act = s.opened // 32
    if act != st["act"]:  # a new shoot leaves the root, the one before it starts to fade
        st["act"] = act
        if not storming:
            st["grown"][act % 4] = 0.25
    if burst:
        st["grown"][:] = 0.35 if not fire else 3.0  # the second time the jungle is there already, to burn
        st["bloom"][:] = 0.0
        st["bloom"][ROOT if not fire else 7 - ROOT] = 1.0
        st["hit"] = 0.0
        st["burn"] = 1.5  # already well alight as it lands
    else:
        st["hit"] += beats
    if held and not st["held"]:  # the pad lands as a blaze, never as an ember
        st["burn"], st["caught"] = max(st["burn"], 1.5) if st["burn"] < 2.6 else 1.5, 0.0
    st["held"] = held
    st["caught"] += beats
    hit = st["hit"]
    if fire and hit < 4:  # the burst pad lights the whole blaze again, whichever fire is on
        scene = 0
    if storming and scene != st["stage"]:
        if fire and scene == 2:
            st["burn"] = 0.4  # it catches again, in the crown this time
        if fire:
            st["grown"][:] = 5.0
    st["stage"] = scene if storming else -1
    st["sway"] += beats * (0.05 + 0.12 * ear.thump)
    st["snake"] = (st["snake"] + beats * (0.06 + 0.55 * ear.thump)) % 8
    lunge = (0.25 + 2.2 * ear.thump) * f.knob["growth"]
    if storming:
        old = st["grown"].copy()
        st["grown"] += beats * (lunge * 0.4 + 2.2 * np.exp(-s.since / 0.7))
    else:
        old = st["grown"].copy()
        st["grown"][act % 4] += beats * lunge * 0.17 * (s.drive > 0.4)
    st["grown"] = np.minimum(st["grown"], 5.0)
    for v in range(4):
        for k in range(1, 6):
            if old[v] < k <= st["grown"][v]:
                st["bloom"][st["stops"][v][k]] = 1.0
    st["bloom"] *= np.exp(-beats / 2.5)
    st["turn"] += beats * (0.25 + 1.6 * ear.rumble * storming)
    st["rise"] += beats * 0.35

    # --- the steel it climbs on: joints only, one per beat ---------------------------
    if ear.beat:
        st["count"] += 1
    if not storming and s.drive > 0.4:
        joint = (st["count"] * 3) % 8
        rgb += c["steel"] * ((g.gaps[:, joint] < 0.13) * ear.thump * 0.9 * alive)[:, None]

    # the seed: the root's own lacing never quite goes out until the jungle is loose
    if not storming:
        rgb += c["vine"] * ((g.gaps[:, ROOT] < 0.14) * (0.22 + 0.5 * ear.thump) * min(1.0, 8 * f.energy))[:, None]

    # --- the vines ------------------------------------------------------------------------
    green = np.zeros(f.cube.n, np.float32)
    tips = np.zeros(f.cube.n, np.float32)
    fat = (0.24 + 0.16 * ear.rumble) * ((1.5 if scene >= 2 and not fire else 0.68) if storming else 1.0)  # thin beside big shapes, thick stumps
    for v in range(4):
        if storming:
            power = 1.0
            if scene == 1 and not fire:  # strangle: two vines at a time swap on the bar
                power = 0.5 * float((st["count"] // 4 + v) % 2 == 0)
            elif scene == 2 and not fire:
                power = 0.9  # but it only shows where the blade passes, see below
        else:
            age = (act - v) % 4
            power = (1.0, 0.30, 0.12, 0.0)[age] * (0.12 + 0.88 * s.drive)
        if power <= 0 or st["grown"][v] <= 0:
            continue
        body, tip = stem(st, v, st["grown"][v], fat, st["turn"] * (1 if v % 2 else -1))
        np.maximum(green, body * power, out=green)
        if st["grown"][v] < 4.95:
            np.maximum(tips, tip * power, out=tips)
    level = (0.5 + 0.5 * ear.thump + 0.4 * np.exp(-s.since / 3)) * alive * (1 - 0.55 * h.shine)

    # --- moonlight in the build: blue on bare steel, lime where it finds the vine ------------
    if not storming and act >= 2 and s.drive > 0.4:
        moon, cross = moonlight(f, st, act)
        bare = moon * (green < 0.1) * (0.7 + 0.3 * ear.thump) * alive * (1 - 0.35 * h.shine)
        rgb += np.minimum(1, 1.7 * c["steel"]) * bare[:, None]
        tips = np.maximum(tips, moon * (green >= 0.1))
        if cross is not None:
            rgb += c["lip"] * (cross * (0.4 + 0.6 * ear.thump) * alive)[:, None]

    # --- the machete: a slanted sheet that swings through on the snare and fells what's above -
    st["slash"] += beats
    if ear.snap and st["slash"] > 0.9:
        st["slash"], st["cut"] = 0.0, st["cut"] + 1
    if storming and not fire and scene >= 2 and st["slash"] < 1.25:
        blade = turned(f.cube.xyz, 1.57 * st["cut"], 0.0, 0.75 * (-1) ** st["cut"],
                       (0, 1.5 - 3.0 * min(1.0, st["slash"] * (0.85 if scene == 2 else 1.6)), 0))
        d = slab(blade, 0.0)
        green *= (d > 0.24) & (d < 0.75) if scene == 2 else d > 0.38
        rgb += c["leaf"] * (inside(d - 0.13) * max(0.0, 1 - 0.7 * st["slash"]) * alive)[:, None]
    elif storming and not fire and scene == 2:  # black undergrowth, only the root's own stems are left
        green *= st["near"] < 0.75
    if storming and not fire and scene == 3 and st["cut"]:
        # felled along the slant of the last cut, and it grows back up from there
        above = turned(f.cube.xyz, 1.57 * st["cut"], 0.0, 0.6 * (-1) ** st["cut"], (0, -0.5, 0))[:, 1]
        green *= above < 1.5 * max(0.0, st["slash"] - 0.5)
        rgb += c["leaf"] * ((np.abs(above - 1.5 * max(0.0, st["slash"] - 0.5)) < 0.07) * 0.8 * alive)[:, None]

    # --- fire: the lip creeps back to the root, char behind it ---------------------------------
    if fire and scene in (0, 2):
        st["burn"] += beats * ((0.02 + 0.15 * ear.thump) if scene == 0 else (0.04 + 0.25 * ear.thump))
        if st["burn"] > 3.5:  # burnt out. The root shoots again
            st["burn"], st["grown"][:] = (1.0 if held else 0.0), 0.0
        front = st["burn"] + st["lick"] + 0.05 * np.sin(5 * st["rise"] + 20 * g.lane) - st["far" if scene == 0 else "fall"]
        green *= front < 0
        tips *= front < 0
        hot = np.clip(1.25 - front / 0.9, 0, 1) * (front > 0)
        tongue = (np.sin(14 * g.up - 6.3 * st["rise"] * 2 + 9 * g.lane) > 0.1 - 0.9 * hot)
        glow = hot * tongue * (0.7 + 0.5 * ear.thump)
        landed = min(hit, st["caught"])
        if landed < 2:  # it lands as one solid blaze, white at the heart, and only then breaks up into flames
            blaze = (front > 0) * (1.0 - 0.25 * landed)
            glow = np.maximum(glow, blaze)
            rgb += c["lip"] * ((st["far"] < 0.75 - 0.35 * landed) * blaze * alive)[:, None]
        rgb += c["flame"] * (glow * alive)[:, None]
        rgb += c["lip"] * ((np.abs(front - 0.05) < 0.05) * 0.95 * alive)[:, None]
    elif fire and scene == 1:  # two fireballs roll through what's left, white where they meet
        w = 2.4 * st["sway"]
        spots = [(1.25 * np.cos(v), 1.1 * np.sin(k * w + k), 1.25 * np.sin(v)) for v, k in ((w, 0.7), (2.2 - 0.8 * w, 1.1))]
        one, two = (ball(f.cube.xyz - np.array(p, np.float32), 0.95 + 0.2 * ear.thump) for p in spots)
        either, both = np.minimum(one, two), np.maximum(one, two)
        green *= either > 0.12
        tips *= either > 0.12
        rgb += c["flame"] * (inside(either) * (0.65 + 0.35 * ear.thump) * alive)[:, None]
        rgb += c["lip"] * (np.maximum(inside(both), 0.8 * skin(either, 0.05)) * alive)[:, None]
    elif fire:  # the last fight: root and fire strike in turn from opposite corners
        green *= 0.45
        tips *= 0.0
        turn = s.since % 8
        for mine, start in (("near", 0), ("far", 4)):
            age = (turn - start) % 8
            if age < 3.6:
                reach = 1.0 + 0.45 * min(3, int(age))  # one more lunge on each beat
                claw = (st[mine] < reach) & (st[mine] > reach - 1.0)
                green *= ~claw
                rgb += c["leaf" if mine == "near" else "flame"] * (claw * (0.6 + 0.4 * ear.thump) * alive)[:, None]
                rgb += c["lip"] * ((np.abs(st[mine] - reach) < 0.05) * alive)[:, None]
    if fire:
        climb = (g.up * 1.2 - st["rise"] * (0.6 + 0.7 * g.lane) + 7 * g.lane) % 1.0
        burnt = front > 0.7 if scene in (0, 2) else green < 0.1
        rgb += c["coal"] * (burnt * (climb < 0.13) * (g.lane < 0.7) * alive)[:, None]

    # --- the snake: banded, heavy, in no hurry until the kick. It hides the vines it's on -------
    if storming and not fire and scene == 1:
        back = (st["snake"] - st["trail"]) % 8
        body = (st["trail"] < 90) & (back < 2.8)
        green *= ~body
        tips *= ~body
        band = ((back * 5.5) % 1 < 0.58) & (g.lane < 1.5 - 0.42 * back)  # thinner to the tail
        rgb += c["eye"] * (body * (band | (back < 0.22)) * (0.65 + 0.35 * ear.thump) * alive)[:, None]
        rgb += c["flower"] * ((body & (back < 0.07)) * alive)[:, None]

    rgb += c["vine"] * (green * level * (0.5 if fire else 1.0))[:, None]
    rgb += c["leaf"] * (tips * (0.35 + 0.65 * ear.thump) * alive * (1 - 0.4 * h.shine))[:, None]

    # --- the landing: a solid claw out of the root that leaps an edge a beat, then one great flower
    if not fire and hit < 3:
        leap = int(hit)
        claw = (st["near"] < 1.03 + leap) & (st["near"] > 1.03 * (leap > 0) + 0.97 * max(0, leap - 1))
        if leap:  # past the first edges it's torn into strands
            claw = claw & (g.lane < 0.8)
        rgb *= ~claw[:, None]
        rgb += (c["leaf"] if leap < 2 else c["vine"]) * (claw * (1 - 0.4 * (hit - leap)) * alive)[:, None]
    if not fire and storming and scene == 0 and hit >= 3:
        # two at a time on opposite corners, so every side of the cube has one; the first is over the root
        k, age = (ROOT ^ 2, 4, 6, 2)[int((hit - 3) // 8) % 4], (hit - 3) % 8
        if age < 7.8:
            petal = 1.3 * min(1.0, 0.5 + age * 1.1) * min(1.0, 0.35 + (7.8 - age) / 1.5)
            away = 2.6 * np.minimum(g.gaps[:, k], g.gaps[:, 7 - k])
            gap = away - petal * (0.88 + 0.12 * np.cos(12.6 * g.lane))
            rgb *= (gap > 0)[:, None]
            rgb += c["flower"] * (inside(gap) * (away > 0.3) * (0.75 + 0.25 * ear.thump) * alive)[:, None]
            rgb += c["eye"] * ((away < 0.24) * alive)[:, None]

    # --- flowers where a vine reaches a corner: a ring that opens ----------------------------
    if storming and not fire and hit < 3:
        for k in np.flatnonzero(st["bloom"] > 0.05):
            b = st["bloom"][k]
            ring = np.abs(g.gaps[:, k] - 0.30 * (1 - b)) < 0.05 + 0.03 * b
            rgb += c["flower"] * (ring * b**0.6 * alive)[:, None]

    # --- eyes in the undergrowth: a pair of dots, looking, blinking, somewhere else ---------
    watching = (storming and not fire and scene == 2) or (not storming and act % 4 == 3 and s.drive > 0.4)
    st["eyes"] += beats
    if st["eyes"] > 4:
        st["eyes"], st["pair"] = 0.0, (st["pair"] + 5) % 8
    if watching and (st["eyes"] < 3.4) and not 1.9 < st["eyes"] < 2.1:
        for k in (st["pair"], (st["pair"] + 3) % 8, (st["pair"] + 6) % 8)[: 3 if storming else 1]:
            for bit in (4, 1):  # one eye on each side of the corner, along the rails
                other = f.cube.corner_xyz[k ^ bit]
                spot = f.cube.corner_xyz[k] * 0.74 + other * 0.26
                rgb += c["eye"] * ((np.linalg.norm(f.cube.xyz - spot, axis=1) < (0.34 if storming else 0.21)) * alive)[:, None]

    # --- quiet: fireflies ---------------------------------------------------------------
    st["flies"].move(beats * 0.12)
    calm = (1 - s.drive) * (1 - s.storm)
    if calm > 0.05:
        glow = st["flies"].light(0.16) * (0.5 + 0.5 * np.sin(st["rise"] * 4 + np.arange(5) * 1.9))
        rgb += c["eye"] * (glow.max(axis=1) * calm * 0.8)[:, None]
        rgb += c["moss"] * ((g.gaps[:, ROOT] < 0.22) * calm)[:, None]
    rgb *= max(s.light, 0.8 * (held or hit < 2))  # a pad still shows in the dark before a drop

    # --- the hero: a leaf for each note ---------------------------------------------------
    if h.note:
        ways = [v for v in range(4) if st["grown"][v] > 0.3] or [0]
        v = ways[st["count"] % len(ways)]
        reach = max(0.5, st["grown"][v]) if s.drive > 0.4 else 0.9  # by the root in a breakdown
        spot = 0.15 + (reach - 0.2) * float(np.clip(h.pitch, 0, 1))
        st["leaf"] = st["leaf"][-3:] + [[v, spot, 0.0, 1.0]]
    for i, leaf in enumerate(st["leaf"]):
        leaf[2] += beats
        newest = i == len(st["leaf"]) - 1
        if not (newest and h.on):
            leaf[3] *= np.exp(-beats / 0.8)
        if leaf[3] < 0.04:
            continue
        v, spot, age, bright = leaf
        size = 0.38 * min(1.0, 0.35 + age * 4) * (0.5 + 0.5 * bright)
        near = np.flatnonzero(np.abs(st["dist"][v] - spot) < size)
        u = (st["dist"][v][near] - spot) / size
        # pointed at both ends: wide across the truss in the middle, one strip at the tips
        blade = np.cos(st["twist"][v][near] - 0.8) > 2.2 * np.abs(u) - 1.2
        vein = np.clip(1.2 - np.abs(u), 0, 1)
        tone = c["vine"] + (c["leaf"] - c["vine"]) * min(1.0, bright * 1.3)
        lit = blade * vein * bright * s.hero_light * f.knob["leaves"]
        rgb[near] = rgb[near] * (1 - 0.8 * blade * min(1.0, bright))[:, None] + tone * (1.25 * lit)[:, None]
