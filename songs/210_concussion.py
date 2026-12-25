"""A knock on the head. Everything here is one white thing seen double: a red copy and a cyan copy of the
same solid, and only where the two line up does the frame turn white again.

Seeing double: the snare snaps the copies into one, then they swing apart, wobble and hang there. The
growling bass is the hero. It throws the pair to a new angle and its openness decides how badly they split.
Intro: a white spark in a corner splits into a red dot and a cyan dot that take different ways round the
frame and meet again as one in the far corner, on the beat. Later a faint sheet, seen double, leans in.
Breakdown: cartoon stars circle the top of the cube, now and then one slides down a post, while a violet
horizon reels. Before the drop the stars bunch up into one and go out.
Drop: the blow. A hard white shell bursts from ONE corner and leaves the doubled solids behind it: sheets,
then two beams of sight, then a bitten corner. The second drop is hit from both ends, the copies
roll against each other and the stars stay on, circling through it.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, cone, inside, slab, turned

API = 1
SONG = {"title": "Concussion (Mefjus Remix)", "artist": "Noisia", "bpm": 172, "seconds": 226}
SWATCHES = {"left": "#ff1420", "right": "#00b4ff", "one": "#fff4e6", "star": "#ffc400", "bruise": "#4a10c8"}
KNOBS = {"double": Knob(1.0, 0.2, 1.8), "stars": Knob(1.0, 0, 1.5)}
PADS = {"knock": Pad("fire", "one"), "stars": Pad("hold", "star")}
# Ways to lean: yaw, pitch. Every one cuts the frame in a different closed outline.
LEANS = ((0.8, 0.95), (2.4, 0.6), (0.0, 1.57), (3.9, 0.95), (1.57, 0.8), (5.5, 0.65), (1.57, 1.57), (0.4, 0.35))


def setup(cube):
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "knock": 9.0, "from": 0, "snap": 9.0,
            "lean": 0, "stay": 9.0, "face": np.array(LEANS[0]), "jolt": 0.0, "split": 0.5, "spin": 0.0,
            "trip": 9.0, "home": 0, "ways": ((4, 2, 1), (1, 2, 4)), "burst": 0.0, "roll": 0.0, "loud": 0.0}


def star_light(g, spin, bunch, slip):
    """Five stars on the top square. ``bunch`` pulls them into one, ``slip`` slides one down its post."""
    out = np.zeros(g.n, np.float32)
    for i in range(5):
        where = spin + i / 5 * (1 - bunch)
        gap = np.abs((g.around - where + 0.5) % 1.0 - 0.5)
        out = np.maximum(out, np.clip(1.6 - gap / 0.017, 0, 1) * (g.up > 0.9))
    if slip < 1:
        down = np.clip(1.6 - np.abs(g.up - (1 - slip)) / 0.035, 0, 1)
        out = np.maximum(out, down * g.post * (g.quarter == int(spin) % 4))
    return out


def render(f, rgb):
    st, c, cube = f.state, f.colour, f.cube
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, cube.xyz
    way = 0 if f.freeze else -1 if f.reverse else 1
    db = f.dt / s.span
    if f.discontinuity:
        st.update(knock=9.0, trip=9.0, snap=9.0, burst=0.0, loud=0.0)
    alive = min(1.0, 3 * f.energy)
    for name in ("knock", "snap", "stay", "trip"):
        st[name] += db
    st["jolt"] *= np.exp(-db / 0.25)
    st["burst"] *= np.exp(-db / 0.5)
    second = s.drops >= 2

    if s.drop or f.pad["knock"].pressed:
        st["knock"], st["snap"] = 0.0, 0.0
        st["from"] = (st["from"] + 3) % 8
    if ear.snap and st["snap"] > 0.9:
        st["snap"] = 0.0
    if ear.kick:
        st["jolt"] = 1.0
    if h.note and st["stay"] > 1.9:  # the growl throws the picture somewhere new
        st["lean"], st["stay"] = (st["lean"] + 1) % len(LEANS), 0.0
    st["face"] = st["face"] + (np.array(LEANS[st["lean"]]) - st["face"]) * (1 - np.exp(-db / 0.12))

    # One, then two: together at the snare, swinging out past the mark and settling
    t = max(0.0, st["snap"] - 0.3)
    swing = 1 - np.exp(-t / 0.7) * np.cos(np.pi * t / 0.75)
    st["split"] += (0.45 + 0.55 * h.pitch - st["split"]) * (1 - np.exp(-db / 0.3))
    apart = swing * st["split"] * f.knob["double"]
    calm = float(np.clip((0.55 - s.drive) / 0.3, 0, 1)) * min(1.0, s.calm / 4)
    # This one's kicks are sparse. A loud chorus is still the drop when they leave a hole.
    loud = bool(s.drops and f.track and f.track.phrase and f.track.phrase.kind == "chorus" and f.energy > 0.4)
    st["loud"] += (loud - st["loud"]) * (1 - np.exp(-db / 1.0))
    storm = max(s.storm, st["loud"])
    calm *= 1 - storm
    verse = (1 - calm) * (1 - storm)

    # --- the verse: one spark, two ways round, one again ---
    if ear.beat and s.drive > 0.15 and st["trip"] > 3.6:
        st["home"] ^= 7 if st["trip"] < 6 else 0
        st["trip"], st["burst"] = 0.0, 1.0
        a = cube.rng.permutation(3)
        st["ways"] = tuple(int((4, 2, 1)[i]) for i in a), tuple(int((4, 2, 1)[i]) for i in a[::-1])
    if verse > 0.01:
        far = min(3.0, st["trip"] * 0.75)
        for path, name in zip(st["ways"], ("left", "right")):
            at = st["home"]
            for leg, turn in enumerate(path):
                idx, along = cube.route(at, at ^ turn)
                back = far - leg - along
                line = np.clip(back * 14 + 1, 0, 1) * np.clip((0.5 - back) * 6, 0, 1)
                rgb[idx] += c[name] * (line * verse * alive * 1.1)[:, None]
                at ^= turn
        blow = np.clip(1.5 - g.gaps[:, st["home"]] / 0.17, 0, 1) * st["burst"]
        rgb += c["one"] * (blow * verse * alive)[:, None]

    # --- the doubled solid: thin and leaning in the verse, heavy in the drop ---
    st["roll"] += way * db * (0.10 if second else 0.03)
    yaw, pitch = st["face"]
    acts = min(1.0, s.opened // 32 / 2)
    body = max(storm * (0.45 + 0.55 * h.level), verse * acts * 0.6 * (0.15 + 0.85 * h.level)) * alive
    body *= float(np.clip((st["knock"] - 0.5) * 3, 0, 1))
    if body > 0.01:
        scene = (s.scene + second) % 4 if storm > 0.4 else 0
        shove = 0.22 * st["jolt"] * storm
        for sign, name in ((-1, "left"), (1, "right")):
            off = sign * apart
            if scene in (0, 2):  # a thick sheet, crossed like scissors
                p = turned(xyz, yaw + st["roll"], pitch + 0.42 * off, sign * st["roll"] * second)
                d = slab(p, 0.09 + 0.20 * storm + 0.05 * scene)
                d = np.abs(d) - 0.05 if scene == 2 else d  # later it's hollow: two outlines each
                p_y = p[:, 1]
                d = d - shove * 0.3 * (p_y > 0)
            elif scene == 1:  # looking for something: two beams of sight, one to each side of it
                p = turned(xyz, yaw + st["roll"] + 0.5 * off, pitch + 0.3 * off)
                d = np.minimum(cone(p, 0.85), cone(-p, 0.85)) - shove * 0.4
            else:  # the sore spot: a ball that won't stay on its corner
                spot = cube.corner_xyz[st["lean"]]
                slide = np.roll(np.sign(spot), 1) * np.array([1, -1, 0]) * 0.55 * off
                d = np.minimum(ball(xyz - spot * 0.85 - slide, 1.05 + shove), ball(xyz + spot * 0.85 - slide, 0.75))
            lit = inside(d, 0.02)
            rgb += c[name] * (lit * body)[:, None]

    # --- stars, and a horizon that won't keep still ---
    st["spin"] = st["spin"] + way * db * (0.07 + 0.10 * storm)
    # Bunch up and go out just before the blow
    bunch = float(np.clip((14 - s.togo) / 12, 0, 1)) if calm > 0.3 else 0.0
    show = max(calm, 0.9 * storm * second, 0.7 * verse * (s.drops > 0), float(f.pad["stars"].held)) * f.knob["stars"]
    if calm > 0.01:
        reel = turned(xyz, 0.5 * st["spin"] * 6.283, 0.55 * np.sin(st["spin"] * 5), 0.4 * np.sin(st["spin"] * 3.1))
        for sign, name in ((-1, "left"), (1, "right")):
            d = slab(reel - np.array([0, sign * 0.13 * (1 - bunch), 0], np.float32), 0.10)
            rgb += (0.75 * c["bruise"] + 0.25 * c[name]) * (inside(d) * calm * alive * 0.5)[:, None]

    hush = float(np.clip((s.togo - 0.8) / 2, 0, 1))  # the held breath before the fist lands
    rgb *= s.light * hush

    # --- the blow: a hard shell from one corner, the second time from both ends ---
    if st["knock"] < 2.2:
        k = st["knock"]
        gap = g.gaps[:, st["from"]]
        if second:
            gap = np.minimum(gap, g.gaps[:, st["from"] ^ 7])
        front = 0.10 + k * 1.05
        shell = np.clip((front - gap) * 25, 0, 1) * np.clip((gap - front + 0.26) * 25, 0, 1)
        fade = min(1.0, (2.2 - k) * 1.5)
        rgb *= (gap < front)[:, None]
        rgb += c["one"] * (shell * fade)[:, None]
        for lag, name in ((0.32, "left"), (0.52, "right")):  # and it's seen twice as well
            ring = np.abs(gap - front + lag) < 0.07
            rgb += c[name] * (ring * fade)[:, None]

    if show > 0.01:
        slip = st["spin"] * 3 % 2.0
        slip = slip if calm > 0.3 and bunch == 0 else 9.0
        stars = star_light(g, st["spin"], bunch, slip) * show * alive * s.hero_light * min(1.0, 2 * hush)
        rgb *= (1 - 0.9 * np.minimum(stars, 1))[:, None]
        rgb += c["star"] * (stars * (0.8 + 0.2 * h.level))[:, None]
    f.light("knock", c["one"], 0.2 + 0.8 * bunch)
