"""A seed falls from a star, is buried, and comes up as a star. In the intro one thin silver wing spins down
the front of the frame, and every stab of the synth snaps it on by a fifth of a turn, so it keeps pointing
where the star's five arms will be. The kick is a ring of dust thrown off the seed. In the breakdown it's
buried: only the floor rail beats, violet, while white roots feel their way along the floor and up the posts,
further on each note. The drop pushes a five-pointed star up through the floor until its points burst out of
the frame, and the two green halves of the pod split off to either side. The star steps round on the beat and
swells on the snare. Later it's hollow, star inside star bursting outward, and the second time a small white
star turns against it with seeds thrown off its tips.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Starseed", "artist": "Wolfgang Gartner", "bpm": 125, "seconds": 220}
SWATCHES = {"silver": "#cfdcff", "star": "#10c8ff", "core": "#e8fbff", "pod": "#7dff10", "earth": "#5a10e0"}
FIFTH = TAU / 5


def star(angle, points=1.0, waist=0.42):
    """How far out the edge of a five-pointed star is, in each direction. One point is straight up at angle 0."""
    a = np.abs((angle + FIFTH / 2) % FIFTH - FIFTH / 2)      # 0 on a point, FIFTH/2 in a notch
    px, py = points, 0.0
    qx, qy = waist * np.cos(FIFTH / 2), waist * np.sin(FIFTH / 2)
    cross = px * qy - py * qx
    return cross / (np.cos(a) * (qy - py) + np.sin(a) * (px - qx))


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    root = np.where(y < -0.84, np.abs(x), 1 + (y + 1) / 2 * 1.6)
    root = np.where(y > 0.86, 2.6 + (1 - np.abs(x)), root) + 0.35 * (1 - z) / 2
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": at, "root": root,
            "front": np.where(z > 0.8, 1.0, 0.6).astype(np.float32), "kinks": cube.rng.random((64, 2)),
            "aim": 0, "angle": 0.0, "swing": 0.0, "fall": 0.0, "dust": [], "sprout": 0.0,
            "turn": 0, "spun": 0.0, "vel": 0.0, "burst": 0.0, "seeds": [], "size": 1.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    beats = min(1.0, f.dt / s.span)
    if f.discontinuity:
        st["dust"], st["seeds"], st["fall"], st["sprout"] = [], [], 0.0, 0.0
    x, y, z, front = g.x, g.y, g.z, st["front"]
    drive, storm = s.drive, float(np.clip((s.storm - 0.6) / 0.35, 0, 1))
    buried = min(1.0, max(0.0, s.calm - 2) / 4) if s.calm > 2 and (s.drops or s.opened > 24) else 0.0
    alive = min(1.0, 4 * f.energy)
    st["fall"] = (st["fall"] + beats / 32) if not buried else 0.0

    # === the falling seed: one wing, seen face on
    wing = (1 - storm) * (1 - buried)
    if h.note:
        st["aim"] += 1
        st["burst"] = 1.0
    st["burst"] *= np.exp(-beats / 0.5)
    if s.ear.beat and drive > 0.4 and h.since > 1.2 * s.span:
        st["aim"] += 1
    st["swing"] += ((st["aim"] * FIFTH - st["angle"]) * 60 - st["swing"] * 9) * beats
    st["swing"] = float(np.clip(st["swing"], -25, 25))
    st["angle"] += st["swing"] * beats
    if wing > 0.02:
        fall = st["fall"] % 1.0
        sway = 0.3 * np.sin(TAU * fall * 3)
        height = 0.75 - 1.5 * fall
        dx, dy = x - sway, y - height
        away = np.hypot(dx, dy)
        lean = (st["angle"] - np.arctan2(dx, dy) - 0.25 * (1 - z)) % TAU     # how long ago the wing was here
        blade = (lean < 0.42) | (lean > TAU - 0.06)
        trail = np.clip(1 - lean / 1.7, 0, 1) ** 1.5
        ribs = np.sin(lean * 26) > -0.2                                       # veins in the wing
        power = 0.55 + 0.12 * drive
        rgb += c["silver"] * ((blade * power * (0.65 + 0.35 * h.level) + (~blade & ribs) * trail * 0.42) * front * wing)[:, None]
        stub = np.abs((lean + 0.6) % TAU - np.pi) < 0.20                      # the heavy end, opposite
        rgb += c["star"] * (stub * front * wing * (0.4 + 0.4 * st["burst"]))[:, None]
        if s.ear.beat:
            st["dust"].append([0.0, sway, height])
        st["dust"] = [[r + beats * 1.9, a, b] for r, a, b in st["dust"] if r < 2.6]
        for r, a, b in st["dust"]:
            ring = np.abs(np.hypot(x - a, y - b) - r) < 0.13
            rgb += c["earth"] * (ring * front * (max(0, 1 - r / 2.8) * wing * (0.35 + 0.65 * drive)))[:, None]

    # === under the ground
    if buried > 0.01:
        beat = max(s.ear.thump, 0.25 + 0.25 * np.cos(TAU * min(1.0, f.audio.beat)))
        mound = y < -0.8 + 0.22 * beat
        wide = np.abs(x) < 0.35 + 0.65 * beat
        rgb += c["earth"] * (mound * (0.28 + 0.6 * beat * wide) * front * buried)[:, None]
        st["sprout"] = min(2.9, st["sprout"] + beats * 0.02 + 0.045 * h.note)
        reach = st["sprout"] * np.where(x > 0, 1.0, 0.8)
        kink = 0.5 + 0.5 * np.sin(17 * st["root"] + 5 * np.sin(7 * st["root"]) + 9 * g.quarter)
        hair = (st["root"] < reach) & (np.abs((g.grain * 0.5 + 0.5 * kink) - 0.5) < 0.30)
        tip = np.clip(1 - np.abs(st["root"] - reach) / 0.13, 0, 1)
        pale = hair * (0.22 + 0.35 * h.level) + tip * (0.7 + 0.3 * h.level)
        rgb += c["core"] * (pale * front * buried * max(s.hero_light, 0.15))[:, None]
    else:
        st["sprout"] = max(0.0, st["sprout"] - beats * 0.2)
    rgb *= s.light

    # === the star
    if s.drop:
        st["seeds"] = []
        st["turn"], st["spun"], st["vel"] = 0, 0.0, 0.0
    if storm > 0.03:
        if s.ear.beat:
            st["turn"] += 1
        if s.ear.snap:
            st["size"] = 1.3
        st["size"] += (1 - st["size"]) * (1 - np.exp(-beats / 0.4))
        act = int(s.scene) % 3 if s.since < 900 else 0
        way = 1 if act != 2 else -1
        st["vel"] += ((way * st["turn"] * FIFTH / 2 - st["spun"]) * 70 - st["vel"] * 10) * beats
        st["vel"] = float(np.clip(st["vel"], -20, 20))
        st["spun"] += st["vel"] * beats
        t = min(1.0, s.since / 1.0)
        rise = -2.3 * (1 - t) ** 2 + 0.25 * np.sin(np.pi * t) * (t < 1)
        dx, dy = x, y - rise
        angle = np.arctan2(dx, dy)
        away = np.hypot(dx, dy)
        edge = star(angle - st["spun"] - 0.28 * (1 - z))
        q = away / edge                                                      # 1 on the skin of a star of size 1
        big = 1.6 * st["size"] * (1 + 0.08 * h.level) * (0.4 + 0.6 * t)
        if act == 1:                                                         # star inside star, bursting out
            band = (q / 1.05 - 1.0 * (s.since % 64)) % 1.0
            body, rim = band < 0.36, band < 0.12
        else:
            body = q < big
            rim = body & (q > big - 0.3)
            body = rim | (body & (z > -0.75))               # only its skin at the back
        rgb += c["star"] * (body * front * storm * (0.62 + 0.38 * h.level))[:, None]
        rgb += (c["core"] - c["star"]) * (rim * front * storm)[:, None]
        if s.drops > 1:                                                      # the child, turning the other way
            small = star(angle + 1.3 * st["spun"] + 0.3)
            child = (away / small < 1.62 + 0.25 * s.ear.thump) & (z > 0.5)
            rgb[child] = c["core"] * storm
            if s.ear.snap:
                st["seeds"].append([0.0, st["spun"]])
            st["seeds"] = [[p + beats * 1.4, a] for p, a in st["seeds"][-4:] if p < 1.3]
            for p, a in st["seeds"]:                                         # flung back along the side rails
                fleck = (np.abs((1 - z) / 2 - p) < 0.09) & (np.cos(5 * (angle - a)) > -0.6)
                rgb[fleck] = c["silver"] * storm
        # the pod: two green halves that start shut in the middle and are forced to the sides
        since = s.since % 32
        apart = min(1.0, since / 2.5) ** 0.7
        shell = np.abs(np.abs(x) - apart * 1.02 + 0.10 * (1 - y * y)) < (0.36 - 0.18 * apart)
        shell &= z > -0.5
        shell &= np.abs(y) < 1.3 - 0.75 * apart if since > 2.5 else True
        flap = 1.0 if since < 4 else 0.35 + 0.65 * s.ear.thump
        rgb += (c["pod"] - 0.7 * rgb) * (shell * front * storm * flap)[:, None]
        rgb *= 1 if s.togo > 8 else 0.7
    rgb *= alive
