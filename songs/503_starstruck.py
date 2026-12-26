"""A pavement of fame. The floor is pink terrazzo, and at each phrase a five-pointed brass star falls flat
from the roof, down the four posts, and sets into it with a ring of dust that climbs the frame. Each sung
note polishes one of the star's five points white, skipping round the way a star is drawn by hand.

At the drop the stars come out of the ground: flat plates shoot up the posts while the great one tips upright
and spins on its point, a solid of brass lit only where the frame cuts it. Snares are press cameras, one
corner at a time and always on the far side of it. Every eight bars it does another turn: spinning, cartwheeling, two
stars crossed, a climbing stack. Each drop starts the routine on a different turn. In the breakdown a single
hollow star hangs in the air and the dust glitters.
"""
import numpy as np

from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Starstruck", "artist": "Calyx & TeeBee", "bpm": 172.0, "seconds": 297}
SWATCHES = {"terrazzo": "#ff4f86", "brass": "#ff9d1c", "deep": "#c24a00", "polish": "#fff3cf", "press": "#dfeaff"}
KNOBS = {"spin": Knob(1.0, 0.2, 2.0), "press": Knob(0.9, 0.0, 1.2)}
FIFTH = 2 * np.pi / 5


def star(u, v, outer, inner):
    """Metres to a flat star with a point along u, and which of its five points each light belongs to."""
    a = np.arctan2(v, u) + FIFTH / 2
    arm = np.floor(a / FIFTH)
    a = np.abs(a - arm * FIFTH - FIFTH / 2)
    r = np.hypot(u, v)
    ex, ey = inner * np.cos(FIFTH / 2) - outer, inner * np.sin(FIFTH / 2)
    d = ((r * np.cos(a) - outer) * ey - r * np.sin(a) * ex) / np.hypot(ex, ey)
    return d, arm.astype(int) % 5


def hard(d, soft=0.03):
    return np.clip(0.5 - d / (2 * soft), 0, 1)


def add(rgb, tone, much):
    """Add a colour, touching only the lights that get any."""
    lit = np.flatnonzero(much > 0.004)
    rgb[lit] += np.asarray(tone, np.float32) * much[lit, None].astype(np.float32)


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    chips = cube.rng.random(cube.n // 3 + 1).astype(np.float32)[np.arange(cube.n) // 3]
    floor = np.clip((-0.98 - y) / 0.04, 0, 1) * ~at.post
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": at, "x": x, "y": y, "z": z,
            "floor": floor, "chips": np.where(chips > 0.62, (chips - 0.62) * 2.6, 0.0),
            "corner_gap": [np.linalg.norm(cube.xyz - c, axis=1) for c in cube.corner_xyz],
            "corner_xyz": np.asarray(cube.corner_xyz), "rng": cube.rng,
            "set": [], "falling": None, "dust": 99.0, "phrase": -1, "arm": 0, "glow": np.zeros(5),
            "yaw": 0.4, "roll": 0.0, "press": [], "float": 0.0, "alive": 0.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y = s.ear, st["y"]
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    if f.discontinuity:
        st["set"], st["falling"], st["press"], st["phrase"], st["dust"] = [], None, [], -1, 99.0
    alive = st["alive"] = min(1.0, 3 * f.energy)
    storm = s.storm if s.drops else s.storm * 0.4
    ground = 1 - storm

    # The voice polishes one point at a time, every second one round
    st["glow"] *= np.exp(-beats / 0.9)
    if h.note:
        st["arm"] = (st["arm"] + 2) % 5
        st["glow"][st["arm"]] = 1.0
    st["glow"][st["arm"]] = max(st["glow"][st["arm"]], 0.8 * h.shine)
    glow = st["glow"]

    # A new star lets go of the roof at each phrase, and is worn into the pavement by the next
    phrase = ear.beats // 16
    if phrase != st["phrase"] and alive > 0.25:
        st["phrase"] = phrase
        if storm < 0.5:
            turn = st["rng"].random() * FIFTH
            d, arm = star(st["x"] * np.cos(turn) + st["z"] * np.sin(turn), st["z"] * np.cos(turn) - st["x"] * np.sin(turn), 2.5, 0.85)
            st["falling"] = [0.0, hard(d), arm]
    st["dust"] += beats

    # --- the pavement ---
    if ground > 0.02:
        chips = st["floor"] * st["chips"]
        add(rgb, c["terrazzo"], chips * ground * alive * (0.34 + 0.30 * ear.thump))
        for i, (face, arm) in enumerate(st["set"]):
            newest = i == len(st["set"]) - 1
            face = face * st["floor"] * ground * alive
            if not newest:
                add(rgb, c["deep"], face * 0.28)
                continue
            rgb *= (1 - face)[:, None]
            add(rgb, c["brass"], face * (0.50 + 0.25 * ear.thump))
    fall = st["falling"]
    if fall:
        fall[0] += beats / 2.5
        here = 1.35 - 2.65 * min(1.0, fall[0]) ** 2
        plate = hard(np.abs(y - here) - 0.07)
        trail = np.clip(1 - (y - here) / 0.7, 0, 1) * (y > here)
        add(rgb, c["polish"], plate * (0.45 + 0.55 * fall[1]) * alive)
        add(rgb, c["deep"], trail**2 * st["at"].post * 0.6 * alive)
        if fall[0] >= 1:
            st["set"] = st["set"][-2:] + [fall[1:]]
            st["falling"], st["dust"] = None, 0.0
    age = st["dust"]
    if age < 6 and s.since > 6:
        top = -1.3 + 1.7 * (1 - np.exp(-age / 1.1))
        ring = np.clip(1 - np.abs(y - top) / (0.10 + 0.05 * age), 0, 1) * (st["at"].grain > 0.35 + 0.08 * age)
        add(rgb, (c["terrazzo"] * 0.6 + c["polish"] * 0.4), ring * np.exp(-age / 2.2) * alive)

    # --- the breakdown: one hollow star hanging in the air ---
    calm = (1 - s.drive) * (s.drops > 0) * alive * np.clip(s.calm / 6, 0, 1)
    if calm > 0.02:
        st["float"] += way * beats * 0.035
        w = st["float"]
        p = turned(f.cube.xyz, yaw=2.2 * w, pitch=1.0 + 0.35 * np.sin(2.7 * w), at=(0, 0.25 * np.sin(5 * w), 0))
        d, arm = star(p[:, 1], p[:, 0], 2.7, 1.1)
        rim = hard(np.maximum(np.abs(d) - 0.05, np.abs(p[:, 2]) - 0.40))
        inner = hard(np.maximum(d, np.abs(p[:, 2]) - 0.40))
        add(rgb, c["terrazzo"], inner * 0.22 * calm)
        add(rgb, c["brass"], rim * 0.8 * calm)
        add(rgb, c["polish"], inner * glow[arm] * calm * s.hero_light)
        glint = (st["at"].grain > 0.97) * np.square(np.sin(0.4 * f.t / s.span * (0.4 + st["at"].lane) + 80 * st["at"].grain))
        add(rgb, c["terrazzo"], glint * 0.8 * calm)

    # The pavement's hero: the polished point, and its light thrown up the frame beside it
    rgb *= (1 - 0.35 * h.shine * ground) * s.light
    if ground > 0.02 and st["set"]:
        face, arm = st["set"][-1]
        shine = face * glow[arm] * alive * ground * s.hero_light
        reach = np.clip(1 - (y + 1.3) / (0.35 + 0.9 * h.level), 0, 1)
        add(rgb, c["polish"], shine * np.maximum(st["floor"], 0.75 * reach) * 1.1)

    # --- the drop ---
    if storm > 0.05 and s.drops:
        act = (s.scene + s.drops - 1) % 4 if s.since < 900 else 0
        pump = 0.7 + 0.3 * ear.thump
        st["yaw"] += way * beats * k["spin"] * (0.42 + 0.35 * ear.thump)
        st["roll"] += way * beats * k["spin"] * (0.16 + 0.20 * ear.thump)
        rise = np.clip(s.since / 3, 0, 1)
        rise = rise * rise * (3 - 2 * rise)
        lift = (0, 1.45 * (rise - 1), 0)
        solids = []
        if act == 0 or rise < 1:  # tips up out of the ground and spins on its point
            p = turned(f.cube.xyz, yaw=st["yaw"], pitch=(1 - rise) * np.pi / 2, at=lift)
            solids.append((p, 3.1, 1.45, 0.50 + 0.10 * ear.thump, 0))
        elif act == 1:  # a cartwheel, right through from front to back
            p = turned(f.cube.xyz, yaw=0.25 * np.sin(0.3 * st["yaw"]), roll=st["roll"] * 1.3)
            solids.append((p, 2.35, 0.80, 9.0, 0))
        elif act == 2:  # two crossed, turning against each other
            for sign in (1, -1):
                p = turned(f.cube.xyz, yaw=sign * 0.6 * st["yaw"] + 0.8 * sign, roll=sign * 0.35 * st["roll"])
                solids.append((p, 3.0, 1.35, 0.30 + 0.08 * ear.thump, 1 + sign))
        # What they left behind: rubble in the floor, jumping on the kick
        add(rgb, c["terrazzo"], st["floor"] * st["chips"] * storm * alive * (0.35 + 0.65 * ear.thump))
        for p, outer, inner, thick, shift in solids:
            d, arm = star(p[:, 1], p[:, 0], outer, inner)
            solid = np.maximum(d, np.abs(p[:, 2]) - thick)
            body, rim = hard(solid), hard(np.abs(solid + 0.05) - 0.05)
            hot = glow[(arm + shift) % 5] * s.hero_light
            rgb *= (1 - body)[:, None]
            add(rgb, c["brass"], body * storm * alive * pump * (0.55 + 0.45 * rim))
            add(rgb, c["polish"], body * hot * storm * alive)
        if act == 3 or s.since < 5:  # plates going up the posts, each one turned a little from the last
            for i in range(3):
                climb = s.since / 2 - 0.35 * i if s.since < 5 else (st["roll"] * 0.8 + i / 3) % 1
                if not 0 <= climb <= 1:
                    continue
                near = np.flatnonzero(np.abs(y - (-1.4 + 2.8 * climb)) < 0.13)
                spin = st["yaw"] * 0.5 + i * 0.42
                px, pz = st["x"][near], st["z"][near]
                d, arm = star(px * np.cos(spin) + pz * np.sin(spin), pz * np.cos(spin) - px * np.sin(spin), 3.6, 1.45)
                body = (0.18 + 0.82 * hard(d)) * storm * alive
                hot = glow[(arm + i) % 5] * s.hero_light
                rgb[near] += c["brass"] * (body * pump)[:, None] + c["polish"] * (body * hot)[:, None]

        # The press: one camera, from the side the star has its back to
        if ear.snap and (not st["press"] or st["press"][-1][0] > 1.2):
            away = st["corner_xyz"][:, 0] * np.sin(st["yaw"]) + st["corner_xyz"][:, 2] * np.cos(st["yaw"])
            pick = np.argsort(away)[: 4]
            st["press"] = st["press"][-1:] + [[0.0, int(pick[st["rng"].integers(4)])]]
    for shot in st["press"]:
        shot[0] += beats
        bulb = hard(st["corner_gap"][shot[1]] - 0.42, 0.06) * np.exp(-shot[0] / 0.35)
        add(rgb, c["press"], bulb * k["press"] * storm * alive * s.light)
    if s.since < 1.5:  # the pavement splits where they left it
        add(rgb, c["terrazzo"], st["floor"] * np.exp(-s.since / 0.5) * alive)
