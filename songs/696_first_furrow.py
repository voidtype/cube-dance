"""A plough opening new ground. One bright blade crosses the cube from side to side, and everything behind it
is turned over: slanted furrows of dark umber with wet copper undersides, leaning the way the blade went.
Before the drums it's one pass over the floor. With them it swings back and forth like the groove, a bar
each way, and every horn and organ stab throws up a clod where the blade is. At the drop the furrows
break off the floor and roll up the front posts and over the top, and green shoots stand up along every
ridge, taller with each bar and nodding on the snare. After the last breakdown the field has ripened and
the shoots come up gold at the tips.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "To A New Earth - Gramatik Remix", "artist": "Kill Paris/Gramatik", "bpm": 111.95, "seconds": 370}
SWATCHES = {"umber": "#4a1c08", "copper": "#ff6a2a", "blade": "#e6f4ff", "shoot": "#38ff2a", "leaf": "#0c8a34", "straw": "#ffd040"}
RIDGE = 0.52        # from one ridge to the next
CLODS = 6


def hard(d, soft=0.04):
    """1 where d is below zero, with a hard side."""
    return np.clip(0.5 - d / soft, 0, 1)


def smooth(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    near = np.where(z > 0.7, 1.0, 0.08 + 0.20 * (z + 1) / 1.7).astype(np.float32)
    # The way a furrow rolls: out from the middle of the floor, up a post, in along the top. 0 to 4
    out, low, high = np.abs(x), y < -0.7, y > 0.7
    roll = np.where(low, out, np.where(high, 4 - out, 2 + y)).astype(np.float32)
    depth = np.where(low, -0.7 - y, np.where(high, y - 0.7, out - 0.7)) / 0.3      # 0 inside the truss, 1 on its outer side
    return {"hero": Hero("stab", 320, 1600), "score": Score(), "x": x, "y": y, "z": z, "near": near, "roll": roll,
            "depth": np.clip(depth, 0, 1).astype(np.float32), "blade_y": np.where(low, 1.0, 0.0).astype(np.float32),
            "fore": np.flatnonzero(z > 0.3), "blade": -1.2, "way": 1.0, "lean": np.zeros(cube.n, np.float32), "wet": np.zeros(cube.n, np.float32),
            "march": 0.0, "grown": 0.0, "nod": 0.0, "kick": 0.0, "bite": 0.0, "stab": 0.0, "up": 0.0,
            "clods": np.full((CLODS, 4), 9.0), "next": 0, "phase": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["lean"][:] = 0
        st["wet"][:] = 0
        st["clods"][:] = 9
        st.update(phase=0.0, grown=0.0)
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    full = float(np.clip((max(s.storm, s.drive if s.drops else 0.0) - 0.3) / 0.4, 0, 1))
    groove = max(full, s.drive * 0.8)
    ease("up", full, 0.25, 3.0)
    st["up"] = up = float(st["up"])
    if s.drop:
        st.update(phase=0.0, grown=0.15, march=0.0)
    if ear.kick or ear.beat:
        st["kick"] = 1.0
    if ear.snap:
        st["nod"] = 1.0
    st["kick"] *= np.exp(-beats / 0.5)
    st["nod"] *= np.exp(-beats / 0.55)
    ease("bite", ear.rumble, 0.1, 0.4)
    ease("stab", h.level, 0.05, 0.35)

    # --- the blade, back and forth. It digs in on the kick and coasts between -----------------
    pace = (0.125 if groove < 0.4 else 0.25) * (0.55 + 1.35 * st["kick"] if groove > 0.4 else 1.0)
    st["phase"] = float((st["phase"] + beats * pace) % 2)
    p = st["phase"]
    was, st["way"] = st["blade"], 1.0 if p < 1 else -1.0
    st["blade"] = blade = float(1.25 * (2 * smooth(p if p < 1 else 2 - p) - 1))
    tilt = 0.20 * st["way"]
    here = x + tilt * y                                          # the blade leans into its work
    lo, hi = min(was, blade) - 0.05, max(was, blade) + 0.05
    cut = (here > lo) & (here < hi)
    st["lean"][cut] = st["way"]
    st["wet"][cut] = 1.0
    st["wet"] *= np.exp(-beats / (9.0 if groove < 0.4 else 5.0))

    # --- turned ground: slanted slices, dark on top, wet copper underneath ------------------------
    st["march"] = float(st["march"] + beats * (0.12 + 0.44 * st["kick"]) * full)
    flat = (x * 1.0 + 0.55 * st["lean"] * (y + 0.6 * z)) / RIDGE
    rise = (st["roll"] + 0.25 * st["lean"] * z) / RIDGE - st["march"] / RIDGE * 0.5
    slice_ = np.where(up * 4.6 > st["roll"], rise, flat) % 1       # the drop rolls them up from the floor
    ground = 1 - (1 - max(up, 0.55 * groove)) * (y > -0.7)          # before that the walls hold little
    turned = np.minimum(1.0, st["wet"] * 1.6) * np.abs(st["lean"])
    level = st["near"] * alive * ground * turned
    under = hard(np.abs(slice_ - 0.24) - 0.17, 0.08)
    top = hard(np.abs(slice_ - 0.72) - 0.14, 0.08)
    rgb += c["umber"] * (top * level * (0.36 + 0.30 * float(st["bite"])))[:, None]
    shine = (0.24 + 0.50 * float(st["bite"]) * groove + 0.40 * st["wet"] ** 4) * (1 - 0.55 * up * float(st["grown"]))
    rgb += c["copper"] * (under * level * shine)[:, None]
    if s.togo < 5:                                                  # the plough lifts out: the ground goes dark
        rgb *= 0.25 + 0.15 * s.togo

    # --- shoots on every ridge ------------------------------------------------------------------------
    if s.drops and full > 0.4:
        st["grown"] = min(1.0, st["grown"] + beats / 24)
        if s.scene % 4 == 3 and s.since > 60:                       # every fourth stretch it's mown and starts again
            st["grown"] = min(st["grown"], 0.25 + 0.5 * ((s.ear.beats % 16) / 16))
    elif full < 0.2:
        st["grown"] *= np.exp(-beats / 16)
    grown = float(st["grown"])
    if grown > 0.02 and up > 0.02:
        lean = float(0.10 * st["way"] * st["nod"])
        stem = np.abs((slice_ - 0.47 - lean * st["depth"] + 0.5) % 1 - 0.5)
        tall = float(grown * (0.75 + 0.35 * st["stab"]))
        shoot = hard(stem - 0.13 - 0.05 * float(st["stab"]), 0.05) * hard(st["depth"] - tall, 0.15)
        leaf = hard(stem - 0.13 - 0.12 * grown, 0.06) * hard(np.abs(st["depth"] - 0.65 * tall) - 0.22, 0.1) * (1 - shoot)
        ripe = (s.drops >= 2) * hard(0.55 * tall - st["depth"], 0.1)[:, None]
        green = c["shoot"] * (1 - ripe) + c["straw"] * ripe
        light = up * alive * st["near"]
        rgb *= (1 - 0.9 * shoot * up)[:, None]
        rgb += green * (shoot * light * (0.45 + 0.40 * st["stab"] + 0.25 * st["nod"]))[:, None]
        rgb += c["leaf"] * (leaf * light * (0.55 + 0.35 * st["nod"]))[:, None]

    rgb *= s.light

    # --- clods: the stabs, thrown up off the blade ------------------------------------------------------
    clods = st["clods"]
    clods[:, 0] += beats
    if h.note and alive > 0.2:
        side = 0.86 * np.sign(blade) if abs(blade) > 0.45 or st["next"] % 2 else np.clip(blade, -0.95, 0.95)
        clods[st["next"] % CLODS] = (0.0, side, 0.9 + 0.9 * h.pitch, st["way"])
        st["next"] += 1
    fore = st["fore"]
    fx, fy, fz = x[fore], y[fore], z[fore]
    for age, at, power, way in clods.tolist():
        if age > 1.8:
            continue
        cy = -0.86 + 1.72 * power * age * (2.0 - age) / 1.0 * 0.62     # up and over, back to the ground
        cx = at + 0.12 * way * age
        gap = np.sqrt(np.square(fx - cx) + np.square(fy - cy) + np.square(0.5 * (fz - 0.86)))
        lump = hard(gap - 0.19 * (1 - 0.35 * age / 1.8), 0.06) * (1 - age / 1.9)
        rgb[fore] = rgb[fore] * (1 - 0.8 * lump)[:, None] + (c["copper"] * 0.55 + c["straw"] * 0.55) * (lump * s.hero_light * alive)[:, None]

    # --- the blade itself ---------------------------------------------------------------------------------
    gap = np.abs(here - blade)
    reach = np.where(y < -0.7, 1.0, 0.30 + 0.70 * max(groove, up))    # low and lonely in the intro, full height with the drums
    steel = hard(gap - 0.085 - float(0.03 * st["kick"] * groove)) * reach
    wake = np.clip(1 - np.maximum((blade - here) * st["way"], 0) / 0.45, 0, 1) * ((blade - here) * st["way"] > 0) * reach
    power = alive * s.hero_light * np.where(z > 0.7, 1.0, 0.6)
    rgb *= (1 - 0.9 * steel)[:, None]
    rgb += c["copper"] * (wake * power * (0.22 + 0.25 * st["bite"]))[:, None]
    rgb += c["blade"] * (steel * power * (0.75 + 0.25 * st["kick"]))[:, None]
