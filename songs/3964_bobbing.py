"""Bobbing for apples in a cold tin bath. Dark pewter water slops about the lower part of the cube, heaved by
every kick, and glossy red apples ride on it. Each pluck of the little tune is a clumsy pale nose tapping one
from under: it ducks, leaves a splash ring and pops up somewhere else on the front. Nobody gets one.
In the breakdown the bath goes flat and nearly dark, with one apple left. The drop is a whole head going in:
the waterline leaps to the roof, everything turns green, and one huge apple climbs a front post with a clean
cream bite missing. After that the bath is fuller and wilder than before, and all the apples have been bitten.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, skin

API = 1
SONG = {"title": "244583_Eple_(Original Mix)", "artist": "", "bpm": 212.92, "seconds": 216}
SWATCHES = {"pewter": "#5f7f96", "foam": "#c9e6f2", "apple": "#ff1008", "cream": "#ffe2a0",
            "leaf": "#3cff28", "deep": "#00a050"}
H = 1.3
# Round the front face: bottom left, bottom, bottom right, right, top right, top, top left, left
PATH = np.array([(-H, -H), (0, -H), (H, -H), (H, 0), (H, H), (0, H), (-H, H), (-H, 0), (-H, -H)], np.float32)


def spot(u):
    u = u % 8
    return np.array([np.interp(u, np.arange(9), PATH[:, 0]), np.interp(u, np.arange(9), PATH[:, 1])], np.float32)


def fresh(st):
    st.update(old=np.array([0.0, 2, 4, 6]), new=np.array([0.0, 2, 4, 6]), age=np.full(4, 9.0), turn=0,
              rings=[], tilt=0.15, swing=0.0, push=1, level=-0.7, dunk=0.0, still=0.0, flow=0.0, quiet=0.0,
              slept=0.0, calm=0.0, awake=0.0, since=999.0, dives=0, swell=0.5)


def setup(cube):
    p = np.array(cube.xyz, np.float32)
    st = {"hero": Hero("lead", 350, 1900), "score": Score(), "x": p[:, 0], "y": p[:, 1],
          "z": np.abs(p[:, 2]), "zz": p[:, 2], "rng": cube.rng}
    fresh(st)
    return st


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    if f.discontinuity:
        fresh(st)
    x, y, z = st["x"], st["y"], st["z"]
    fast = 2.0 if s.span < 0.36 else 1.0     # the deck may count this one double
    db = min(f.dt / (s.span * fast), 0.2)    # real beats gone by
    ease = lambda b: 1 - np.exp(-db / b)
    wave = f.audio.wave
    loud = 0.5 if wave is None else float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean())) / h.loudest
    st["swell"] += (min(1.0, loud) - st["swell"]) * ease(0.6)
    swell = min(1.3, (st["swell"] / 0.45) ** 1.6)  # how full the quiet part sounds
    calm = st["calm"] = st["calm"] + db if st["swell"] < 0.5 else 0.0
    st["awake"] = 0.0 if calm else st["awake"] + db
    st["slept"] = 0.0 if st["awake"] > 12 else max(st["slept"], calm)
    # The dive: the moment the low end is back after a long quiet stretch
    st["since"] += db
    if st["slept"] > 9 and s.ear.rumble > 0.4 and s.ear.drive > 0.15:
        st["since"], st["slept"], st["dives"] = 0.0, 0.0, st["dives"] + 1
    since, dives = st["since"], st["dives"]
    rest = since > 4 and (calm > 3 or st["slept"] > 9)
    st["still"] += (rest - st["still"]) * ease(1.5 if rest else 0.1)
    still = st["still"]
    under = since < 36
    st["dunk"] += (under - st["dunk"]) * ease(0.12 if under else 3.0)
    dunk = st["dunk"]
    act = s.opened // int(32 * fast)

    # The bath: a tilting waterline, shoved by the kick
    if s.ear.kick:
        st["push"] = -st["push"]
        st["swing"] += st["push"] * 0.75 * (1 - 0.8 * still)
    st["swing"] += (-3.6 * st["tilt"] - 0.7 * st["swing"]) * db
    st["tilt"] = float(np.clip(st["tilt"] + st["swing"] * db, -0.65, 0.65))
    full = (-0.65, -0.2, -0.45, 0.1)[act % 4] + (0.25 if dives else 0.0)
    goal = full * (1 - still) + (0.45 * swell - 1.45) * still
    if under:
        goal = 1.75
    st["level"] += (goal - st["level"]) * ease(0.15 if under and since < 4 else 2.0)
    st["flow"] += db * (0.35 + 0.35 * s.drive)
    flow = st["flow"]
    top = st["level"] + 0.16 * s.ear.thump * (1 - still) + st["tilt"] * x * (1 - 0.7 * dunk)
    top = top + 0.06 * np.sin(4 * x + 3 * st["zz"] + 3 * flow)
    depth = top - y
    wet = depth > 0
    fold = np.sin(5.2 * depth - 4 * flow + 1.7 * np.sin(1.9 * x + flow) + 1.5 * np.sin(2.3 * st["zz"] - flow))
    band = np.clip(4 * (fold - 0.1 + 0.15 * dunk), 0, 1)
    body = c["pewter"] * (1 - dunk) + c["deep"] * dunk
    glow = wet * (0.20 * (1 - dunk) + band * (0.24 + 0.22 * s.ear.thump + 0.22 * dunk)) * (1 - still + 0.4 * still * swell)
    rgb += glow[:, None] * body
    rgb += (skin(depth, 0.11) * (0.75 - 0.75 * still + 0.45 * still * swell))[:, None] * c["foam"]
    rgb *= s.light

    # The tune: a nose taps one apple, and it pops up somewhere else
    st["quiet"] += db
    tap = h.note or (st["quiet"] > 1.5 and s.ear.beat and s.drive > 0.5)
    st["age"] += db * (1 - 0.35 * dunk)
    count = 1 if still > 0.5 else 3 if act < 1 and not dives else 4
    if tap:
        st["quiet"] = 0.0
        k = st["turn"] = (st["turn"] + 1) % count
        here = st["new"][k]
        taken = {int(v) % 8 for j, v in enumerate(st["new"][:count]) if j != k}
        hops = [d for d in (2, -2, 3, -3, 1, -1) if int(here + d) % 8 not in taken]
        go = hops[int(st["rng"].integers(0, min(3, len(hops))))]
        st["old"][k], st["new"][k], st["age"][k] = here, here + go, 0.0
        st["rings"] = (st["rings"] + [[spot(here), 0.0]])[-4:]
    for ring in st["rings"]:
        ring[1] += db
    st["rings"] = [r for r in st["rings"] if r[1] < 1.0]
    gain = s.hero_light
    front = 0.55 + 0.45 * (st["zz"] > 0)
    for at, age in st["rings"]:
        far = np.sqrt((x - at[0]) ** 2 + (y - at[1]) ** 2 + (z - H) ** 2)
        splash = skin(far - 0.25 - 0.85 * age ** 0.6, 0.12) * (1 - age) + (far < 0.2) * (age < 0.3)
        rgb += (splash * 0.8 * gain * front)[:, None] * c["foam"]
    for k in range(count):
        t = min(1.0, st["age"][k] / 0.45)
        at = spot(st["old"][k] + (st["new"][k] - st["old"][k]) * t * t * (3 - 2 * t))
        land = np.exp(-3 * max(0.0, st["age"][k] - 0.45)) if t >= 1 else 0.0
        r = 0.40 - 0.14 * np.sin(np.pi * t) + 0.12 * land
        r *= 1 - 0.3 * still * (1.3 - swell)
        fruit(rgb, c, x - at[0], y - at[1], z - H, r, gain * front * (0.8 + 0.2 * land), dives > 0)

    # One comes up out of the green with a bite missing
    if dunk > 0.05 and dives:
        side = -1 if dives % 2 else 1
        t = min(1.0, since / 14)
        up = -1.5 + 2.45 * t * (2 - t) + 0.08 * s.ear.thump
        fruit(rgb, c, x - side * H, y - up, z - H, 0.98 + 0.06 * s.ear.thump, gain * front * dunk, True, -side)
    np.clip(rgb, 0, 1, out=rgb)


def fruit(rgb, c, dx, dy, dz, r, light, bitten, way=1):
    """A glossy apple with a leaf, over whatever is behind it. The bite is a dark hole with a cream rim."""
    far = np.sqrt(dx * dx + dy * dy + dz * dz)
    on = np.flatnonzero(far < r)
    if not len(on):
        return
    dx, dy, dz, far = dx[on] / r, dy[on] / r, dz[on] / r, far[on] / r
    paint = c["apple"] * (0.72 + 0.28 * (far > 0.75))[:, None]
    paint[np.hypot(dx + 0.38, dy - 0.38) < 0.2] = c["cream"]
    paint[dy > 0.84] = c["leaf"]
    if bitten:
        gap = np.sqrt((dx - 0.72 * way) ** 2 + (dy - 0.36) ** 2 + dz * dz)
        paint[gap < 0.56] = c["cream"]
        paint[gap < 0.38] = 0.0
    lit = light[on] if np.ndim(light) else light
    rgb[on] = paint * np.reshape(lit, (-1, 1))
