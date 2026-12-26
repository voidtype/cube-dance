"""A magnifying glass over tiny print. The frame holds nothing but pin-prick dots, cherry, sky and white, and a
round lens on a cherry handle slides along the edges: whatever is under it swells into fat happy blobs, and each
chop of the guitar plumps them up again. After a while a second lens joins in from the other side. The drop throws
the lens away: its rim flies off across the cube, every dot it passes pops, and the small things stay big, pogoing
in two gangs that take turns, up the posts and hopping along the rails. The second time there are fewer and they're
enormous. When the chorus is over they shrink back to print and the lens comes out again.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "All The Small Things", "artist": "blink-182", "bpm": 147.7, "seconds": 167}
SWATCHES = {"cherry": "#ff0a2e", "sky": "#1fa8ff", "white": "#fff4e6"}
KNOBS = {"lens": Knob(0.72, 0.4, 1.2), "bounce": Knob(1.0, 0.2, 1.5)}
PADS = {"throw": Pad("fire", "sky"), "big": Pad("hold", "cherry")}
ROUND = (2, 3, 1, 5, 7, 6, 4, 0)  # through all eight corners
SPOTS = 7  # dots on an edge


def setup(cube):
    at, xyz = Place(cube), np.asarray(cube.xyz, np.float32)
    m = float(np.abs(cube.corner_xyz).max())
    rng = cube.rng
    # each light's edge, the way it runs and how far along it is
    axis = np.zeros(12, int)
    middle = np.zeros((12, 3), np.float32)
    for e in range(12):
        mine = xyz[at.edge == e]
        axis[e] = np.ptp(mine, axis=0).argmax()
        middle[e] = np.where(np.arange(3) == axis[e], 0, np.sign(mine.mean(axis=0)) * m)
    along = xyz[np.arange(cube.n), axis[at.edge]]
    along = along.astype(np.float32)
    pitch = 2 * m / SPOTS
    slot = np.clip(((along + m) / pitch).astype(int), 0, SPOTS - 1)
    dot = at.edge * SPOTS + slot
    where = np.repeat(middle, SPOTS, axis=0)
    where[np.arange(12 * SPOTS), np.repeat(axis, SPOTS)] = np.tile((np.arange(SPOTS) + 0.5) * pitch - m, 12)
    hue = (np.arange(12 * SPOTS) + np.repeat(np.arange(12), SPOTS)) % 3
    loop = [cube.route(a, ROUND[(k + 1) % 8]) for k, a in enumerate(ROUND)]
    return {"hero": Hero("stab", 300, 1800), "score": Score(), "m": m, "xyz": xyz, "edge": at.edge, "along": along,
            "dot": dot, "off": np.abs(along - where[dot, axis[at.edge]]).astype(np.float32), "where": where, "hue": hue, "axis": axis,
            "upright": axis == 1, "loop": loop, "corner": np.asarray(cube.corner_xyz),
            "shift": rng.random(12),
            "c": 0.5, "plump": 0.0, "size": np.full(12 * SPOTS, 0.03), "second": 0.0, "thrown": 99.0, "from": np.zeros(3),
            "big": 0.0, "beat": 0, "phase": 0.0, "lens": 1.0, "wait": 0.0}


def spot(st, c):
    c %= 8
    k = int(c)
    a, b = st["corner"][ROUND[k]], st["corner"][ROUND[(k + 1) % 8]]
    return a + (b - a) * (c - k)


def render(f, rgb):
    st, h, c = f.state, f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    ear, m, beats = s.ear, st["m"], f.dt / s.span
    xyz, edge = st["xyz"], st["edge"]
    if f.discontinuity:
        st["thrown"], st["plump"] = 99.0, 0.0
    awake = min(1.0, 0.35 + 2.5 * f.energy)
    paint = np.stack((c["cherry"], c["sky"], c["white"]))
    out = np.zeros((len(xyz), 4), np.float32)  # cherry, sky, white, and the rim of the lens

    # --- who's who: small print with a lens, or the big ones
    throw = s.drop or f.pad["throw"].pressed
    lens_at = spot(st, st["c"])
    if throw:
        st["thrown"], st["from"] = 0.0, lens_at
    st["thrown"] += 0 if throw else beats
    wild = bool(s.drops and (s.storm > 0.75 or s.since < 20)) or f.pad["big"].active
    st["big"] = 1.0 if throw else max(0.0, min(1.0, st["big"] + beats * (1.0 if wild else -0.4)))
    st["lens"] += (float(not wild) - st["lens"]) * (1 - np.exp(-beats / (0.05 if wild else 2.0)))
    if h.note:
        st["plump"] = 1.0
    st["plump"] *= np.exp(-beats / 0.45)
    flight = 0.75 + 4.2 * st["thrown"]  # how far the thrown rim has gone, in metres

    # --- the small print, and whatever is under the glass
    if st["big"] < 0.99 or st["thrown"] < 3:
        act = s.opened // 32
        st["second"] += (float(act % 4 >= 2) - st["second"]) * (1 - np.exp(-beats / 2))
        go = 0.10 + 0.05 * (act % 2) + 0.22 * st["plump"]
        st["c"] = (st["c"] + beats * go * (-1 if f.reverse else 1) * (0 if f.freeze else 1)) % 8
        r = f.knob["lens"] * (1 + 0.1 * st["plump"]) * st["lens"]
        lenses = [(lens_at, r)]
        if st["second"] > 0.05:
            lenses.append((-lens_at, r * st["second"]))
        grown = np.zeros(len(st["where"]))
        for there, wide in lenses:
            gap = np.sqrt(np.square(st["where"] - there).sum(axis=1))
            grown = np.maximum(grown, np.clip((wide - gap) / 0.12, 0, 1))
        tiny = 0.014 + 0.012 * np.where(st["hue"] == 0, ear.thump, np.where(st["hue"] == 2, ear.crack, 0.4))
        goal = tiny + grown * (0.115 + 0.035 * st["plump"])
        st["size"] += (goal - st["size"]) * (1 - np.exp(-beats / 0.12))
        shine = (0.5 + 0.5 * np.clip(st["size"] / 0.12, 0, 1)) * awake
        light = np.clip((st["size"].astype(np.float32)[st["dot"]] - st["off"]) / 0.012 + 0.5, 0, 1) * shine.astype(np.float32)[st["dot"]]
        light *= 1 - st["big"] if st["thrown"] > 3 else 1.0
        if st["thrown"] < 3:
            light *= np.square(xyz - st["from"].astype(np.float32)).sum(axis=1) > flight**2
        hue = st["hue"][st["dot"]]
        for k in range(3):
            out[:, k] += light * (hue == k)
        # the glass itself: a thin round rim, and its handle behind it on the road
        for j, (there, wide) in enumerate(lenses):
            if wide > 0.1:
                gap = np.sqrt(np.square(xyz - there.astype(np.float32)).sum(axis=1))
                out[:, 3] += np.clip(1.5 - np.abs(gap - wide - 0.06) / 0.045, 0, 1) * 0.9
        reach = (r + 0.12) / (2 * m)
        if st["lens"] > 0.3 and st["thrown"] > 3:
            for k, (where, along) in enumerate(st["loop"]):
                d = (st["c"] - k + 4) % 8 - 4 - along
                held = (d > reach) & (d < reach + 0.34)
                out[where] *= (1 - held)[:, None]
                out[where, 0] = np.maximum(out[where, 0], held * 0.85 * st["lens"])

    # --- the big ones: three to an edge, or one giant. Two gangs take turns to jump
    if st["big"] > 0.01:
        now = float(f.audio.beat) % 1.0
        st["wait"] -= beats
        if now < st["phase"] - 0.4 and st["wait"] <= 0:  # the beat came round
            st["beat"] += 1
            st["wait"] = 0.5
        st["phase"] = now
        giant = s.drops % 2 == 0 and s.drops > 0
        count = 1 if giant else 3
        wide = (0.36 if giant else 0.17) * (1 + 0.12 * st["plump"]) * min(1.0, st["big"] * 1.2)
        up = 4 * now * (1 - now)
        for j in range(count):
            gang = (np.arange(12) + j) % 2
            jumps = (st["beat"] + gang) % 2 == 0
            lift = np.where(jumps, up, 0.0) * f.knob["bounce"]
            stamp = np.where(jumps, 0.0, np.exp(-now * 5))  # the ones that just landed squash
            # up a post from the floor; along a rail a third of the way at each jump
            turns = (st["beat"] + gang) // 2  # jumps finished or under way
            stride = turns - 1 + np.where(jumps, now, 1.0)
            if giant:
                here = np.where(st["upright"], -m + wide + lift * (2 * m - 2 * wide), (m - wide - 0.1) * np.sin(np.pi / 2 * stride + st["shift"] * 6))
            else:
                here = np.where(st["upright"], -m + 0.2 + j * 0.62 + lift * 0.85, ((j / 3 + stride / 6 + st["shift"]) % 1.0) * 2 * m - m)
            long = wide * (1 + 0.45 * stamp - np.where(st["upright"], 0.35, -0.15) * lift * (0.3 if giant else 1))
            gap = np.abs(st["along"] - here.astype(np.float32)[edge])
            blob = np.clip((long.astype(np.float32)[edge] - gap) / 0.015 + 0.5, 0, 1) * (0.72 + 0.28 * stamp + 0.15 * lift).astype(np.float32)[edge]
            if st["thrown"] < 3:
                blob *= np.square(xyz - st["from"].astype(np.float32)).sum(axis=1) < flight**2
            hue = ((np.arange(12) + j + s.scene) % 3)[edge]
            for k in range(3):
                mine = blob * (hue == k)
                out[:, k] = np.where(mine > 0.02, mine, out[:, k] * (blob < 0.02))

    # --- the lens flying off
    if st["thrown"] < 3:
        gap = np.sqrt(np.square(xyz - st["from"].astype(np.float32)).sum(axis=1))
        out[:, 3] = np.maximum(out[:, 3], np.clip(1.5 - np.abs(gap - flight) / 0.15, 0, 1) * 1.1)
    out *= s.hero_light
    rgb += out[:, :3] @ paint
    rgb += out[:, 3:] * (0.35 * c["sky"] + 0.65 * c["white"])
