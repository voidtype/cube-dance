"""A kohl-lined eye. The front of the cube is painted, in one slow stroke, as a turquoise outline with a black heart:
over the top lid, down, and off into a tail that coils round the right post. Inside it a gold disc rolls about and
glances somewhere new on every note of the lead. At the drop it winks: a lapis lid with a gold hem slams down the
front, and opens on black space with a gold ringed planet for a pupil, the ring slicing every post at its own
height as it swings. Every eight bars it winks again on something else: the gaze, the running water of a
hieroglyph, two rings crossed. In a breakdown the lid hangs heavy and half shut."""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "My Egyptian Lover (Space Cowboy Extended Mix)", "artist": "Egyptian Lover", "bpm": 124.99, "seconds": 306}
SWATCHES = {"gold": "#ffb21a", "turquoise": "#00d8c4", "lapis": "#1430e0", "flare": "#ffe9a8"}
LOOKS = np.array([0.50, 0.82, 0.18, 0.64, 1.0, 0.33, 0.0, 0.70, 0.25])  # 0 is right, 0.5 up, 1 left


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    front = np.flatnonzero(z > 0.95)
    fx, fy, fz = x[front], y[front], z[front]
    out = np.maximum(np.abs(fx), np.abs(fy))
    # the brush: from the left corner of the eye over the top to the right corner, then the lower lid back
    way = np.mod(np.arctan2(fy, -fx) / np.pi, 2).astype(np.float32)  # 0 left, 0.5 top, 1 right, 1.5 bottom
    rim = ((out > 1.25) | (out < 1.04)).astype(np.float32)  # two lines, and black between them
    tail_part = np.flatnonzero((x > 0.95) & (z > 0.95) & (y < 0.0))
    around = np.arctan2(z[tail_part] - 1.15, x[tail_part] - 1.15) / (2 * np.pi)
    # one strip in three of the sky has stars on it
    sky = np.flatnonzero((z < 0.95) & (cube.rng.random(cube.n) < 0.035))
    return {"hero": Hero("lead", 300, 1200), "score": Score(), "at": Place(cube), "front": front, "x": fx, "y": fy,
            "way": way, "rim": rim, "side": np.abs(fx) > 0.95, "level": np.abs(fy) > 0.95,
            "tail": tail_part, "coil": (around + y[tail_part] / 0.62).astype(np.float32), "drop_y": -y[tail_part],
            "sky": sky, "phase": cube.rng.random(len(sky)).astype(np.float32), "xyz": np.asarray(cube.xyz, np.float32),
            "round": np.sqrt(fx * fx + fy * fy + (fz - 1.15) ** 2), "angle": np.arctan2(fy, fx).astype(np.float32),
            "paint": 0.0, "wink": 99.0, "scene": 0, "act": 0, "gaze": 0.5, "to": 0.5, "look": 0, "roll": 0.0,
            "swing": 0.0, "kicked": 0.0, "calm": 0.0, "lid": 1.5, "water": 0.0, "open": 0.0}


def lid_at(age):
    """Height of the hem of the lid, this many beats into a wink."""
    if age < 0.30:
        return 1.45 - 2.9 * (age / 0.30) ** 2
    if age < 1.0:
        return -1.45
    return -1.45 + 2.95 * min(1.0, (age - 1.0) / 0.8) ** 1.6


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = 0.25 + 0.75 * min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(wink=99.0, scene=0, act=0, open=0.0)

    def ease(name, to, over):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / over))

    st["wink"] += beats
    ease("calm", float(s.drive < 0.5 and s.since > 4), 2.5)
    calm = st["calm"]
    st["paint"] = min(3.0, st["paint"] + beats / 10)  # ten beats for a lid
    if s.drop:
        st.update(wink=0.0, scene=0, paint=3.0, open=1.0)
    elif s.drops and s.scene != st["scene"]:
        st["scene"] = s.scene
        if s.drive > 0.5:
            st["wink"] = 0.0
    if s.drops == 0:
        st["act"] = 1
    elif st["wink"] >= 0.3:  # it changes behind the closed lid
        st["act"] = (0, 1, 2, 3, 0, 2, 1, 3)[st["scene"] % 8]
    act = st["act"] if calm < 0.6 else 1
    if h.note and way:
        st["look"] = (st["look"] + 1) % len(LOOKS)
        st["to"] = LOOKS[st["look"]]
    ease("gaze", st["to"] + 0.04 * np.sin(f.t / s.span * 0.5), 0.18 + 0.5 * calm)
    st["kicked"] = 1.0 if ear.beat and s.drive > 0.5 else st["kicked"] * np.exp(-beats / 0.35)
    st["swing"] += way * beats * (0.16 + 0.10 * s.storm) + 0.10 * way * beats * st["kicked"]
    st["water"] += way * beats * (0.35 + 0.9 * st["kicked"])
    kick, F = st["kicked"], st["front"]
    x, y = st["x"], st["y"]
    world, hero = np.zeros((len(F), 3), np.float32), np.zeros((len(F), 3), np.float32)
    storm = s.storm

    # --- what's in the eye ---
    if act == 1:  # the gaze: a painted outline and a gold disc rolling round inside it
        brush = st["paint"]
        lid = st["rim"] * np.where(st["way"] < 1, 1.0, 0.45) * np.clip((brush - st["way"]) / 0.02, 0, 1)
        tip = np.clip(1.5 - np.abs(st["way"] - brush) / 0.03, 0, 1) * (brush < 2)
        # drawn thin at both corners of the eye, heavy over the middle
        thin = np.clip(np.abs(y) / 0.30, 0, 1)
        world += np.outer(lid * thin * (0.36 + 0.2 * kick), c["turquoise"]) + np.outer(tip, c["flare"])
        angle = st["gaze"] * np.pi
        off = np.abs(np.mod(st["angle"] - angle + np.pi, 2 * np.pi) - np.pi)
        size = 0.30 + 0.08 * h.shine + 0.05 * kick
        disc = np.clip((size - off) / 0.02 + 0.5, 0, 1) * min(1.0, max(0.0, brush - 0.5))
        spokes = np.where(np.mod(st["angle"] * 9 - angle * 14, 2 * np.pi) < 4.4, 1.0, 0.25)
        world *= (1 - np.clip((size + 0.10 - off) / 0.02, 0, 1))[:, None]
        hero += np.outer(disc * spokes * (0.55 + 0.45 * h.shine), c["gold"] * (1 - 0.3 * h.shine) + c["flare"] * 0.3 * h.shine)
    elif act == 2:  # water: a zigzag running along the truss, and the gold sun dipping in it
        along = np.where(st["side"], y, x)
        across = np.where(st["side"], np.abs(x), np.abs(y)) - 1.15
        saw = np.abs(np.mod(along / 0.62 + st["water"], 1.0) * 2 - 1) * 2 - 1
        cut = np.abs(across - 0.17 * saw)
        world += np.outer(np.clip(1.5 - cut / 0.045, 0, 1) * (0.75 + 0.25 * kick), c["turquoise"])
        world += np.outer((across < 0.17 * saw - 0.09) * 0.30, c["lapis"])
        sun = np.hypot(x - 1.15 * np.cos(st["gaze"] * np.pi), y - 1.15 * np.sin(st["gaze"] * np.pi))
        on = sun < 0.36 + 0.10 * h.shine
        world *= (sun > 0.50)[:, None]
        hero += np.outer(on * (0.6 + 0.4 * h.shine), c["gold"])
    else:  # the planet: round, so it only touches the middle of each side
        big = 1.24 + 0.09 * kick + 0.05 * h.shine
        planet = np.clip((big - st["round"]) / 0.02 + 0.5, 0, 1)
        bands = np.where(np.mod(y * 2.6 + x * 0.9 + st["swing"] * 0.6, 1.0) < 0.66, 1.0, 0.18)
        hero += np.outer(planet * bands * (0.55 + 0.45 * h.shine), c["gold"])
    if act in (0, 3):  # its ring goes through the whole cube
        for k in range(1 if act == 0 else 2):
            p = turned(st["xyz"], yaw=st["swing"] * (1 - 2 * k), pitch=0.62 if act == 0 else 0.95)
            d = p[:, 1]
            shade = 0.45 + 0.55 * (st["xyz"][:, 2] > 0.95)
            rgb += np.outer((np.abs(d) < 0.13 + 0.05 * kick) * shade, c["flare"] if k == 0 else c["turquoise"]) * s.hero_light * alive
            rgb += np.outer((np.abs(d - 0.30) < 0.06) * shade * 0.8, c["turquoise"] if k == 0 else c["lapis"]) * s.light * alive
        twinkle = np.mod(st["phase"] + f.t / s.span / 8, 1.0) < 0.35
        rgb[st["sky"]] += np.outer(twinkle * (0.4 + 0.6 * ear.air), c["lapis"]) * s.light * alive

    # --- the lid ---
    heavy = 0.35 + 0.12 * np.sin(f.t / s.span * np.pi / 8)
    ease("lid", 1.5 + (heavy - 1.5) * float(calm > 0.4), 1.2)
    hem = min(st["lid"], lid_at(st["wink"]))
    if hem < 1.4:
        cover = y > hem
        folds = np.where(np.mod((y - hem) / 0.34, 1.0) < 0.62, 1.0, 0.12)
        edge = np.clip(1.5 - np.abs(y - hem) / 0.07, 0, 1)
        keep = (1 - cover)[:, None]
        world, hero = world * keep, hero * keep
        rgb[F] *= keep
        bright = 0.42 if st["wink"] > 3 else 1.0
        world += np.outer(cover * folds * bright, c["lapis"])
        hero = hero * (1 - edge)[:, None] + np.outer(edge, c["gold"])
    rgb[F] += (world * s.light + hero * s.hero_light) * alive

    # --- the tail of the kohl, coiling down the right post ---
    if act == 1 and st["paint"] > 1:
        T = st["tail"]
        drawn = st["drop_y"] < (st["paint"] - 1) * 1.4
        coil = np.mod(st["coil"] - st["swing"] * 1.4, 1.0) < 0.30 - 0.10 * st["drop_y"]
        rgb[T] *= 0.15
        rgb[T] += np.outer(drawn * coil * (0.75 + 0.25 * kick), c["turquoise"]) * (s.light * alive)
