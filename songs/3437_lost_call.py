"""A receiver left hanging in a phone booth. The front of the cube is a booth in dim teal light, and a black handset with
a mint rim swings across it on its cord, slower and slower, always turning back before it has really got anywhere. A
peach dot is still talking in the earpiece: each note is a word, and a peach ring that nobody hears spreads from it.
The drop is the line going dead. The dot stops, and long flat bars of cold tone cut the frame, one set for the kick and
another for the snare, while the huge handset spins on its twisted cord and punches black holes through them. It unwinds
one way, slows, and winds back the other. The second time the bars tilt with the cord and the lost voice leaks into them.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "13 - Lost Call", "artist": "", "bpm": 128.0, "seconds": 277}
SWATCHES = {"mint": "#5affb0", "ice": "#c8fff0", "teal": "#0a5a58", "blue": "#1450ff", "peach": "#ff7a38"}
TAU = 2 * np.pi
RINGS = 5


def setup(cube):
    x, y, z = (cube.xyz[:, i].astype(np.float32) for i in range(3))
    front = z > 0.85
    return {"hero": Hero("lead", 300, 1000), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z, "front": front,
            # the booth: the panes of its front, the lamp along the top, and the bars of its side windows
            "booth": np.where(front, (np.where(np.abs(y) > 1.0, x, y) * 1.55 + 0.27) % 1.0 < 0.54,
                              ((z * 1.9) % 1.0 < 0.3) & (y > 0)).astype(np.float32),
            "lamp": front & (y > 1.0) & (np.abs(x) < 0.75),
            "clock": 0.0, "wide": 0.75, "turn": 0.0, "rate": 0.6, "way": 1.0, "scene": -1, "raging": False,
            "kick": 9.0, "snare": 9.0, "step": 0, "talk": 0.0, "thick": 0.4, "slide": 0.0,
            "ring": np.full(RINGS, 99.0), "from": np.zeros((RINGS, 2)), "next": 0, "gap": 9.0}


def handset(st, cx, cy, angle, size):
    """Metres from each light to the handset's outline, negative inside, and where its earpiece is."""
    a, b = np.cos(angle), np.sin(angle)
    dx, dy = st["x"] - cx, st["y"] - cy
    u, v = np.abs(a * dx + b * dy), a * dy - b * dx
    ends = np.hypot(u - 0.80 * size, v) - 0.40 * size
    bar = np.maximum(u - 0.80 * size, np.abs(v) - 0.15 * size)
    return np.minimum(ends, bar), (cx - 0.80 * size * a, cy - 0.80 * size * b)


def rings(st, c, rgb, beats, strength):
    """The words going out from the earpiece."""
    st["ring"] += beats
    for age, (rx, ry) in zip(st["ring"], st["from"]):
        if age < 3:
            far = np.hypot(st["x"] - rx, st["y"] - ry) + 0.5 * (1.3 - st["z"])
            rgb += c["peach"] * ((np.abs(far - 0.4 - 1.15 * age) < 0.13) * (strength * (1 - age / 3)))[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    if f.discontinuity:
        st["ring"][:] = 99.0
        st.update(kick=9.0, snare=9.0, wide=0.75)
    alive = min(1.0, 4 * f.energy)
    x, y, z, front = st["x"], st["y"], st["z"], st["front"]
    for name in ("clock", "kick", "snare", "gap"):
        st[name] += beats
    st["talk"] += (max(h.level, 0.5 * h.shine) - st["talk"]) * (1 - np.exp(-beats / 0.2))
    st["thick"] += (0.28 + 0.24 * ear.rumble - st["thick"]) * (1 - np.exp(-beats / 0.2))
    st["raging"] = s.togo > 8 and (s.drops > 0 and s.drive > (0.4 if st["raging"] else 0.7) or s.storm > 0.8)
    raging = st["raging"] or s.since < 16
    second = s.drops >= 2

    if not raging:
        # --- somebody is still on the line ------------------------------------------------------
        st["wide"] *= np.exp(-beats / 40)  # slower and smaller...
        if st["wide"] < 0.26:
            st["wide"] = 0.75  # ...until a draught catches it
        swing = st["wide"] * np.sin(TAU * st["clock"] / 8)
        near = np.clip(s.togo / 8, 0.0, 1.0)  # the lamp dies before the drop
        dist, (ex, ey) = handset(st, 2.35 * np.sin(swing), 1.3 - 2.35 * np.cos(swing), swing, 1.0)
        rgb += c["teal"] * (st["booth"] * alive * near * (0.62 + 0.38 * ear.thump))[:, None]
        rgb += c["mint"] * (st["lamp"] * alive * near * (0.45 + 0.3 * ear.crack))[:, None]
        cord = front & (np.abs(x - np.tan(swing) * (1.3 - y)) < 0.09) & (y > 0.9)
        rgb += c["ice"] * (cord * 0.8 * alive)[:, None]
        rgb *= s.light
        rgb[front & (dist < 0.02)] = 0
        rgb += c["mint"] * (front * np.clip(1.6 - np.abs(dist) / 0.055, 0, 1) * alive * s.light)[:, None]
        if h.note and st["gap"] > 0.45:
            i = st["next"] % RINGS
            st["ring"][i], st["from"][i], st["gap"] = 0.0, (ex, ey), 0.0
            st["next"] += 1
        rings(st, c, rgb, beats, 0.9 * s.hero_light)
        dot = front & (np.hypot(x - ex, y - ey) < 0.20 + 0.14 * st["talk"])
        rgb[dot] = c["peach"] * ((0.35 + 0.9 * st["talk"]) * alive * s.hero_light)
        return

    # --- the line is dead -----------------------------------------------------------------------
    if s.drop or s.scene != st["scene"]:  # it has unwound, so it winds back the other way
        st["scene"] = s.scene
        st["way"] = -st["way"]
        st["rate"] = 0.62
    st["rate"] += (0.10 - st["rate"]) * (1 - np.exp(-beats / 14))
    st["turn"] += st["way"] * st["rate"] * TAU * beats
    if ear.kick or ear.beat and st["kick"] > 0.6:
        st["kick"] = 0.0
        st["step"] += 1
    if ear.snap and st["snare"] > 0.6:
        st["snare"] = 0.0
    scene = s.scene % 3
    level = y
    if second:  # the bars hang from the cord now, and lean with it
        q = 0.55 * np.sin(TAU * st["clock"] / 16)
        level = y * np.cos(q) + x * np.sin(q)
    if scene == 1:
        st["slide"] += 0.25 * beats
    across = (level / 1.04 + st["slide"]) % 1.0
    one = np.abs(across - 0.25) < st["thick"] / 2
    two = np.abs(across - 0.75) < st["thick"] / 2
    if scene == 2:  # the three rising tones: left, middle, right, and then all of it
        third = st["step"] % 4
        if third < 3:
            one = (np.abs(x - 0.95 * (third - 1)) < 0.42) & front | one & ~front
    # each tone starts at the front and runs away down the sides
    far = 1.3 - z
    tone = lambda age, stay: (far < min(1.5, 0.5 + 4 * age)) * np.clip((stay - age) / 0.12, 0, 1) * (1 - 0.35 * min(1.0, age))
    if s.since < 3.5:  # one long flat tone first
        rgb += c["mint"] * ((one | two) * (far < min(1.5, 0.5 + 2 * s.since)) * 0.95)[:, None]
    else:
        rgb += c["mint"] * (one * tone(st["kick"], 0.62))[:, None]
        rgb += c["peach" if second else "blue"] * (two * tone(st["snare"], 0.75))[:, None]
        rgb += c["teal"] * (one * front * 0.45)[:, None]
    if second:
        if h.note and st["gap"] > 0.9:
            i = st["next"] % RINGS
            st["ring"][i], st["from"][i], st["gap"] = 0.0, (0.0, 0.0), 0.0
            st["next"] += 1
        rings(st, c, rgb, beats, 0.7)
    dist, _ = handset(st, 0.0, 0.0, st["turn"], 1.55)
    dist = np.where(front, dist, 9.0)
    rgb[dist < 0.05] = 0
    rgb += c["ice"] * np.clip(1.9 - np.abs(dist) / 0.06, 0, 1)[:, None]
    rgb *= s.light
