"""Jogging round the inside of a space station. The front square of the cube is the ring: one easy
sand-coloured runner goes round it, up the wall and across the ceiling, and pale mint lockers open as he
comes by and close behind him. No hurry and no floor.

When the drums start it lets go of up and down. The runner hangs dead still, feet going, and the whole ring
of lockers pours past him the other way. Every kick is a footfall that runs out both ways round the ring and
meets on the far side. Every snare is a red hoop shot down the tunnel at the crowd. Each new scene moves him:
the ceiling, a ring that splits and flows round him on both sides, then two runners facing each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Running", "artist": "Calibre", "bpm": 174.0, "seconds": 359}
SWATCHES = {"sand": "#ffbe78", "dust": "#ff8a2a", "mint": "#7dffc4", "red": "#ff2a18", "lamp": "#f4fff4"}
LOCKERS = 12


def setup(cube):
    at = Place(cube)
    x, y = at.x, at.y
    # Round the ring, clockwise from its top left corner, 0 to 1. The rails that run back stay at their corner.
    flat = np.abs(y) >= np.abs(x)
    u = np.where(flat, np.where(y > 0, (x + 1) / 8, 0.5 + (1 - x) / 8),
                 np.where(x > 0, 0.25 + (1 - y) / 8, 0.75 + (y + 1) / 8)) % 1.0
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": at, "u": u.astype(np.float32),
            "front": (at.z > 0.72).astype(np.float32), "back": (at.z < -0.72).astype(np.float32),
            "spot": 0.62, "turn": 0.0, "speed": 0.0, "steps": [], "hoops": [], "foot": 0,
            "spin": 0.0, "open": np.zeros(LOCKERS), "wide": 0.0, "loose": False}


def _gap(u, spot):
    return np.abs((u - spot + 0.5) % 1.0 - 0.5)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g, u = st["hero"], st["at"], st["u"]
    s = st["score"].follow(f, h)
    ear, beats, front, back = s.ear, dt / s.span, st["front"], st["back"]
    if f.discontinuity:
        st["steps"], st["hoops"] = [], []
        st.update(wide=0.0, spin=0.0, loose=False)
    alive, drive = min(1.0, 3 * f.energy), s.drive
    hush = float(np.clip(s.togo / 8, 0.2, 1))  # the ring runs down before a drop
    # A bare intro is his alone. The station lets go when the weight first lands.
    st["loose"] = st["loose"] or s.drops > 0 or ear.drop or s.opened >= 200
    st["spin"] += (float(drive > 0.5 and st["loose"]) - st["spin"]) * (1 - np.exp(-beats / 0.8))
    spin = st["spin"]  # 0 he runs, 1 the station does
    if s.drop:
        st["wide"] = 1.0
    st["wide"] *= np.exp(-beats / 40)
    scene = (s.scene + max(0, s.drops - 1)) % 4 if s.drops else 0
    home = 0.125 if scene == 1 else 0.625

    # --- where he is ---
    ahead = (home - st["spot"] + 0.5) % 1.0 - 0.5
    st["spot"] = (st["spot"] + beats * (1 - spin) / 16 + ahead * spin * (1 - np.exp(-beats / 0.6))) % 1.0
    way = 1 if scene == 1 else -1
    st["turn"] = (st["turn"] + way * beats * spin * hush / 8) % 1.0
    spot = st["spot"]
    if ear.beat:
        st["foot"] ^= 1
        if drive > 0.4:
            st["steps"] = st["steps"][-2:] + [0.0]
    if ear.snap and drive > 0.4 and st["loose"] and (not st["hoops"] or st["hoops"][-1] > 0.8):
        st["hoops"] = st["hoops"][-2:] + [0.0]
    st["steps"] = [v + beats for v in st["steps"] if v < 1.3]
    st["hoops"] = [v + beats for v in st["hoops"] if v < 1.4]

    # --- the lockers ---
    split = scene == 2 and spin > 0.5
    ring = _gap(u, spot) * way * -1 + st["turn"] if split else u - st["turn"]
    place = ring % 1.0 * LOCKERS
    which = place.astype(int) % LOCKERS
    door = place % 1.0
    if h.note:  # the voice throws one open
        st["open"][int((home + 0.5 - st["turn"]) % 1.0 * LOCKERS + 3 * st["foot"]) % LOCKERS] = 1.0
    st["open"] *= np.exp(-beats / 2.0)
    leaf = (door > 0.10) & (door < 0.62 + 0.26 * st["wide"] + 0.10 * ear.rumble)
    kept = np.where(which % 3 == 2, 0.0, 1.0)  # every third one is shut
    near = np.clip(1.25 - _gap(u, (spot - 0.05) % 1.0) * 6.5, 0, 1)
    still = leaf * (0.07 + 0.55 * near + 0.5 * st["open"][which]) * (1 - spin)
    pour = leaf * np.maximum(kept * (0.42 + 0.20 * ear.rumble + 0.26 * st["wide"]), st["open"][which] * 0.9) * spin * drive
    rgb += c["mint"] * ((still + pour) * front * hush)[:, None]
    # The far end of the station turns against it, dim and half as full
    far = (u + st["turn"]) % 1.0 * LOCKERS
    rgb += c["mint"] * ((far.astype(int) % 3 == 0) * (far % 1.0 > 0.12) * back * (0.06 + 0.34 * spin * drive) * hush)[:, None]

    # --- a footfall runs round both ways, a snare comes down the tunnel ---
    gap = _gap(u, spot)
    twin = scene == 3 and spin > 0.5
    if twin:
        gap = np.minimum(gap, _gap(u, (spot + 0.5) % 1.0))
    reach = 0.25 if twin else 0.5
    for age in st["steps"]:
        edge = np.clip(1.6 - np.abs(gap - reach * age) * 60, 0, 1)
        rgb += c["dust"] * (edge * front * drive * (1 - 0.45 * age) * 0.95)[:, None]
    for age in st["hoops"]:
        edge = np.clip(1.5 - np.abs(g.z + 1.0 - 2.0 * age) * 5, 0, 1)
        rgb += c["red"] * (edge * drive * hush * 0.95)[:, None]
    rgb *= alive * s.light

    # --- the runner, last ---
    show = alive * s.hero_light
    body = np.clip((0.040 - gap) * 90, 0, 1)
    side = ((u - spot + 0.5) % 1.0 - 0.5) * (1 if st["foot"] else -1)
    foot = (side > 0.048) & (side < 0.078)
    tail = np.clip(1 - ((spot - u) % 1.0) / 0.16, 0, 1) ** 2 * (1 - spin) * 0.5
    man = np.maximum(np.maximum(body, foot * 0.8), tail)
    rgb *= (1 - 0.9 * np.maximum(body, foot) * front * s.hero_light)[:, None]
    rgb += (c["sand"] * 0.5 + c["lamp"] * 0.5) * (man * front * (0.85 + 0.45 * h.level) * show)[:, None]
    rgb += c["sand"] * (body * (g.z > -0.2) * (1 - front) * 0.45 * show)[:, None]
