"""A tandoor seen from the rim. The cube is a black clay pit: cracked coals glow only at the bottom and heave
up the walls on every kick, with a strip of cool daylight on the rim above. Each stab and clap slaps a pale
disc of dough on the wall, where it blisters, browns and gets hooked out over the top. Before a drop a lid
slides down and shuts the daylight out. The drop hurls it off, a steel ring flying up the posts with the
heat behind it: tongues climb the walls and a white-hot column hits the middle of the floor and the rim.
Every other scene the cook drops in skewers, and the posts become turning rows of pepper, paneer and coal-red meat.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Deep Down Inside (Original Mix)", "artist": "My Digital Enemy", "bpm": 126.0, "seconds": 320}
SWATCHES = {"coal": "#ff2a00", "flame": "#ff7a08", "hot": "#ffd890", "dough": "#fff0cf", "char": "#4a1602",
            "day": "#8fc4ff", "steel": "#e4f2ff", "green": "#3fe010", "red": "#ff0a14", "paneer": "#fff2d0"}
# where the dough is slapped, seen from the front, in the order the cook works
SPOTS = np.array([(-1.22, 0.28), (1.22, 0.28), (0.0, 1.24), (-1.22, 1.22), (1.22, 1.22)], np.float32)
ORDER = (0, 1, 2, 4, 3, 1, 0, 2, 3, 4)


def setup(cube):
    # The crowd looks at the front wall. Behind it only the coals are lit, and the rails fade into the dark
    X, Y, Z = np.abs(cube.xyz[:, 0]), cube.xyz[:, 1], cube.xyz[:, 2]
    use = np.flatnonzero((Z > 0.45) | (Y < -0.95))
    x, y, z = cube.xyz[use].T.astype(np.float32)
    front = np.clip((z - 0.5) / 0.4, 0, 1).astype(np.float32)
    # Coals: lumps about a hand wide, each with its own mood
    lump = (np.floor(x / 0.13) * 7 + np.floor(y / 0.11) * 31 + np.floor(z / 0.17) * 57).astype(int) % 997
    return {"hero": Hero("stab"), "score": Score(), "use": use, "x": x, "y": y, "front": front,
            "lump": cube.rng.random(997).astype(np.float32)[lump], "mood": (cube.rng.random(997) * 6.28).astype(np.float32)[lump],
            "blister": cube.rng.random(997).astype(np.float32)[lump],
            "gap": [np.hypot(np.hypot(x - a, y - b), np.maximum(1.0 - z, 0) * 1.2).astype(np.float32) for a, b in SPOTS],
            "post": (np.abs(x) > 0.95) & (np.abs(y) < 0.95), "rim": (y > 0.95) & (z > 0.95), "floor": y < -0.95,
            "age": np.full(5, 99.0), "life": np.full(5, 5.0), "next": 0, "wait": 0.0,
            "heave": 0.0, "burn": 0.0, "rise": 0.0, "lid": 0.0, "off": 9.0, "turn": 0.0, "dunk": 0.0, "column": 0.0}


def paint(rgb, much, col):
    rgb *= (1 - much)[:, None]
    rgb += much[:, None] * col


def render(f, whole):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, drive = s.ear, f.dt / s.span, s.drive
    x, y, front, lump = st["x"], st["y"], st["front"], st["lump"]
    rgb = np.zeros((len(x), 3), np.float32)
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))
    if f.discontinuity:
        st["age"][:] = 99
        st.update(off=9.0, lid=0.0, heave=0.0, column=0.0)
    if s.drop:
        st["off"], st["lid"], st["column"] = 0.0, 0.0, 1.0
        st["age"][:] = 99
    st["off"] += beats
    st["wait"] -= beats
    storm = s.storm
    skewers = storm > 0.55 and s.scene % 2 == 1
    alive = min(1.0, 0.4 + 2 * f.energy)

    # --- coals, heaving up the wall on the kick
    if ear.beat:
        st["heave"] = 1.0
        st["dunk"] = 1.0
        if drive > 0.4:
            st["column"] = max(st["column"], 0.55 + 0.45 * storm)
    st["heave"] *= np.exp(-beats / 0.45)
    st["dunk"] *= np.exp(-beats / 0.25)
    st["column"] *= np.exp(-beats / (2.5 if st["off"] < 4 else 0.5))
    st["burn"] += beats * (0.25 + 0.5 * drive)
    top = -0.98 + 0.12 * ear.rumble + drive * (0.06 + 0.45 * st["heave"]) + 0.45 * storm * st["heave"]
    glow = 0.5 + 0.5 * np.sin(st["mood"] + st["burn"] * (1 + lump))
    alight = np.clip((top + 0.30 * (lump - 0.5) - y) / 0.05, 0, 1) * (lump > 0.14)
    alight *= (0.30 + 0.70 * glow) * (0.38 + 0.32 * drive + 0.30 * st["heave"]) * (0.20 + 0.80 * front)
    rgb += alight[:, None] * (c["coal"] * (1 - 0.6 * glow)[:, None] + c["flame"] * (0.6 * glow)[:, None])

    # --- tongues of heat climbing the walls, and the column up the middle
    st["rise"] += beats * (0.35 + 0.5 * st["heave"]) * (0.4 + 0.6 * drive)
    if storm > 0.05 and not skewers:
        lick = (y * 0.75 - st["rise"] + 0.16 * np.sin(5 * x + st["burn"])) % 1.0
        tongue = np.clip((0.40 + 0.14 * st["heave"] - lick) / 0.05, 0, 1) * st["post"] * front * storm
        rgb += (tongue * (0.60 + 0.40 * st["heave"]))[:, None] * (c["flame"] * lick[:, None] * 1.6 + c["coal"] * 0.7)
    wide = 0.12 + 0.85 * st["column"]
    if drive > 0.3:
        blaze = np.clip((wide - np.abs(x)) / 0.05, 0, 1) * front * st["column"] * (st["floor"] + st["rim"] * storm)
        paint(rgb, blaze * 0.95, c["hot"] * (0.55 + 0.45 * storm))

    # --- daylight on the rim, until the lid shuts it out
    near = np.clip(1 - (s.togo - 1) / 7, 0, 1) if s.togo < 90 and s.since > 19 else 0.0
    st["lid"] = near if near > st["lid"] else ease(st["lid"], near, 1.0)
    day = st["rim"] * (0.42 - 0.22 * drive) * (1 - 0.55 * storm) * (np.abs(x) > 1.35 * st["lid"])
    rgb += (day * (0.8 + 0.2 * np.sin(2 * x + st["burn"])))[:, None] * c["day"]

    # --- skewers: chunks on the posts, plunged in on the beat and turning
    if skewers:
        st["turn"] += beats * 0.12
        down = y + 0.42 * st["dunk"] * np.where(x > 0, 1, -1) * (1 if s.drops % 2 else -1) + st["turn"] * 1.3
        n = np.floor(down / 0.36)
        inside = np.abs(down / 0.36 - n - 0.5) < 0.36
        kind = (n + (x > 0) * 2).astype(int) % 4
        table = np.stack((c["red"], c["paneer"], c["green"], c["flame"]))
        chunk = inside * st["post"] * front * (0.55 + 0.45 * st["heave"]) * storm
        rgb *= (1 - chunk)[:, None]
        rgb += chunk[:, None] * table[kind]
        rgb += (~inside * st["post"] * front * 0.35 * ear.crack)[:, None] * c["steel"]

    hold = 1 - 0.55 * np.clip((14 - s.togo) / 9, 0, 1) if s.since > 19 else 1.0
    # The lid: a dark edge coming down the wall
    edge = 1.45 - 2.3 * st["lid"]
    shut = np.where(y > edge, 0.25, 1.0) if st["lid"] > 0.01 else 1.0
    rgb *= (s.light * hold * alive * shut)[:, None] if np.ndim(shut) else s.light * hold * alive
    if 0.01 < st["lid"]:
        rgb += ((np.abs(y - edge) < 0.07) * front * 0.7 * s.hero_light)[:, None] * c["steel"]
    # Thrown off: it flies up, tipping as it goes
    if st["off"] < 2.2:
        flying = -1.35 + 2.4 * st["off"] + 0.35 * st["off"] * x
        rgb += ((np.abs(y - flying) < 0.20) * front)[:, None] * c["steel"]

    # --- dough. A stab or a clap slaps one on, it blisters, then it's hooked out over the rim
    st["age"] += beats
    hit = h.note or ear.snap
    if hit and st["wait"] <= 0 and alive > 0.5 and st["off"] > 0.8:
        for _ in range(5):
            k = ORDER[st["next"] % 10]
            st["next"] += 1
            if not (skewers and k < 2):   # the posts are taken
                break
        st["age"][k], st["life"][k] = 0.0, (2.6 if storm > 0.5 else 3.2 if drive > 0.5 else 7.0)
        st["wait"] = 0.70 if storm > 0.5 else 1.6 if drive > 0.5 else 2.8
    for k in range(5):
        age, life = st["age"][k], st["life"][k]
        if age > life + 0.6:
            continue
        slap = np.exp(-age / 0.22)
        gone = np.clip((age - life) / 0.6, 0, 1)
        size = (0.46 + 0.20 * slap + 0.05 * h.level) * (1 - 0.9 * gone)
        dough = np.clip((size - st["gap"][k]) / 0.04, 0, 1)
        done = min(1.0, age / life)
        burnt = np.clip((done * 0.55 - st["blister"]) / 0.12, 0, 1)
        shine = (0.55 + 0.38 * max(slap, 0.6 * h.level)) * s.hero_light * (0.5 + 0.5 * hold) * alive
        rgb *= (1 - dough)[:, None]
        rgb += (dough * shine * (1 - burnt))[:, None] * c["dough"] + (dough * shine * burnt)[:, None] * c["char"]
        if 0 < gone < 1:   # the hook: a hard white streak going up and out
            at = SPOTS[k]
            hook = (np.abs(x - at[0]) < 0.30) * (y > at[1] - 0.2) * (y < at[1] + 1.6 * gone) * front
            rgb += (hook * 0.8 * (1 - gone))[:, None] * c["steel"]
    whole[st["use"]] += rgb
