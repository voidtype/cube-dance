"""The exploded drawing of a V8. Seated, the engine is two tight stacks of bronze and plum parts in two
opposite corners of the cube, and nearly everything else is dark. On each lazy snare it comes further apart:
block, rings, rod and valve slide out along their own thin dotted lines, round the next corner of the frame,
and float there unbothered. After eight snares they glide home and seat with one fat click.

The drop is the bang in slow motion. The parts drift out past the ends of their lines, turn over once in
the light with a flash of bare metal, and come back to seat with the same click. Later the engine runs while
it's still in pieces, the six lines pumping in firing order. Each note of the lick is a spark down a line.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Score

API = 1
SONG = {"title": "Xxplosive", "artist": "Dr. Dre", "bpm": 169.0, "seconds": 215}
SWATCHES = {"bronze": "#ff8420", "copper": "#d8400c", "plum": "#7a1450", "bone": "#fff0d8", "smoke": "#2a0a2c"}
LINES = ((5, 1, 3), (5, 7, 6), (5, 4, 0), (2, 6, 4), (2, 0, 1), (2, 3, 7))  # all twelve edges, once each
FIRING = np.array([0, 4, 2, 3, 1, 5]) / 6
#        block  ring   ring   rod    valve
SIZE = np.array([0.19, 0.04, 0.04, 0.15, 0.065])
HOME = np.array([0.105, 0.235, 0.295, 0.41, 0.54])  # the middle of each part when it's seated
SLIDE = np.array([0.16, 0.48, 0.70, 1.02, 1.44])  # how far each one comes when it's fully apart
BINS = 480
LONG = 2.0


def setup(cube):
    lines = []
    for a, b, d in LINES:
        i, u = cube.route(a, b)
        j, v = cube.route(b, d)
        fresh = ~np.isin(j, i)
        i, u = np.concatenate((i, j[fresh])), np.concatenate((u, 1 + v[fresh]))
        lines.append((i, (u / LONG * (BINS - 1)).astype(int)))
    seats = np.asarray(cube.corner_xyz)[[5, 2]]
    away = np.min([np.linalg.norm(cube.xyz - s, axis=1) for s in seats], axis=0)
    return {"lick": Hero("lead", 300, 1100), "score": Score(), "away": away.astype(np.float32),
            "where": np.concatenate([i for i, _ in lines]),
            "bin": np.concatenate([k * BINS + b for k, (_, b) in enumerate(lines)]),
            "u": np.linspace(0, LONG, BINS, dtype=np.float32), "apart": 0.0, "step": 0, "gap": 9.0, "home": 0.0,
            "click": 9.0, "crank": 0.0, "bang": 99.0, "kind": 0, "scene": -1, "sparks": [], "next": 0,
            "flash": 0.0, "since_step": 0.0}


def smooth(x):
    x = float(np.clip(x, 0, 1))
    return x * x * (3 - 2 * x)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    lick = st["lick"]
    s = st["score"].follow(f, lick)
    ear, beats, u = s.ear, dt / s.span, st["u"]
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["sparks"].clear()
        st.update(apart=0.0, step=0, home=0.0, bang=99.0, scene=-1, kind=0, click=9.0)

    # --- what the engine is up to: 0 coming apart by snares, 1 the bang, 2 running in pieces
    if s.drop:
        st.update(scene=0, kind=1, bang=0.0, home=0.0, step=0, sparks=[])
    elif s.drops and s.scene != st["scene"]:
        st["scene"] = s.scene
        st["kind"] = (1, 2, 0, 2, 0)[s.scene % 5]
        st.update(step=0, home=0.0)
        if st["kind"] == 1:
            st["bang"] = 0.0
    kind = st["kind"]
    st["gap"] += beats
    st["click"] += beats
    st["bang"] += beats
    st["since_step"] += beats
    st["flash"] *= np.exp(-beats / 1.1)
    snare = ear.snap and st["gap"] > 2.6 and alive > 0.1
    if snare:
        st["gap"], st["flash"] = 0.0, 1.0
    if st["bang"] > 17 and kind == 1:
        kind = st["kind"] = 0
        st.update(step=0, home=0.0)

    turn, slow = 0.0, 2.0
    if kind == 1:
        b = st["bang"]
        goal = 0.35 + 1.0 * (1 - (1 - min(1.0, b / 9)) ** 2.2) if b < 10.5 else 1.35 * (1 - smooth((b - 10.5) / 4.8))
        turn = smooth((b - 4) / 6)
        slow = 0.25
        if b >= 15.3 and b - beats < 15.3:
            st["click"] = 0.0
    elif kind == 2:
        goal = 0.42
        st["crank"] += beats / 4
    else:
        if snare and st["home"] <= 0:
            st["step"] += 1
            st["since_step"] = 0.0
        if st["step"] >= 8 and st["since_step"] > 3 or st["since_step"] > 14 and st["step"]:
            st["home"], st["step"] = 4.0, 0
        goal = 0.13 * min(7, st["step"])
        if st["home"] > 0:
            goal, slow = 0.0, 0.8
            st["home"] -= beats
            if st["home"] <= 0:
                st["click"] = 0.0
    st["apart"] += (goal - st["apart"]) * (1 - np.exp(-beats / slow))
    apart = np.full(6, st["apart"])
    if kind == 2:
        apart = apart + 0.30 * np.sin(TAU * (st["crank"] + FIRING)) * min(1.0, s.drive + 0.3)

    # --- the parts, drawn on six straight lines and then bent on to the frame
    middle = HOME + np.maximum(apart, 0)[:, None] * SLIDE  # (lines, parts)
    half = SIZE / 2 * (0.40 + 0.60 * abs(np.cos(np.pi * turn)))
    gap = np.abs(u[None, :, None] - middle[:, None, :])
    part = np.clip((half - gap) * 70, 0, 1)
    hit, thump = st["flash"], ear.thump
    bright = np.array([0.62 + 0.38 * thump, 0.6, 0.6, 0.6 + 0.15 * thump, 0.55 + 0.45 * hit]) * alive
    bright = np.minimum(1.0, bright + 0.5 * np.exp(-st["bang"] / 2.5))
    metal = np.stack((c["bronze"], c["copper"], c["copper"], c["plum"] * 1.3, c["bone"]))
    bare = np.sin(np.pi * turn) ** 2
    metal = metal + (c["bone"] - metal) * bare
    table = part @ (metal * bright[:, None])
    outer = middle[:, -1:]
    dots = ((u * 17) % 1.0 < 0.12) & (u < outer) & (u > 0.05)
    table += (dots * (1 - part.max(axis=2)) * 0.42 * alive)[..., None] * c["bronze"]

    # --- sparks: one for each note of the lick, down the next line
    if lick.note and alive > 0.1:
        for k in (st["next"] % 3, 3 + st["next"] % 3):
            st["sparks"].append([k, 0.0])
        st["next"] += 1
        st["sparks"] = st["sparks"][-8:]
    spark = np.zeros((6, BINS), np.float32)
    for one in st["sparks"]:
        one[1] += beats * 0.75
        behind = one[1] - u
        spark[one[0]] = np.maximum(spark[one[0]], ((behind > 0) & (behind < 0.13)) * np.clip(2.2 - one[1], 0, 1))
    st["sparks"] = [one for one in st["sparks"] if one[1] < 2.2]

    # --- smoke round the seats, the shock of the bang, and the click
    away = st["away"]
    puff = np.clip(1 - away / (0.45 + 0.4 * ear.rumble), 0, 1)
    rgb += c["smoke"] * (puff * np.float32(0.6 * alive))[:, None]
    if st["bang"] < 5:
        front = 0.15 + 0.62 * st["bang"]
        shell = (away < front) & (away > front - 0.34)
        rgb += c["copper"] * (shell * np.float32(0.95 * (1 - st["bang"] / 5)))[:, None]
    if st["click"] < 2.5:
        fat = (away < 1.05) * np.float32(np.exp(-st["click"] / 0.7) * alive)
        rgb += c["bone"] * (fat * 0.9)[:, None]
    rgb *= s.light
    table = table * s.light + spark[..., None] * c["bone"] * (alive * s.hero_light)
    flat = table.reshape(-1, 3)[st["bin"]].astype(rgb.dtype)
    engine = np.zeros_like(rgb)
    engine[st["where"]] = flat  # corners belong to more than one line; the last one drawn has them
    np.maximum(rgb, engine, out=rgb)
