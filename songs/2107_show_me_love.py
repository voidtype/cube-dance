"""Psyche breaks the one rule: in total dark she brings a small oil lamp up to see who has been sleeping there.
Wherever its honey light reaches there's the edge of a white wing, and along the floor a rose glow breathes with
the bass. One hot drop of oil falls down the front posts, lands, and the wings snap open wall to wall.

The organ is the hero. Every stab beats the great pair of white wings on the front: their feathers fan out from
the middle of the floor, up both posts and over the top, then settle until the next one, and her hand shakes.
Claps spill oil down the posts and the kick swells the lamp. Every eight bars he hushes for two beats while a
drop falls, then the scene turns: both wings together, one wing answering the other, two lamps hunting in the
dark for feathers, and last the feathers streaming up and out of the roof."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Show Me Love", "artist": "Robin S", "bpm": 120.26, "seconds": 252}
SWATCHES = {"honey": "#ff9d1e", "flame": "#ffe2a0", "wing": "#f3f1ff", "dusk": "#6f63d8", "rose": "#ff2f68"}


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T
    back = 1.3 - np.minimum(z, 1.3)
    # The fan of the wings: 0 straight down from the shoulders, pi straight up. They sweep back along the sides.
    fan = np.arctan2(np.abs(x) + 0.35 * back, -(y + 0.15)).astype(np.float32)
    feather = fan / 0.19
    rib = feather - np.floor(feather)
    return {"hero": Hero("stab", 260, 1500), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
            "fan": fan, "quill": (rib < np.where(z > 0.95, 0.62, 0.42)).astype(np.float32), "left": x < 0, "back": back / 2.6,
            "near": np.where(z > 0.95, 1.0, np.where(z > -0.95, 0.6, 0.38)).astype(np.float32),
            "edge": (z > 0.95) & (np.abs(x) > 0.95), "floor": (z > 0.95) & (y < -0.95),
            "open": np.array([0.5, 0.5]), "goal": np.array([0.5, 0.5]), "late": np.array([0.5, 0.5]),
            "drops": [], "notes": 0, "shake": 0.0, "clock": 0.0, "stream": 0.0, "breath": 0.0, "hush": 1.0,
            "claps": 0, "last": -1, "bloom": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, float(f.dt / s.span)
    thump, drive, level = float(ear.thump), float(s.drive), float(h.level)
    if f.discontinuity:
        st["drops"].clear()
    alive = float(min(1.0, 3 * f.energy))
    st["clock"] += beats
    x, y, near = st["x"], st["y"], st["near"]

    dark = s.drops == 0 and s.opened < 72       # she's still on the stairs
    count = (ear.beats - s._began) % 32 if not dark else 0
    scene = s.scene % 4 if s.drops else 0
    hushed = not dark and s.since > 8 and count >= 30
    if hushed and st["last"] != s.scene:        # one drop of oil, falling
        st["last"] = s.scene
        st["drops"] += [[0.0, -1, 2.0], [0.0, 1, 2.0]]
    if dark and s.togo < 3 and not st["drops"]:
        st["drops"] += [[0.0, -1, 3.0], [0.0, 1, 3.0]]
    was = st["hush"]
    st["hush"] = float(was + ((0.16 if hushed else 1.0) - was) * (1 - np.exp(-beats / 0.1)))
    turned = was < 0.3 and not hushed

    # --- the organ beats the wings --------------------------------------------------------------------------
    if h.note:
        st["notes"] += 1
        st["shake"] = 1.0
        both = scene != 1
        for i in (0, 1):
            if both or st["notes"] % 2 == i:
                st["goal"][i] = 3.3
    if s.drop or turned:
        st["goal"][:] = 3.3
        st["bloom"] = 1.0
    rest = 0.5 if dark or hushed else (0.7 if scene == 1 else 1.15)
    st["goal"] += (rest - st["goal"]) * (1 - np.exp(-beats / 1.1))
    st["open"] += (st["goal"] - st["open"]) * (1 - np.exp(-beats / 0.10))
    st["late"] += (st["open"] - st["late"]) * (1 - np.exp(-beats / 0.5))   # the wing tips trail behind
    st["shake"] *= float(np.exp(-beats / 0.35))
    st["bloom"] *= float(np.exp(-beats / 3.0))

    reach = np.where(st["left"], *st["open"].astype(np.float32))
    tail = np.where(st["left"], *st["late"].astype(np.float32))
    reach = reach + (tail - reach) * np.minimum(1, 1.3 * st["back"])
    fan = st["fan"]
    quill = st["quill"]
    if scene == 3:          # they come loose and stream up out of the roof
        st["stream"] += beats * (0.5 + 1.2 * thump)
        run = fan / 0.38 - st["stream"]
        quill = ((run - np.floor(run)) < 0.48).astype(np.float32)
    wing = np.clip((reach - fan) * 14, 0, 1) * np.clip((fan - reach + 1.3) * 5, 0, 1)
    tip = np.clip(1.5 - np.abs(reach - 0.09 - fan) / 0.10, 0, 1)

    # --- her lamp ---------------------------------------------------------------------------------------------
    t = st["clock"]
    jog = 0.12 * st["shake"] * float(np.sin(40 * t))
    if dark:                # coming up the stairs
        up = -1.35 + 2.1 * min(1.0, s.opened / 28)
        spots = [(0.95 * np.sin(0.30 * t) + jog, up)]
        size = 0.5 + 0.10 * thump
    else:
        spots = [(1.15 * np.sin(np.pi * t / 8) + jog, 0.95 * np.cos(np.pi * t / 5.3))]
        if scene == 2:
            spots.append((-spots[0][0], -spots[0][1]))
        size = (0.95 if scene == 2 else 0.55) + 0.24 * thump * drive
    lamp = np.zeros_like(y)
    for px, py in spots:
        far = np.sqrt(np.square(x - float(px)) + np.square(y - float(py)) + 0.5 * np.square(st["z"] - 1.25))
        lamp = np.maximum(lamp, np.clip((size - far) * 7, 0, 1) * (0.45 + 0.55 * np.clip(1.2 - far / size, 0, 1)))

    seen = 0.0 if dark else 0.10 if scene == 2 else 1.0
    power = seen * (0.34 + 0.40 * level + 0.35 * st["bloom"]) * st["hush"]
    white = wing * quill * near * alive
    show = white * power + white * lamp * (1.0 if scene == 2 or dark else 0.4)
    rgb += c["dusk"] * (white * power * (1 - 0.6 * level) * 0.5)[:, None]
    rgb += c["wing"] * (show + tip * near * alive * power * 0.8)[:, None]
    rgb += c["honey"] * (lamp * near * alive * (0.55 if dark else 0.85) * st["hush"] * (1 - 0.7 * wing * quill * seen))[:, None]

    # --- who's asleep there: a rose glow along the floor, breathing with the bass --------------------------------
    st["breath"] += (float(ear.rumble) - st["breath"]) * float(1 - np.exp(-beats / 0.2))
    width = 0.35 + 1.1 * st["breath"] * (0.4 if dark else 1.0)
    body = np.clip((width - np.abs(x)) * 9, 0, 1) * st["floor"]
    rgb += c["rose"] * (body * alive * st["hush"] * (0.22 if dark else 0.45 + 0.45 * thump * drive))[:, None]
    rgb *= float(s.light)

    # --- hot oil, down the front posts -------------------------------------------------------------------------
    if ear.snap and not dark and not hushed:
        st["claps"] += 1
        st["drops"] = st["drops"][-5:] + [[0.0, 1 if st["claps"] % 2 else -1, 1.0]]
        if scene in (0, 3):
            st["drops"].append([0.0, -st["drops"][-1][1], 1.0])
    for drop in st["drops"]:
        drop[0] += beats / drop[2]
        at = 1.35 - 2.7 * drop[0] ** 2
        gap = y - float(at)
        bead = np.clip((0.13 - np.abs(gap)) * 20, 0, 1) + 0.5 * np.clip(1 - gap / 0.6, 0, 1) * (gap > 0)
        bead = np.minimum(1, bead) * st["edge"] * (x * drop[1] > 0)
        rgb *= (1 - 0.8 * bead)[:, None]
        rgb += (c["honey"] * 0.7 + c["flame"] * 0.4) * (bead * alive)[:, None]
    st["drops"] = [d for d in st["drops"] if d[0] < 1.05]
