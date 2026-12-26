"""A room full of everything except him. The frame swarms with mustard specks, but at one front post
stands an upright box of perfect dark, the size of a man, that answers no calls.

Each kick sends a crowd of specks at him and each clap reshuffles them. When the voice calls, two
lilac bars run at him along the frame like a phone ringing, and stop dead at his edges. In a
breakdown the room empties until little but his outline is left. On the drop the box gets up and
walks, a tilting step a beat, across the front and out of the side, and solid gold slams into each
place where he isn't any more. Eight bars later he's back at the other post, still not in.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "He Not In (Vandalism Vocal Mix)", "artist": "Chicken Lips", "bpm": 129, "seconds": 392}
SWATCHES = {"mustard": "#c98a00", "ochre": "#7d4300", "gold": "#ffc010", "lilac": "#b46cff"}
WIDE, TALL = 0.44, 0.62  # half his width, and how high his head comes (metres from the middle)


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    # Specks: little cubes of space, so neighbouring strips light together
    cell = np.floor((cube.xyz + 2.0) / 0.13).astype(int)
    _, cell = np.unique(cell @ np.array([10000, 100, 1]), return_inverse=True)
    cell = cell.ravel()
    many = int(cell.max()) + 1
    front = z > 0.9
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "x": x, "y": y, "front": front,
            "deep": 0.75 - z, "cell": cell, "roll": cube.rng.random(many).astype(np.float32),
            "hue": (cube.rng.random(many) < 0.4)[cell], "rng": np.random.default_rng(7),
            "fast": 0.0, "slow": 0.0, "since": 999.0, "clock": 0.0, "home": -1.0, "man": -1.08, "to": -1.08,
            "lean": 0.0, "leanto": 0.0, "side": 1.0, "rush": 9.0, "calls": [], "gone": [], "steps": 0, "busy": 0.0, "scene": -1}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    x, y, front = st["x"], st["y"], st["front"]
    if f.discontinuity:
        st["calls"].clear(), st["gone"].clear()
        st.update(fast=0.0, slow=0.0, since=999.0, clock=0.0, to=1.08 * st["home"], man=1.08 * st["home"], leanto=0.0)

    # --- the weight coming back counts as a drop, whether or not a deck says so
    wave = f.audio.wave
    loud = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.audio.level * 0.3
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-dt / 0.25))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-dt / 5.0))
    st["clock"] += beats
    st["since"] = min(999.0, st["since"] + beats)
    swell = ear.beat and st["clock"] > 40 and st["fast"] > 1.22 * st["slow"] and st["slow"] > 0.02
    if (s.drop or swell) and st["since"] > 24 and st["clock"] > 8:
        st["since"], st["steps"] = 0.0, 0
        st["side"] = -st["home"]
        st["gone"] = [[st["man"], 0.0]]
    walking = st["since"] < 32 or st["since"] < 900 and int(st["since"]) // 32 % 3 == 2 and s.drive > 0.6
    st["busy"] += (s.drive - st["busy"]) * (1 - np.exp(-beats / (0.3 if s.drive > st["busy"] else 1.5)))
    alive = min(1.0, 4 * f.energy)

    # --- the man: at his post, or a step a beat across the front and round again
    if walking:
        if ear.beat:
            st["steps"] += 1
            st["to"] += 0.48 * st["side"]
            st["leanto"] = 0.2 if st["steps"] % 2 else -0.2
            st["gone"] = (st["gone"] + [[st["man"], 0.0]])[-3:]
        if abs(st["to"]) > 2.3:  # out of one side, and back in at it later the other way
            st["side"] = -np.sign(st["to"])
            st["to"] = 2.2 * np.sign(st["to"])
    else:
        if st["scene"] != int(st["clock"]) // 64 or abs(abs(st["to"]) - 1.08) > 0.01:
            st["home"] = -st["home"]
            st["to"], st["leanto"] = 1.08 * st["home"], 0.0
        st["scene"] = int(st["clock"]) // 64
    st["man"] += (st["to"] - st["man"]) * (1 - np.exp(-beats / 0.16))
    st["lean"] += (st["leanto"] - st["lean"]) * (1 - np.exp(-beats / 0.16))
    u = np.abs(x - st["man"] - st["lean"] * (y + 1.3))
    gap = np.maximum(np.maximum(u - WIDE, y - TALL), st["deep"])  # to his nearest side, negative inside him

    # --- the room: specks, thicker where a kick is driving them at him
    if ear.beat:
        st["rush"] = 0.0
    st["rush"] += beats
    roll = st["roll"]
    if ear.snap:
        some = st["rng"].random(len(roll)) < 0.4
        roll[some] = st["rng"].random(int(some.sum()))
    drop = np.exp(-st["since"] / 24) if st["since"] < 900 else 0.0
    thick = 0.17 + 0.2 * st["busy"] + 0.18 * drop * st["busy"]
    tide = np.abs(gap - 2.4 * (1 - min(1.0, st["rush"])) ** 1.5) < 0.3
    room = thick * np.where(front, 1.0, 0.36) + tide * (0.12 + 0.5 * st["busy"]) * np.where(front, 1.0, 0.4)
    speck = roll[st["cell"]] < room
    glow = (0.32 + 0.4 * st["busy"] + 0.28 * drop * st["busy"]) * alive
    rgb += (speck & ~st["hue"])[:, None] * c["mustard"] * glow
    rgb += (speck & st["hue"])[:, None] * np.where(tide[:, None], c["gold"], c["ochre"]) * glow

    # --- gold slams into the places he's left
    for ghost in st["gone"]:
        ghost[1] += beats
        hole = (np.abs(x - ghost[0]) < WIDE * min(1.0, 0.3 + 2.5 * ghost[1])) & (y < TALL) & front
        rgb[hole] = np.maximum(rgb[hole], c["gold"] * (max(0.0, 1 - ghost[1] / 3.0) * alive))
    st["gone"] = [g for g in st["gone"] if g[1] < 3]

    # --- everyone pressed up against his outline, and nothing at all inside it
    rim = (gap > 0) & (gap < 0.27) & front
    rgb[rim] = c["gold"] * ((0.55 + 0.45 * ear.thump * st["busy"]) * max(0.3, alive))
    rgb *= s.light

    # --- the calls: two lilac bars run at him and stop dead
    if h.note and (not st["calls"] or st["calls"][-1] > 0.9):
        st["calls"] = (st["calls"] + [0.0])[-3:]
    st["calls"] = [a + beats for a in st["calls"] if a < 2.6]
    for a in st["calls"]:
        far = 2.5 * max(0.0, 1 - a / 0.9)
        bright = min(1.0, max(0.0, (2.6 - a) / 1.2)) * s.hero_light
        ring = (gap > far) & (gap < far + 0.62) & ((gap < far + 0.24) | (gap > far + 0.38)) & (st["deep"] < 1.2)
        rgb[ring] = c["lilac"] * bright
    rgb[gap <= 0] = 0
