"""A conquered map. The front of the cube is one solid khaki block until a white blade flies across it and cuts it in
two; the halves pull apart on the kick, black between them, and the next blade cuts the pieces again. At the drop the
eight corners are rival countries in crimson, cobalt, amber and jade: every kick one of them attacks, every snare
somebody pushes back, and the white-hot borders lurch along the edges until crimson has taken the lot. Later the
blade itself rules, crimson one side and cobalt the other, then armies march up the posts in columns, then the map is
a wheel of wedges changing hands on the beat. The second drop starts with the blade.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Divide & Conquer - Noisia Remix", "artist": "What So Not/Noisia", "bpm": 172.0, "seconds": 229}
SWATCHES = {"khaki": "#c9a13c", "olive": "#5f7a1e", "crimson": "#ff0a24", "cobalt": "#1450ff", "amber": "#ff9c00",
            "jade": "#00d67c", "blade": "#f4f7ff"}
# 0 the war of the corners, 1 the blade rules, 2 marching columns, 3 the wheel of wedges
FIRST, AGAIN = (0, 1, 2, 3), (1, 0, 3, 2)
ANGLES = (0.0, 1.571, 0.785, 2.356, 1.1, 2.0)      # which way each new cut faces
# Corners are numbered right 4, up 2, front 1. Crimson holds the front bottom left, 1.
NATIONS = np.array([3, 0, 2, 1, 1, 2, 0, 3])
FALLS = (3, 5, 7, 2, 4, 0)                       # the order the corners are taken in


def setup(cube):
    x, y, z = np.clip(cube.xyz / 1.3, -1, 1).astype(np.float32).T
    q = np.stack((x, y, z), 1)
    axis = np.abs(q).argmin(axis=1)
    corner = (x > 0) * 4 + (y > 0) * 2 + (z > 0) * 1
    bit = np.array([4, 2, 1])[axis]
    low = corner & ~bit
    front = z > 0.8
    return {"hero": Hero("stab"), "score": Score(), "x": x, "y": y, "z": z, "front": front, "corner": corner,
            "low": low, "high": low | bit, "way": axis * 8 + low, "q": q[np.arange(cube.n), axis],
            "turn": np.arctan2(y, x) / (2 * np.pi) % 1.0,
            "deep": np.where(front, 1.0, np.where(z > 0.1, 0.55, 0.0)).astype(np.float32),
            "clock": 0.0, "kick": 0.0, "snap": 0.0, "hit": 0.0, "cuts": [], "cut": 0, "fly": 9.0, "gap": 0.0, "due": 0.0,
            "might": np.zeros(8), "line": np.zeros(24, np.float32), "blow": 0, "march": 0.0, "wheel": 0, "side": 1}


def paint(rgb, colour, light):
    rgb += colour * light.astype(np.float32)[:, None]


def across(st, angle):
    return st["x"] * np.float32(np.cos(angle)) + st["y"] * np.float32(np.sin(angle))


def sword(rgb, st, c, angle, power, stop=0.0):
    """The blade: a white bar that flies across the front in under a beat and leaves a short wake."""
    if st["fly"] < 1.6:
        there = min(stop, -1.5 + 3.4 * st["fly"]) if stop > -9 else 0
        d = across(st, angle) - np.float32(there)
        fade = min(1.0, (1.6 - st["fly"]) * 1.6)
        paint(rgb, c["blade"], ((np.abs(d) < 0.09) * 1.3 + (d < -0.09) * (d > -0.55) * 0.4 * (st["fly"] < 0.5)) * st["deep"] * fade * power)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    b = 0.0 if f.freeze else f.dt / s.span
    way = -1 if f.reverse else 1
    if f.discontinuity:
        st["cuts"], st["fly"], st["might"][:] = [], 9.0, 0
    alive = min(1.0, 3 * f.energy)
    busy = s.drive > 0.4
    show = s.storm > 0.4 and s.drops > 0
    kick = snap = False
    st["clock"] += b
    st["fly"] += b
    st["due"] += b
    st["kick"] *= np.exp(-b / 0.4)
    st["snap"] *= np.exp(-b / 0.4)
    st["hit"] = 1.0 if h.note else st["hit"] * np.exp(-b / 0.35)
    if s.drop:
        st["clock"], st["cuts"] = 0.0, []
        st["might"][:] = 0
    if (s.ear.kick or s.ear.beat) and busy:
        kick = st["kick"] < 0.4
        st["kick"] = 1.0
    if s.ear.snap and busy:
        snap = st["snap"] < 0.35
        st["snap"] = 1.0
    x, y, front = st["x"], st["y"], st["front"]

    if not show:
        # A new cut every two bars while the drums play, every four without them. After three the block heals.
        if st["due"] > (8 if busy else 16) and (snap or s.ear.beat or not busy):
            st["due"] = st["fly"] = 0.0
            if len(st["cuts"]) == 3:
                st["cuts"] = []
            st["cuts"].append(ANGLES[st["cut"] % 6])
            st["cut"] += 1
            st["gap"] = 0.0
        wide = (0.24 + 0.16 * st["kick"]) if busy else 0.30 + 0.08 * np.sin(st["clock"] * np.pi / 8)
        st["gap"] += (wide * (st["fly"] > 0.45) - st["gap"]) * (1 - np.exp(-b / 0.15))
        whole, piece = np.ones(len(x), bool), np.zeros(len(x), int)
        for i, angle in enumerate(st["cuts"]):
            d = across(st, angle)
            whole &= np.abs(d) > (st["gap"] if i == len(st["cuts"]) - 1 else wide)
            piece += d > 0
        odd = piece % 2 == (st["cut"] % 2)
        # The two sides answer each other: one swells on the kick, the other on the snare
        one = (0.42 + 0.60 * st["kick"] if busy else 0.50 + 0.3 * st["hit"]) * alive
        two = (0.10 + 0.95 * st["snap"] if busy else 0.22 + 0.5 * st["hit"]) * alive
        paint(rgb, c["khaki"], whole * odd * st["deep"] * one)
        paint(rgb, c["olive"], whole * ~odd * st["deep"] * two * 1.3)
        if st["cuts"]:
            # The last cut's faces glow with every stab
            face = np.abs(np.abs(across(st, st["cuts"][-1])) - st["gap"] - 0.05) < 0.06
            paint(rgb, c["blade"], face * st["deep"] * (0.25 + 0.8 * st["hit"]) * alive * (st["fly"] > 0.45))
            sword(rgb, st, c, st["cuts"][-1], alive)
        rgb *= np.float32(s.light)
        return

    again = s.drops > 1
    scene = (AGAIN if s.drops % 2 == 0 else FIRST)[int(s.scene) % 4]
    nations = (c["crimson"], c["cobalt"], c["amber"], c["jade"])
    if scene == 0:                                     # the war
        turn = st["clock"] % 32
        owner = NATIONS.copy()
        for i, fallen in enumerate(FALLS):
            if turn > 4 * (i + 1.5):
                owner[fallen] = 0
        might = st["might"]
        might *= np.exp(-b / 1.2)
        if kick:
            st["blow"] += 1
            might[(1, 7, 3, 5)[st["blow"] % 4]] += 1.3
        if snap:
            might[(5, 3, 7, 1)[st["blow"] % 4]] += 1.6
        goal = 0.80 * np.tanh(np.tile(might, 3) - might[(np.arange(24) % 8) | np.repeat((4, 2, 1), 8)])
        st["line"] += (goal - st["line"]).astype(np.float32) * np.float32(1 - np.exp(-b / 0.10))
        d = st["q"] - st["line"][st["way"]]            # how far past the border, + is the high corner's land
        mine = np.where(d < 0, st["low"], st["high"])
        flag = owner[mine]
        fight = owner[st["low"]] != owner[st["high"]]
        # Troops at the border and in the capital, supply lines hatched between
        dash = (np.abs(d) * 3.5 + st["march"]) % 1.0 < 0.5
        st["march"] -= way * b * 0.75
        full = np.where((np.abs(d) < 0.42) & fight | (np.abs(st["q"]) > 0.80), 1.0, dash * 0.55)
        light = full * np.where(front, 1.0, 0.10 + 0.6 * st["snap"] * (np.abs(d) < 0.42)) * (0.75 + 0.45 * st["kick"]) * alive
        for i, colour in enumerate(nations):
            paint(rgb, colour, light * (flag == i))
        paint(rgb, c["blade"], (np.abs(d) < 0.07) * fight * (0.7 + 0.6 * st["hit"]) * alive)
    elif scene == 1:                                   # the blade rules
        if snap or (s.ear.beat and st["fly"] > 4):
            st["fly"] = 0.0
            st["cut"] += 1
            st["side"] = -st["side"]
        angle = st["cut"] * 0.785 * way
        d = across(st, angle) * st["side"]
        gap = 0.08 + 0.24 * st["kick"]
        edge = np.clip(1.25 - 0.45 * np.abs(d), 0.6, 1)
        paint(rgb, c["crimson"], (d > gap) * edge * st["deep"] * 1.15 * alive)
        paint(rgb, c["amber"] if again else c["cobalt"], (d < -gap) * edge * st["deep"] * (0.65 + 0.7 * st["snap"]) * alive)
        paint(rgb, c["blade"], (np.abs(np.abs(d) - gap) < 0.06) * st["deep"] * (0.35 + 0.8 * st["hit"]) * alive)
        sword(rgb, st, c, angle, alive, 1.6)
    elif scene == 2:                                   # columns march up both posts and meet on the roof
        st["march"] += way * b * (0.35 + 0.9 * st["kick"])
        road = np.where(np.abs(x) > 0.8, (y + 1) / 2, np.where(y > 0, 1.0 + (1 - np.abs(x)) / 2, (np.abs(x) - 1) / 2))
        men = (road * 3.0 - st["march"]) % 1.0 < 0.40 + 0.20 * st["kick"]
        left = x < 0
        near = np.where(front, 1.0, 0.10 + 0.55 * st["snap"])
        light = men * near * (0.85 + 0.4 * st["kick"]) * alive
        paint(rgb, c["crimson"], light * left)
        paint(rgb, c["jade"], light * ~left)
        meet = front * (np.abs(x) < 0.10 + 0.55 * st["snap"]) * (y > 0.7)
        paint(rgb, c["blade"], meet * (0.4 + 0.8 * st["snap"]) * alive)
    else:                                              # the wheel of wedges
        if kick or snap:
            st["wheel"] += way
        part = (st["turn"] * 8 + st["wheel"]) % 8
        wedge = part.astype(int)
        split = np.abs(part % 1.0 - 0.5) < 0.44
        glow = st["deep"] * split * (0.65 + 0.55 * st["kick"]) * alive
        paint(rgb, c["crimson"], glow * (wedge % 4 == 0) * 1.1)
        paint(rgb, c["amber"], glow * (wedge % 4 == 2))
        paint(rgb, c["cobalt"], glow * (wedge % 4 == 1) * (0.05 + 1.1 * st["snap"]))
        paint(rgb, c["blade"], st["deep"] * ~split * (wedge % 2 == 0) * (0.2 + st["hit"]) * alive)
    if s.since < 2:                                    # the last cut falls: all the borders go white at once
        flash = np.exp(-s.since / 0.5)
        paint(rgb, c["blade"], ((np.abs(st["q"]) < 0.30) | (np.abs(st["q"]) > 0.92)) * np.where(front, 1.0, 0.6) * flash * alive)
    rgb *= np.float32(s.light)
