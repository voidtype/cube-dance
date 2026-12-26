"""One sunflower that won't face the sun. Heavy yellow heads sit along the rails and posts, each lit only
on the side it faces, and they all lean and turn together after a pale light crossing the roof. One of them,
the big one on the front left post, keeps looking at you, and opens with every word of the voice. At the
drop the sun stops, puzzled, and the look goes round the field: head after head swings about to see what it's
staring at, brown eyes ringed wide with gold. In later drops they peek and look away in pairs, sway in
canon, and in the end the sun climbs down and walks round the rails to join them.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "adore u (Original Mix)", "artist": "Obongjayar, Fred again..", "bpm": 124.0, "seconds": 220}
SWATCHES = {"petal": "#ffb000", "base": "#ff5a00", "brown": "#8a2600", "leaf": "#1f8a12", "sun": "#fff2d0",
            "gold": "#ffe060", "back": "#2a4a08"}
YOU = np.array([0.50, 0.08, 0.86])  # where the people are
ODD = 0
MID = 1.15                          # the middle of a beam


def setup(cube):
    at = Place(cube)
    axis = np.abs(cube.xyz).argmin(axis=1)
    heads, ways = [(-MID, 0.30, MID)], [1]                      # the odd one first
    heads += [(MID, -0.15, MID), (MID, 0.45, -MID), (-MID, -0.10, -MID)]
    ways += [1, 1, 1]
    for y in (-1.13, MID):
        for side in (-MID, MID):
            for a in (-0.45, 0.45):
                heads += [(a, y, side), (side, y, a)]
                ways += [0, 2]
    heads, ways = np.array(heads), np.array(ways)
    gap = np.linalg.norm(cube.xyz[:, None] - heads[None], axis=2) + 9.0 * (axis[:, None] != ways[None])
    who = gap.argmin(axis=1)
    off = cube.xyz - heads[who]
    along = off[np.arange(cube.n), axis].copy()
    off[np.arange(cube.n), axis] = 0
    apart = np.linalg.norm(heads - heads[ODD], axis=1)
    face = np.tile([0.0, 1.0, 0.0], (len(heads), 1))
    face[ODD] = YOU
    inward = off[:, 0] * np.sign(heads[who, 0]) + off[:, 2] * np.sign(heads[who, 2])
    chord = (axis == 1) & (inward < -0.24)                      # the one bar of a post nearest the middle
    y = cube.xyz[:, 1]
    return {"voice": Hero("voice", 180, 1000), "score": Score(), "heads": heads, "who": who, "axis": axis,
            "along": along.astype(np.float32), "off": (off / 0.17).astype(np.float32), "apart": apart, "ways": ways, "order": np.argsort(np.argsort(apart)), "face": face,
            "stem": chord & (along < 0) & (y > -1.0), "x": cube.xyz[:, 0], "y": y, "z": cube.xyz[:, 2],
            "roof": (y > 0.9) & ~at.post, "pairs": np.arange(len(heads)) % 2,
            "shown": np.zeros(len(heads)), "open": np.zeros(len(heads)), "clock": 0.0, "syll": 0.0, "nod": 0.0,
            "wide": 0.0, "peek": 0}


def render(f, rgb):
    g, c = f.state, f.colour
    voice = g["voice"]
    s = g["score"].follow(f, voice)
    beats = f.dt / s.span
    if f.discontinuity:
        g["shown"][:] = 0
        g.update(clock=0.0, nod=0.0, syll=0.0, wide=0.0)
    alive = 0.35 + 0.65 * min(1.0, 3 * f.energy)
    wild = s.storm > 0.4 and s.drops > 0
    night = not wild and s.drops > 0 and s.drive < 0.35
    H, n = g["heads"], len(g["heads"])
    act = (s.drops - 1 + s.scene) % 4 if wild else -1
    if not wild or act == 3:
        g["clock"] += beats
    g["syll"] = 1.0 if voice.note else g["syll"] * np.exp(-beats / 0.5)
    if s.ear.beat:
        g["nod"] = 1.0
        g["peek"] = s.ear.beats // 2 % 2
    g["nod"] *= np.exp(-beats / 0.4)

    # --- the sun: over the roof from left to right in eight bars, or down among them ---
    way = (g["clock"] / 32) % 1.0
    if act == 3:                                       # it walks round the square, eye to eye
        turn = g["clock"] / 16 * 2 * np.pi
        big = np.array([np.sin(turn), 0.0, np.cos(turn)])
        big = big / np.abs(big).max() * MID
        sun = np.array([big[0], -0.55, big[2]])
        disc = (np.hypot(g["x"] - big[0], g["z"] - big[2]) < 0.30) & (np.abs(g["y"]) > 0.9)
        disc |= (np.hypot(g["x"] - big[0], g["z"] - big[2]) < 0.42) & (np.abs(g["y"]) < 0.16)
    else:
        sun = np.array([-1.5 + 3.0 * way, 1.7, 0.0])
        disc = g["roof"] & (np.abs(g["x"] - sun[0]) < 0.13)
    low = 1 - abs(2 * way - 1) ** 3                    # weak as it comes and goes
    pale = 0.9 if act == 3 else (0.25 + 0.45 * low) * (0.35 if night else 1.0)
    if wild and act != 3:
        pale = 0.45 + 0.35 * (np.sin(np.pi * s.since) > 0)  # stopped, and blinking at them
        pale *= 1.0 if s.since < 8 else 0.7

    # --- which way each head looks ---
    goal = sun - H
    goal /= np.linalg.norm(goal, axis=1, keepdims=True) + 1e-6
    turned = np.zeros(n)
    if night:
        goal[:] = (0.0, -1.0, 0.0)                      # asleep, hanging
    if wild:
        turned = np.clip((s.since - 0.30 * g["apart"]) / 0.35, 0, 1)
        if act == 1:                                    # peeking, half of them at a time
            turned = turned * np.where(g["pairs"] == g["peek"], 1.0, 0.0)
        elif act == 3:
            turned = turned * 0.45
        goal = goal + (YOU - goal) * turned[:, None]
        if act == 2:                                    # swaying in canon
            lean = 0.9 * np.sin(np.pi * s.since / 2 - 1.3 * g["apart"])
            goal = goal + lean[:, None] * np.array([0.86, 0.0, -0.50])
            goal[:, 1] += 0.5 * lean * (np.abs(H[:, 1]) < 0.9)
    goal[ODD] = YOU
    g["face"] += (goal - g["face"]) * (1 - np.exp(-beats / (0.14 if wild else 1.5)))
    face = g["face"] / (np.linalg.norm(g["face"], axis=1, keepdims=True) + 1e-6)

    # --- how open, and which have come up yet ---
    if s.drop:
        g["shown"][:] = 1.0
    count = n if s.drops else 1 + max(s.opened / 4, g["clock"] / 7)
    g["shown"] += ((g["order"] < count) - g["shown"]) * (1 - np.exp(-beats / 1.0))
    opened = np.full(n, 0.15 if night else 0.45)
    if wild:
        opened = 0.35 + 0.5 * turned + 0.25 * g["nod"] * turned
    else:
        opened = opened + 0.15 * g["nod"] * s.drive
    opened[ODD] = 0.45 + 0.55 * max(voice.level * voice.shine, g["syll"]) + 0.2 * wild
    g["open"] += (opened - g["open"]) * (1 - np.exp(-beats / 0.12))
    g["wide"] += (wild - g["wide"]) * (1 - np.exp(-beats / 0.6))

    who, wide = g["who"], float(g["wide"])
    look = face.astype(np.float32)
    size = (g["open"] * np.where(np.arange(n) == ODD, 1.35, 1.0)).astype(np.float32)
    lean = 0.20 * look[np.arange(n), g["ways"]]
    eye = 0.085 + 0.045 * size
    rim = eye + 0.035 + 0.02 * wide
    edge = 0.17 + 0.20 * size
    up = g["shown"] * alive * (1 - 0.22 * voice.shine)
    up = up * ((0.10 if night else 0.52 + 0.12 * s.ear.lift) + (0.26 * wide + 0.22 * g["nod"]) * turned)
    up[ODD] = (0.50 + 0.50 * max(voice.level * voice.shine, 0.8 * g["syll"])) * alive * s.hero_light
    up[ODD] *= 1.15 * min(1.0, g["shown"][ODD] + 0.3)
    up = up.astype(np.float32)
    gap = np.abs(g["along"] - lean[who])
    on = np.flatnonzero((gap < edge[who]) & (up[who] > 0.02))   # only the lights inside a flower
    h, gap = who[on], gap[on]
    seen = np.clip(0.35 + 1.6 * (g["off"][on] * look[h]).sum(axis=1), 0, 1)     # only the side it faces
    petal, iris, ring = gap >= rim[h], gap < eye[h], (gap >= eye[h]) & (gap < rim[h])
    blend = np.clip((gap - rim[h]) / (edge[h] - rim[h] + 1e-3), 0, 1)[:, None]
    flower = (c["base"] + (c["petal"] - c["base"]) * blend) * petal[:, None]
    flower += c["brown"] * (iris * np.float32(0.75))[:, None]
    flower += c["gold"] * (ring * np.where(h == ODD, max(0.65, 0.25 + 0.95 * wide), 0.25 + 0.95 * wide).astype(np.float32))[:, None]
    behind = (1 - seen)[:, None] * c["back"] * np.float32(0.5)
    flower = (flower * seen[:, None] + behind) * up[h][:, None]
    mine = h == ODD
    rgb[on[~mine]] += flower[~mine]
    # Thin stems up to the heads on the posts
    rgb += c["leaf"] * (g["stem"] * 0.30 * alive * g["shown"][who])[:, None]

    # --- the sun itself ---
    rgb[disc] = np.maximum(rgb[disc] * 0.15, c["sun"] * pale * alive)
    if act == 3:                                        # it has grown petals of its own
        halo = np.hypot(g["x"] - sun[0], g["z"] - sun[2])
        halo = (halo > 0.36) & (halo < 0.62) & (np.abs(g["y"]) > 0.9)
        rgb[halo] = np.maximum(rgb[halo], c["petal"] * 0.75)
    rgb *= s.light

    # --- the one that looks at you, last of all ---
    rgb[on[mine]] = flower[mine]
