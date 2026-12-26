"""Take me up, says the glider with no engine. A pearl wing sits on the grass at one end of a slack yellow rope and a
little coral tug at the other. The kick takes up the slack, and the two of them get towed round the front of the frame,
a jerk to every beat, while bands of haze go down past them, apricot first and then deep teal. Before the drop the haze
clears until there's only the pair and the taut rope. The drop is the knob being pulled: the rope falls, the tug
peels away down the left, and the wing is alone, a broad tilted sheet carving circles through the cube with its wake
behind it and a ring of warm air coming up on each kick. The voice makes it wider and brighter.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Take Me", "artist": "RÜFÜS DU SOL", "bpm": 124, "seconds": 241}
SWATCHES = {"pearl": "#ffd8c8", "rope": "#ffd21a", "tug": "#ff3b2e", "apricot": "#ff8a3c", "teal": "#007f8c",
            "deep": "#0a3aa0", "grass": "#1d7a2a"}
TAU = 2 * np.pi


def setup(cube):
    g = Place(cube)
    front = np.flatnonzero(g.z > 0.7)
    x, y, up = g.x[front], g.y[front], g.up[front]
    # once round the front: along the floor, up the right, back along the top, down the left
    lap = np.where(x > 0.7, 1 + up, np.where(x < -0.7, 3 + (1 - up), np.where(y < 0, (x + 1) / 2, 2 + (1 - x) / 2)))
    outer = np.where(np.abs(x) > 0.7, np.abs(x) > 0.86, np.abs(y) > 0.86)
    share = np.where(g.z > 0.7, 1.0, np.where(g.z < -0.7, 0.4, 0.65)).astype(np.float32)
    return {"hero": Hero("voice", 330, 1050), "score": Score(), "at": g, "front": front, "lap": lap.astype(np.float32),
            "outer": outer, "share": share, "xyz": np.asarray(cube.xyz, np.float32), "pos": 0.0, "goal": 0.0, "tight": 0.0,
            "turn": 0.0, "tilt": 0.3, "wide": 0.2, "lift": 0.0, "fall": 0.0, "alt": 0.0, "rings": [], "kick": 0.0,
            "note": 0.0, "prop": 0.0, "left": 9.0}


def gap(lap, a):
    """How far along the lap from a, behind is negative."""
    return (lap - a + 2) % 4 - 2


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"] = []
        st.update(pos=0.0, goal=0.0, tight=0.0, alt=0.0, left=9.0)
    alive = min(1.0, 3 * f.energy)
    busy = s.drive > 0.5
    free = s.storm > 0.7 and s.since < 900 or s.since < 96 and busy   # off the rope
    calm = not busy and s.drops > 0                                   # still up there, hardly moving
    hold = float(np.clip((s.togo - 1) / 10, 0, 1)) if s.togo < 11 else 1.0

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    st["kick"] *= np.exp(-beats / 0.40)
    st["note"] *= np.exp(-beats / 0.7)
    if h.note:
        st["note"] = 1.0
    if ear.beat and busy:
        st["kick"] = 1.0
        st["goal"] += 0.25
        if free:
            st["rings"] = st["rings"][-2:] + [0.0]
    st["alt"] = min(1.0, st["alt"] + beats / 160 * busy)
    st["fall"] += beats * ((0.06 + 0.05 * ear.rumble) * s.drive + 0.012)
    st["prop"] += beats * 4
    st["left"] = 0.0 if s.drop else st["left"] + beats
    ease("pos", st["goal"], 0.35)
    ease("tight", 1.0 if busy else 0.0, 3.0)

    # --- bands of haze going down past them ---
    layer = (g.y * 0.62 + 0.10 * np.sin(2.4 * g.x) + st["fall"]) % 1.0
    band = (layer < (0.40 if not free else 0.20)) * (0.45 + 0.55 * (layer / 0.4))
    alt = st["alt"]
    low, top = (c["apricot"], c["teal"]) if alt < 0.5 else (c["teal"], c["deep"] * 1.2)
    mix = np.clip(alt * 2 % 1.0001 + 0.25 * g.y, 0, 1)[:, None]
    much = (0.10 if s.drops == 0 and not busy else 0.36 + 0.26 * st["kick"] if busy else 0.24) * hold
    rgb += (low + (top - low) * mix) * (band * st["share"] * much * alive)[:, None]

    if free or calm:
        # --- alone: a tilted sheet carving circles ---
        scene = s.scene % 4
        way = -1 if s.drops % 2 == 0 else 1
        if calm:
            tilt, pace, reach = 0.45, 1 / 32, 0.25 * np.sin(TAU * s.calm / 48)
        else:
            tilt = (0.80, 1.15, 0.65, 1.0)[scene]
            pace, reach = (1 / 8, 1 / 8, 1 / 16, 1 / 8)[scene], (0.0, 0.0, 0.75 * np.sin(TAU * s.since / 8), 0.2)[scene]
        st["turn"] += beats * pace * way
        ease("tilt", tilt, 2.0)
        ease("lift", reach, 0.6)
        ease("wide", (0.13 if calm else 0.24) + 0.16 * h.level + 0.10 * st["kick"] + 0.35 * max(0.0, 1 - st["left"] / 3), 0.15)
        a, t = TAU * st["turn"], st["tilt"]
        across = (g.x * np.cos(a) + g.z * np.sin(a)) * 1.3
        d = across * np.sin(t) + g.y * 1.3 * np.cos(t) - st["lift"]
        ahead = (-g.x * np.sin(a) + g.z * np.cos(a)) * way
        half = st["wide"]
        sheet = np.clip((half - np.abs(d)) / 0.03, 0, 1)
        if scene == 3 and not calm:   # its own shadow flies underneath
            sheet = np.maximum(sheet, 0.7 * np.clip((half * 0.6 - np.abs(d + 1.25)) / 0.03, 0, 1))
        wake = np.clip(1 - (np.abs(d) - half) / 0.75, 0, 1) * (d < 0) * (sheet <= 0) * (((d * 5.5 + st["fall"] * 6) % 1.0) < 0.42)
        rgb += c["teal"] * (wake * st["share"] * (0.9 if not calm else 0.45) * alive)[:, None]
        # warm air under it, one ring to a kick
        st["rings"] = [r + beats * 0.42 for r in st["rings"] if r < 1.1]
        for r in st["rings"]:
            ring = np.abs(g.up - r) < 0.045
            rgb += c["apricot"] * (ring * (sheet <= 0) * st["share"] * (1.0 - 0.6 * r) * alive)[:, None]
        rgb *= (0.15 + 0.85 * s.light) * (1 - 0.9 * sheet[:, None])
        pearly = c["pearl"] * (0.78 + 0.22 * ahead)[:, None] + (c["tug"] - c["pearl"]) * (0.45 * np.clip(-ahead, 0, 1))[:, None]
        shine = (0.58 if not calm else 0.38) + 0.25 * h.level + 0.25 * st["note"]
        tips = 1 + 0.5 * ear.crack * (np.abs(across) > 1.1)
        rgb += pearly * (sheet * np.maximum(st["share"], 0.55) * shine * tips * max(s.hero_light, 0.1) * alive)[:, None]
    else:
        rgb *= 0.25 + 0.75 * s.light

    # --- the rope and the two of them ---
    i, lap = st["front"], st["lap"]
    if not free and not calm:
        length = 0.75 + 0.55 * st["tight"]
        d = gap(lap, st["pos"])
        slack = 1 - st["tight"]
        snake = np.sin(TAU * (d * 5 + st["prop"] * 0.05)) > 0
        line = (d > 0.1) & (d < length) & np.where(slack > 0.4, snake == st["outer"], st["outer"])
        jerk = np.clip(1 - np.abs(d - (1 - st["kick"]) * length) / 0.16, 0, 1) * busy
        out = np.zeros((len(i), 3), np.float32)
        out += c["rope"] * (line * (0.55 + 0.45 * jerk))[:, None]
        wing = np.clip((0.17 + 0.05 * h.level + 0.03 * st["kick"] - np.abs(d)) * 30, 0, 1)
        # the wing on the grass has one tip up, on the post beside it
        tip = (g.x[i] < -0.7) & (np.abs(g.up[i] - 0.28) < 0.17 * (1 - st["tight"])) & (s.drops == 0) & (not busy)
        out = np.maximum(out, c["pearl"] * (np.maximum(wing, tip * 0.8) * (0.6 + 0.2 * h.level + 0.2 * st["note"]))[:, None])
        # another pair on the far side of the lap once the band is playing
        if busy and st["tight"] > 0.7:
            e = gap(lap, st["pos"] + 2)
            out = np.maximum(out, c["rope"] * (((e > 0.1) & (e < length) & st["outer"]) * 0.4 * hold)[:, None])
            out = np.maximum(out, c["pearl"] * (np.clip((0.12 - np.abs(e)) * 30, 0, 1) * 0.55 * hold)[:, None])
            out = np.maximum(out, c["tug"] * (np.clip((0.10 - np.abs(e - length - 0.08)) * 30, 0, 1) * 0.7 * hold)[:, None])
        blade = 0.7 + 0.3 * np.sin(TAU * st["prop"] * 0.5)
        tug = np.clip((0.12 - np.abs(d - length - 0.08)) * 30, 0, 1) * (blade + 0.2 * st["kick"])
        out = np.maximum(out, c["tug"] * tug[:, None])
        if s.drops == 0 and not busy:
            blades = (g.y[i] < -0.7) & ((g.x[i] * 9 + 0.4 * np.sin(TAU * st["prop"] * 0.03)) % 1.0 < 0.35)
            rgb[i] += c["grass"] * (blades * 0.5 * alive)[:, None]
        on = out.max(axis=1, keepdims=True)
        rgb[i] = rgb[i] * (1 - np.minimum(on * 1.5, 1)) + out * max(alive, 0.2) * max(0.12, s.hero_light)
    elif st["left"] < 7:   # the knob's been pulled
        q = st["left"]
        tug = np.clip((0.16 - np.abs(lap - (2.2 + 0.30 * q))) * 30, 0, 1)
        fall = 1.95 - 0.10 * q - 0.09 * q * q
        rope = (np.abs(lap - fall) < 0.32) & ((np.sin(TAU * lap * 6) > 0) == st["outer"])
        for col, v in ((c["tug"], tug), (c["rope"], rope * 0.8)):
            rgb[i] = rgb[i] * (1 - 0.9 * np.minimum(v, 1))[:, None] + col * (v * min(1.0, 7 - q))[:, None]
    np.clip(rgb, 0, 1, out=rgb)
