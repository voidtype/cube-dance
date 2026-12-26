"""A paper banger. In the dark classroom one sheet, folded to a stiff white triangle, is raised slowly
from the floor of the front face while everyone holds their breath. Then the flick: faster than sound, so
a white corner flashes first and the bang comes after it, a hard tangerine pocket that snaps open from that
corner across the whole cube. Kicks go off in one corner and snares in the one opposite. The bass is the
paper itself, two pleated triangles that stretch and flap with every growl. Later the whole back row is
armed, and bangers go off two and four at a time."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Supersonic (VIP) (with Skrillex, josh pan & Dylan Brady)", "artist": "Noisia", "bpm": 172.0, "seconds": 206}
SWATCHES = {"paper": "#fff6e8", "tangerine": "#ff5200", "peel": "#ffa312", "board": "#04382a"}
H = 1.35
CORNERS = np.array([[-1, -1], [1, 1], [1, -1], [-1, 1]])   # each even one is followed by its opposite


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    legs = [(np.abs(x - a * H), np.abs(y - b * H)) for a, b in CORNERS]
    back = H - z
    return {"hero": Hero("bass", 45, 420), "score": Score(), "at": Place(cube), "x": x, "y": y,
            "front": z > 0.9, "side": (0.30 + 0.70 * (z > 0.9)).astype(np.float32),
            "fold": [(a + b).astype(np.float32) for a, b in legs],          # along a triangle from its corner
            "far": [np.maximum(np.maximum(a, b), 0.8 * back).astype(np.float32) for a, b in legs],
            "bangs": [], "turn": 0, "hold": 0, "size": 0.0, "crease": 0.0, "raised": 0.0, "power": 0.0,
            "quiet": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st["bangs"].clear()
        st.update(raised=0.0, power=0.0)
    alive = min(1.0, 3 * f.energy)
    st["power"] += (max(s.drive, s.storm) - st["power"]) * (1 - np.exp(-dt / 0.2))
    power = st["power"]
    front, y = st["front"], st["y"]
    armed = 1 if s.scene % 2 == 0 and s.drops < 2 else 2       # how many bangers go off at once
    if s.scene % 4 == 3 or s.drops >= 2 and s.scene % 2 == 1:
        armed = 4

    alone = not s.drops and s.opened < 48                      # one sheet, one corner, to begin with
    if alone:
        armed = 1

    # the blackboard at the back of the room, never more than a hint
    rgb += c["board"] * ((~front) * alive * (0.22 + 0.20 * power))[:, None]

    # --- raised slowly: a triangle, point up, rises through the front face
    calm = 1 - np.clip(power * 1.8 - 0.3, 0, 1)
    if power < 0.5:
        st["raised"] = min(1.0, st["raised"] + beats / 18)
    elif power > 0.8:
        st["raised"] = 0.0
    if calm > 0.01:
        tip = -1.25 + 3.4 * st["raised"] + 0.12 * h.level
        half = (tip - y) * 0.80
        gap = half - np.abs(st["x"])
        tremble = 0.04 * np.sin(9 * f.t) * st["raised"]
        body = (gap > 0) & front
        edge = (gap > 0) & (gap < 0.30 + tremble) & front
        rgb += c["paper"] * ((body * 0.17 + edge * 0.60) * calm * alive)[:, None]
        pin = (y > 0.95) & front & (np.abs(st["x"]) > 1.35 - 0.36)
        rgb += c["peel"] * (pin * calm * alive * 0.35 * h.level)[:, None]

    # --- bangs: the flash now, the noise a moment later
    st["quiet"] += beats
    if s.drop:
        st["bangs"] = [[0.0, k, 1.35] for k in range(4)]
        st["quiet"] = 0.0
    elif power > 0.3 and st["quiet"] > 0.45 and (ear.kick or ear.snap):
        st["quiet"] = 0.0
        if ear.kick and not ear.snap:
            st["turn"] = (st["turn"] + 2) % 4
        first = st["turn"] + (1 if ear.snap else 0)
        who = {1: [first], 2: [first, (first + 2) % 4], 4: [0, 1, 2, 3]}[armed]
        st["bangs"] = st["bangs"][-4:] + [[0.0, k, 1.0] for k in who]
    flash = np.zeros(f.cube.n, np.float32)
    pocket = np.zeros(f.cube.n, np.float32)
    lip = np.zeros(f.cube.n, np.float32)
    for bang in st["bangs"]:
        bang[0] += beats
        age, k, big = bang
        if age < 0.30:
            np.maximum(flash, (st["fold"][k] < 1.0 * big) * front * (1 - age / 0.36), out=flash)
        late = age - 0.14
        if late > 0:
            edge = 3.3 * (1 - np.exp(-late / 0.42)) * (0.75 + 0.25 * big)
            behind = edge - st["far"][k]
            fade = np.clip(1.25 - late / (0.95 * big), 0, 1)
            np.maximum(pocket, ((behind > 0) & (behind < 0.85)) * fade, out=pocket)
            np.maximum(lip, ((behind > 0) & (behind < 0.22)) * fade, out=lip)
    st["bangs"] = [b for b in st["bangs"] if b[0] < 1.8]
    if st["bangs"]:
        st_side = st["side"]
        rgb += c["tangerine"] * (pocket * st_side * alive * 0.95)[:, None]
        rgb += c["peel"] * (lip * st_side * alive * 0.8)[:, None]
    rgb *= s.light

    # --- the hero: the paper, two pleated triangles that stretch and flap with the bass
    if h.note and h.since == 0 and power > 0.3:
        st["hold"] = (st["hold"] + 1) % 2
    st["size"] += (h.level - st["size"]) * (1 - np.exp(-dt / 0.045))
    st["crease"] += beats * (0.6 + 2.2 * h.pitch)
    if power > 0.15:
        sheet = np.zeros(f.cube.n, np.float32)
        reach = 0.45 + (2.3 if alone else 1.45) * st["size"] * (0.75 + 0.25 * s.storm)
        for k in ((0, 1), (2, 3))[st["hold"]][:1 if alone else 2]:
            fold = st["fold"][k]
            pleat = (fold * (1.7 + 1.3 * (s.scene % 3)) - st["crease"]) % 1.0 < 0.60
            np.maximum(sheet, (fold < reach) * (0.08 + 0.92 * pleat), out=sheet)
        sheet *= front * power * alive * s.hero_light * (0.35 + 0.55 * st["size"])
        rgb *= (1 - 0.7 * np.minimum(sheet * 1.4, 1))[:, None]
        rgb += c["paper"] * sheet[:, None]
    rgb += c["paper"] * (flash * alive * max(s.light, float(s.since < 1)))[:, None]
    np.clip(rgb, 0, 1, out=rgb)
