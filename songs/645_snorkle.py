"""Someone is under there. The waterline is one thick bright wavy band of aqua round the four posts at chest height, and all
that shows above it is a stubby orange snorkel. Stripy fish nose along the bottom of the frame. Each fat bass note is a
gulp: the tube jumps and swells at the mouth and a lump of air slides down it and under. In the breakdown the diver drifts,
the line sinks to the floor and a slow breath goes in and out of the tube.
The drop ducks the tube right under, one beat of nothing but a thick collar of water, and then a honking belch: fat bubbles burst out and climb the frame,
and shove the waterline up to the ceiling with orange foam on it. It sloshes from side to side after that, the snorkel
bobbing about on top. The second drop comes up through two snorkels at opposite corners, honking in turn.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Snorkle (Original Mix)", "artist": "Opiuo", "bpm": 101, "seconds": 373}
SWATCHES = {"aqua": "#00e6c8", "deep": "#0050c8", "orange": "#ff5a00", "lemon": "#ffd21e", "foam": "#c8fff0"}
TAU = 2 * np.pi
POSTS = (5, 0, 1, 4)  # which low corner the tube stands on, by verse
FISH = 4


def setup(cube):
    at, xyz = Place(cube), np.asarray(cube.xyz, np.float32)
    tubes = []
    for low in range(8):
        if low & 2:
            tubes.append(None)
            continue
        c = cube.corner_xyz[low]
        near = (np.abs(xyz[:, 0] - c[0]) < 0.45) & (np.abs(xyz[:, 2] - c[2]) < 0.45)
        idx = np.flatnonzero(near)
        # the J of it: the mouthpiece turns off along the top rail
        along = np.flatnonzero((xyz[:, 1] > 0.95) & (np.abs(xyz[:, 2] - c[2]) < 0.45) & (np.abs(xyz[:, 0] - c[0]) < 1.05))
        tubes.append((idx, xyz[idx, 1], along, np.abs(xyz[along, 0] - c[0])))
    ring = at.around.astype(np.float32)
    low = np.flatnonzero((xyz[:, 1] < -0.9))
    return {"hero": Hero("bass", 45, 240), "score": Score(), "y": xyz[:, 1], "waves": np.array([f(k * TAU * ring) for k in (3, 5, 4) for f in (np.sin, np.cos)], np.float32),
            "x": at.x.astype(np.float32),
            "z": at.z.astype(np.float32), "tubes": tubes, "low": low, "ring": ring[low], "yl": xyz[low, 1],
            "level": -0.1, "speed": 0.0, "slosh": 0.0, "slosh_v": 0.0, "wave": 0.0, "gulp": 0.0, "lumps": [], "bob": 0.0,
            "swim": cube.rng.random(FISH), "way": np.array([1, -1, 1, -1]), "fish_y": np.array([-1.2, -1.02, -1.1, -1.22]),
            "bub": np.zeros((0, 5)), "side": 0, "breath": 0.0, "xyz": xyz, "honk": 0.0}


def render(f, rgb):
    s, c, h, rng = f.state, f.colour, f.state["hero"], f.cube.rng
    o = s["score"].follow(f, h)
    ear, beats, y = o.ear, f.dt / o.span, s["y"]
    if f.discontinuity:
        s.update(lumps=[], bub=np.zeros((0, 5)), level=-0.1, speed=0.0, slosh=0.0, slosh_v=0.0)
    alive, storm, since = min(1.0, 3 * f.energy), o.storm, o.since
    floats = o.drive < 0.45 and storm < 0.5
    two = storm > 0.4 and o.drops and o.drops % 2 == 0
    scene = o.scene % 4 if storm > 0.45 else -1
    ducked = since < 1.0

    # --- the water, a heavy spring that every gulp and bubble pushes about ------------------------------
    s["breath"] = (s["breath"] + beats / 8) % 1
    goal = -0.95 + 0.25 * np.sin(TAU * s["breath"]) if floats else -0.15
    if storm > 0.4:
        goal = (0.05, -0.55, 0.30, -0.15)[scene] if scene >= 0 else 0.0
    if 1.0 <= since < 6:
        goal = 0.98
    elif ducked:
        goal = 0.0
    s["speed"] += beats * ((goal - s["level"]) * 9 - s["speed"] * 3.4)
    if h.note:
        s["gulp"], s["honk"] = 1.0, 1.0
        s["speed"] += 0.35 + 0.35 * storm
        s["slosh_v"] += (0.9 if s["side"] % 2 else -0.9) * (0.35 + storm)
        s["side"] += 1
        s["lumps"] = s["lumps"][-1:] + [[0.0, s["side"] % 2]]
    if ear.beat and storm > 0.4:
        s["slosh_v"] += 0.5 if ear.beats % 2 else -0.5
    s["slosh_v"] += beats * (-s["slosh"] * 7 - s["slosh_v"] * 1.6)
    s["slosh"] += beats * s["slosh_v"]
    s["level"] += beats * s["speed"]
    s["level"] = float(np.clip(s["level"], -1.15, 1.15))
    tip = float(np.clip(s["slosh"], -0.6, 0.6))
    s["wave"] += beats * 0.35
    p, q = TAU * s["wave"], -1.7 * TAU * s["wave"]
    r = 2 * np.sin(p / 2)
    mix = np.array([[0.075 * np.cos(p), 0.075 * np.sin(p), 0.045 * np.cos(q), 0.045 * np.sin(q), 0, 0],
                    [0, 0, 0, 0, np.cos(r), np.sin(r)]], np.float32) @ s["waves"]
    line = np.float32(s["level"]) + np.float32(0.75 * tip) * s["x"] + np.float32(0.35 * tip) * s["z"] + mix[0]
    depth = line - y
    # the drop's first beat: the tube slaps under and the water stands up in a thick collar
    slap = 0.62 * np.clip(1.25 - since, 0, 1) ** 0.6 if since < 1.25 else 0.0
    thick = 0.115 + 0.05 * ear.thump * storm + slap
    band = np.abs(depth) < thick
    rgb += np.multiply.outer(band * alive * 1.0, c["aqua"])
    rgb += np.multiply.outer((np.abs(depth + thick) < 0.04) * alive * (0.6 + 0.6 * storm), c["foam"])
    # light comes down in a few shaking shafts just under the surface
    shaft = (mix[1] > 0.72) & (depth > 0.12) & (depth < 0.65)
    rgb += np.multiply.outer(shaft * (0.24 * alive), c["deep"])

    # --- the fish: a nose, three stripes and a tail, about in the low square -------------------------------
    s["swim"] = (s["swim"] + s["way"] * beats * np.array([0.045, 0.034, 0.06, 0.05]) * (0.6 if floats else 1 + 0.6 * storm)) % 1
    count = FISH if storm < 0.5 or scene in (1, 3) else 2
    wet = depth[s["low"]] > 0.05
    for i in range(count if o.opened >= 12 or storm > 0.4 or floats else 1):
        gap = ((s["ring"] - s["swim"][i]) * s["way"][i] + 0.5) % 1 - 0.5  # behind is negative
        body = (gap < 0) & (gap > -0.105)
        stripe = (np.floor(-gap / 0.0175).astype(int) % 2) == 0
        rgb[s["low"]] += np.multiply.outer(body * stripe * wet * alive * 0.95, c["lemon"] if i % 2 == 0 else c["foam"])
        rgb[s["low"]] += np.multiply.outer(body * ~stripe * wet * alive * 0.45, c["deep"])

    # --- bubbles: hard round shells that grow as they climb --------------------------------------------------
    bub = s["bub"]
    corner = POSTS[(max(o.drops, 1) - 1 + max(0, scene)) % 4]
    if o.drop:
        s["bub"] = bub = np.zeros((0, 5))
    fresh = 0
    if 1.0 <= since < 1.0 + beats * 1.01:
        fresh = 7
    elif h.note and storm > 0.4 and since > 2:
        fresh = 1
    if fresh:
        new = np.empty((fresh, 5))
        for j in range(fresh):
            # the belch goes up on both sides of the tube, and later ones anywhere but under it
            base = f.cube.corner_xyz[corner ^ (4, 1)[j % 2] if fresh > 1 else corner ^ int(rng.choice([1, 4] if two else [1, 4, 5]))]
            new[j] = base[0] * 0.9, -1.35 - 0.30 * j * (fresh > 1), base[2] * 0.9, rng.uniform(0.24, 0.42), 1.0 if fresh > 1 else rng.uniform(0.5, 0.8)
        s["bub"] = bub = np.concatenate((bub, new))[-9:]
    if len(bub):
        bub[:, 1] += beats * bub[:, 4]
        bub[:, 3] += beats * 0.03
        s["bub"] = bub = bub[bub[:, 1] < s["level"] + 0.15]
        shells = np.zeros(len(y), bool)
        for bx, by, bz, r, _ in bub.astype(np.float32):
            gap = np.square(s["xyz"][:, 0] - bx) + np.square(y - by) + np.square(s["xyz"][:, 2] - bz)
            shells |= (gap > (r - 0.07) ** 2) & (gap < (r + 0.07) ** 2)
        rgb[shells] += c["foam"] * (0.95 * storm + 0.05)
    rgb *= o.light

    # --- the snorkel, always on top. It stands on the water, wherever the water is -------------------------
    s["gulp"] *= np.exp(-beats / 0.45)
    s["honk"] *= np.exp(-beats / 0.8)
    glow = alive * o.hero_light
    duck = 1.0 if since > 1.6 else 0.0 if ducked else (since - 1.0) / 0.6
    for which, low in enumerate((corner, corner ^ 5) if two else (corner,)):
        mine = s["side"] % 2 == which or not two
        idx, py, along, off = s["tubes"][low]
        water = float(line[idx].mean())
        hop = (0.30 * s["gulp"] + 0.18 * h.level) * mine
        top = min(1.36, water + (0.62 + hop) * duck - 0.25 * (1 - duck))
        if top > water:
            tube = (py > water) & (py < top)
            rgb[idx] *= (~tube)[:, None]
            rgb[idx] += np.multiply.outer(tube * glow, c["orange"])
            lip = (py > top - 0.10) & (py < top)  # its rim, white-hot as it gulps
            rgb[idx] += np.multiply.outer(lip * glow * (0.35 + 0.65 * s["gulp"] * mine), c["lemon"])
            bend = (off < np.clip(water + 0.75 + hop - 1.2, 0, 0.9)) & (duck > 0)
            rgb[along] += np.multiply.outer(bend * glow * 0.9, c["orange"])
        for lump in s["lumps"]:
            if two and lump[1] != which:
                continue
            place = top - lump[0] * 1.9
            swallowed = np.abs(py - place) < 0.11
            rgb[idx] = np.where(swallowed[:, None], c["foam"] * glow, rgb[idx])
    for lump in s["lumps"]:
        lump[0] += beats
    s["lumps"] = [v for v in s["lumps"] if v[0] < 1.2]
