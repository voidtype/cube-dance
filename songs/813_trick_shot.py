"""A trick shot at pool. The edges are cushions, the corners are pockets, and a coloured ball waits on every edge.

In the quiet parts a dashed line of chalk blue plots the shot round the front, wavering, and trying another
length with each stab. Near the drop it holds dead still. When the beat runs, the white ball follows that very
path, one edge a beat, knocks each coloured ball ahead of it and pots it on the kick: the pocket fills with
its colour and swallows it. The snare chalks in the next two cushions and the bass stretches the green baize
along the edges. The drop is the break: every ball on the table goes at once, both ways, into all eight pockets.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pick Your Shots Clean", "artist": "Pedestrian", "bpm": 120, "seconds": 330}
SWATCHES = {"cue": "#fff8e8", "chalk": "#38a8ff", "baize": "#0b8a30", "yellow": "#ffc400", "red": "#ff0c12",
            "violet": "#7a1cff", "orange": "#ff5a00", "pink": "#ff2098"}
# Corners the shot visits. It's never away from the front for long, and a second ball five edges on fills in.
SHOT = [1, 5, 7, 3, 2, 6, 7, 5, 1, 3, 7, 5, 4, 0, 1, 3]
EDGES = [(a, a ^ d) for d in (4, 2, 1) for a in range(8) if a < a ^ d]


def setup(cube):
    g = Place(cube)
    legs = [(SHOT[i], SHOT[(i + 1) % 16]) for i in range(16)]
    return {
        "hero": Hero("stab"), "score": Score(), "at": g,
        "legs": [(*cube.route(a, b), b, EDGES.index((min(a, b), max(a, b)))) for a, b in legs],
        "rest": [cube.route(a, b) for a, b in EDGES],
        "mid": np.where(g.corner, 9.0, 1 - g.arm),
        "inner": (np.abs(np.abs(np.stack((g.x, g.y, g.z), 1)) - 0.77) < 0.045).any(axis=1) & ~g.corner,
        "thin": ((np.abs(np.stack((g.x, g.y, g.z), 1)) > 0.93).sum(axis=1) >= 2) & ~g.corner,
        "open": np.where(g.corner, 0.0, 1.0),
        "hit": np.full(12, 9.0), "pot": np.zeros(8), "ink": np.zeros(8, int),
        "q": 0.0, "last": 0, "chalk": 0.0, "aim": 2.5, "goal": 2.5, "tries": 0, "broke": 9.0, "kick": 0.0, "glow": 0.0,
    }


def dot(along, place, half):
    return np.clip((half - np.abs(along - place)) * 40, 0, 1)


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    g, h = v["at"], v["hero"]
    s = v["score"].follow(f, h)
    ear = s.ear
    beats = dt / s.span
    if f.discontinuity:
        v["hit"][:], v["pot"][:] = 9.0, 0.0
        v.update(q=0.0, last=0, chalk=0.0, broke=9.0, kick=0.0)
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive * alive, s.storm * alive
    play = max(drive, storm)
    inks = np.array([c["yellow"], c["red"], c["violet"], c["orange"], c["pink"]])
    near = float(np.clip(1 - s.togo / 8, 0, 1))
    running = play > 0.4 and near < 0.9
    if running:
        v["q"] += beats
        if ear.beat:
            v["q"] += np.clip(round(v["q"]) - v["q"], -0.3, 0.3)
    v["kick"] = 1.0 if ear.beat else v["kick"] * np.exp(-beats / 0.4)
    v["chalk"] = 1.0 if ear.snap and running else v["chalk"] * np.exp(-beats / 0.7)
    v["hit"] += beats
    v["broke"] += beats
    v["pot"] *= np.exp(-beats / 1.3)
    v["glow"] = 1.0 if h.note else v["glow"] * np.exp(-beats / 0.7)
    scene = ear.beats // 32 % 3
    if s.drop:
        v["q"], v["last"] = 0.0, 0
    n = int(v["q"])
    lead = [0, 5] if play > 0.5 else [0]             # how far along the shot each white ball is
    if n > v["last"] and running:                    # it lands on the beat: potted
        v["last"] = n
        for off in lead:
            _, _, corner, edge = v["legs"][(n - 1 + off) % 16]
            v["pot"][corner], v["ink"][corner] = 1.0, edge % 5
            v["hit"][edge] = 0.0
        if scene == 2 and n % 8 == 0 and play > 0.7:
            v["broke"] = 0.0
    if s.drop:
        v["broke"] = 0.0
    if v["broke"] == 0.0:
        v["hit"][:] = -1.0
        v["pot"][:] = 0.0
    if 0.75 <= v["broke"] < 0.75 + beats:
        v["pot"][:], v["ink"][:] = 1.0, (np.arange(8) * 2 + n) % 5
    part = v["q"] - n
    roll = 1 - (1 - part) ** 1.5                     # struck hard, then it slows
    kick = v["kick"]

    # --- the baize: bars of green that stretch from the middle of every cushion with the bass -----------
    reach = 0.08 + 0.46 * ear.rumble * play
    cloth = v["inner"] * np.clip((reach - v["mid"]) * 25, 0, 1)
    rgb += c["baize"] * (cloth * (0.18 + 0.50 * play + 0.25 * kick * play) * alive * (1 - 0.8 * near))[:, None]

    # --- the pockets swallow what goes in -----------------------------------------------------------------
    for k in np.flatnonzero(v["pot"] > 0.06):
        level = v["pot"][k]
        full = np.clip((0.06 + 0.24 * level - g.gaps[:, k]) * 28, 0, 1)
        rgb += inks[v["ink"][k]] * (full * (0.25 + 0.95 * level) * (0.6 + 0.4 * play))[:, None]

    # --- the coloured balls waiting on their edges ------------------------------------------------------------
    moving = {v["legs"][(n + off) % 16][3] for off in lead} if running else set()
    for e, (idx, along) in enumerate(v["rest"]):
        ink = inks[e % 5]
        if v["broke"] < 0.8:                         # the break
            p = min(1.0, v["broke"] / 0.75)
            ball = np.maximum(dot(along, 0.5 + 0.5 * p, 0.08), dot(along, 0.5 - 0.5 * p, 0.08))
            rgb[idx] += (ink * 1.3) * ball[:, None]
        elif e not in moving and v["hit"][e] > 3.5:
            pop = min(1.0, (v["hit"][e] - 3.5) * 3)
            wide = (0.060 + 0.022 * kick * drive + 0.02 * v["glow"] * (1 - drive)) * pop
            ball = dot(along, 0.5, wide)
            if e % 2:                                # stripes have a white band
                ball = ball * (np.abs(along - 0.5) > 0.018)
            rgb[idx] += ink * (ball * alive * (0.75 + 0.35 * kick) * (1 - 0.75 * near))[:, None]

    # --- chalk: the line of the shot, drawn ahead --------------------------------------------------------------
    if h.note:
        v["tries"] += 1
        v["goal"] = (2.4, 3.8, 1.6, 4.0, 3.0)[v["tries"] % 5]
    want = 4.0 if near > 0.2 or running else v["goal"]
    v["aim"] += (want - v["aim"]) * (1 - np.exp(-beats / 0.5))
    line = v["chalk"] * 1.1 if running else alive * (0.95 + 0.35 * v["glow"])
    if line > 0.04:
        shake = 0.035 * (1 - near) * (1 - play) * np.sin(f.t * 5.3) * np.sin(f.t * 1.7)
        start = n + (1 if running else 0)
        for i in range(4):
            idx, along, _, _ = v["legs"][(start + i) % 16 if running else i]
            far = i + along
            if running and i > 1:
                break
            dash = (along * 6 + shake * 12 * (i + 1) - (0 if near > 0.3 else 0.35 * ear.beats % 1)) % 1.0 < 0.55
            rgb[idx] += c["chalk"] * (dash * v["thin"][idx] * np.clip((v["aim"] - far) * 20, 0, 1) * line * (1 - 0.12 * i)
                                      * s.hero_light)[:, None]
    rgb *= max(s.light, 0.25 * s.hero_light)

    # --- the white ball ------------------------------------------------------------------------------------------
    if running:
        for off in lead:
            idx, along, _, edge = v["legs"][(n + off) % 16]
            tail = (0.55 if scene == 1 else 0.30) * play
            trail = np.clip(1 - (roll - along) / max(tail, 0.05), 0, 1) * (along < roll) * 0.6 * v["open"][idx]
            rgb[idx] += c["cue"] * (np.maximum(dot(along, roll, 0.075) * 1.4, trail) * s.hero_light)[:, None]
            if v["hit"][edge] > 3.5 and v["broke"] > 0.8:   # the ball it hits runs on ahead
                push = 0.5 + 0.5 * np.clip((roll - 0.38) / 0.42, 0, 1)
                rgb[idx] += (inks[edge % 5] * 1.3) * (dot(along, push, 0.075) * (push < 0.99))[:, None]
            before, along, _, _ = v["legs"][(n - 1 + off) % 16]
            rgb[before] += c["cue"] * (np.clip(1 - (roll + 1 - along) / max(tail, 0.05), 0, 1) * v["open"][before] * 0.5 * s.hero_light)[:, None]
    else:                                            # on its spot, waiting, a little restless
        idx, along, _, _ = v["legs"][0]
        rgb[idx] += c["cue"] * (dot(along, 0.12, 0.05 + 0.012 * v["glow"]) * alive * s.hero_light)[:, None]
