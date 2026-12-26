"""A big mirror has been dropped. The frame is cut into about eighty slanted splinters, and each one is
tilted its own way and shows its own slice of the same cold sky: hard bars of ice and steel with a white
edge. In the quiet they turn and slide apart with black between them, and the singer lights one splinter
on the front after another in rose. The drop is the fall played backwards: all of them swing home from the
front outwards and lock, and suddenly the sky is one picture right across the cube, except for a single
black hole up on the front. In the beat every kick hits the glass, so the splinters round it jump out of
true, and the picture swings to a new angle. Every snare runs white along the cracks. On the second
drop the missing piece comes back, in rose, and the sky turns to dawn.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Broken Pieces (feat. Nihils) - Culture Shock Remix", "artist": "Camo & Krooked, NIHILS, Culture Shock",
        "bpm": 174.0, "seconds": 253}
SWATCHES = {"ice": "#4fb4ff", "steel": "#1234b8", "glint": "#eaf6ff", "rose": "#ff3f78", "dawn": "#ff8a3c", "violet": "#5a22d0"}
COUNT = 84
HITS = ((-1.2, -0.3, 1.3), (1.2, 0.6, 1.3), (0.2, -1.3, 1.3), (1.2, -0.8, 1.3), (-1.2, 0.9, 1.3), (0.3, 1.3, 1.3))


def setup(cube):
    rng, xyz = cube.rng, cube.xyz.astype(np.float32)
    # Splinters: the lights nearest to each of some well spread points. The cuts come out slanted.
    seeds = [xyz[int(np.argmin(np.linalg.norm(xyz - (1.18, 1.18, 1.3), axis=1)))]]
    for _ in range(COUNT - 1):
        some = xyz[rng.integers(0, cube.n, 14)]
        far = np.linalg.norm(some[:, None] - np.array(seeds)[None], axis=2).min(axis=1)
        seeds.append(some[int(far.argmax())])
    seeds = np.array(seeds, np.float32)
    gaps = np.linalg.norm(xyz[:, None] - seeds[None], axis=2)
    order = np.argpartition(gaps, 1, axis=1)[:, :2]
    two = np.take_along_axis(gaps, order, 1)
    first = two.argmin(axis=1)
    mine = order[np.arange(cube.n), first]
    crack = np.abs(two[:, 0] - two[:, 1]) / 2  # metres to the nearest cut, about
    flat = np.stack((xyz[:, 0] + 0.35 * (1.3 - xyz[:, 2]), xyz[:, 1]), 1).astype(np.float32)
    home = np.stack((seeds[:, 0] + 0.35 * (1.3 - seeds[:, 2]), seeds[:, 1]), 1).astype(np.float32)
    front = np.flatnonzero((seeds[:, 2] > 0.95) & (np.arange(COUNT) > 0))
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "xyz": xyz, "seeds": seeds, "mine": mine, "crack": crack.astype(np.float32),
            "home": home, "off": flat - home[mine], "tilt": rng.uniform(0.6, 2.4, COUNT) * rng.choice([-1, 1], COUNT),
            "slide": rng.uniform(-1, 1, COUNT), "pace": rng.uniform(0.5, 1.4, COUNT) * rng.choice([-1, 1], COUNT),
            "late": np.linalg.norm(seeds - (0, 0, 1.3), axis=1) / 3.4, "front": front[rng.permutation(len(front))],
            "mate": np.argsort(np.linalg.norm(seeds[:, None] - seeds[None], axis=2), axis=1)[:, 1:3],
            "sung": np.zeros(COUNT), "knock": np.zeros(COUNT), "who": 0, "hit": 0, "turn": 0.0, "goal": 0.5, "ang": 0.5,
            "vein": 9.0, "vein_at": np.zeros(cube.n, np.float32), "sky": 0.0, "apart": 1.0}


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear, beats = m.ear, f.dt / m.span
    if f.discontinuity:
        s["sung"][:], s["knock"][:], s["vein"], s["apart"] = 0, 0, 9.0, 1.0
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    busy = max(m.drive, m.storm)
    beat = float(np.clip((busy - 0.35) / 0.3, 0, 1))
    mine = s["mine"]

    # --- how broken it is ---
    want = 1.0 if m.drops == 0 or busy < 0.45 else 0.0
    s["apart"] += (want - s["apart"]) * (1 - np.exp(-beats / 3.0))
    if m.drop:
        s["apart"] = 0.0
    fly = np.full(COUNT, s["apart"])
    if m.since < 3:  # home from the front outwards, the far ones last
        fly = 1 - np.clip(m.since * 1.5 - 1.3 * s["late"], 0, 1)
        fly = fly * fly * (3 - 2 * fly)
    scene = m.scene % 4 if m.drops and m.storm > 0.3 else 0
    if ear.kick and beat > 0.2:
        for k in (0, 3):  # one blow on the front, one behind
            spot = np.array(HITS[(s["hit"] + k) % len(HITS)]) * (1, 1, 1 if k == 0 else -1)
            gap = np.linalg.norm(s["seeds"] - spot, axis=1)
            s["knock"] = np.maximum(s["knock"], np.clip(1.6 - gap / 0.85, 0, 1))
            if k == 0:
                s["vein_at"] = np.linalg.norm(s["xyz"] - spot, axis=1)
        s["hit"] += 1
        s["goal"] += (0.9, -0.55, 0.7, 1.25)[s["hit"] % 4] * way
    if ear.snap and beat > 0.2 and s["vein"] > 1.2:
        s["vein"] = 0.0
    s["vein"] += beats
    s["knock"] *= np.exp(-beats / 0.55)
    s["ang"] += (s["goal"] - s["ang"]) * (1 - np.exp(-beats / 0.22))
    s["goal"] += 0.05 * beats * way * (1 - beat)
    s["turn"] += beats * way * (0.07 + 0.08 * beat)
    s["sky"] += beats * way * (0.045 + (0.10 + 0.22 * ear.rumble) * beat)

    # --- each splinter's own view of the sky ---
    drift = s["tilt"] + s["pace"] * s["turn"]
    if scene == 3:  # for eight bars they all spin where they are
        fly = np.maximum(fly, 0.42)
        drift = s["pace"] * s["turn"] * 7
    out = np.clip(fly + 0.7 * s["knock"], 0, 1.2)
    bend = drift * out
    if scene == 1:  # the glass folds down the middle and the halves tip against each other
        bend = bend + np.where(s["home"][:, 0] > 0.2, 0.75, -0.75)
    co, si = np.cos(s["ang"] + bend), np.sin(s["ang"] + bend)
    ha, hb = np.cos(s["ang"]), np.sin(s["ang"])
    base = s["home"] @ np.array([ha, hb])
    if scene == 2:  # and here it is seen in rings, out from the middle of the front
        base = np.hypot(s["home"][:, 0], s["home"][:, 1])
        r = s["home"] / np.maximum(base, 0.2)[:, None]
        co, si = r[:, 0] * np.cos(bend) - r[:, 1] * np.sin(bend), r[:, 1] * np.cos(bend) + r[:, 0] * np.sin(bend)
    base = base + s["slide"] * out * 0.9
    view = s["off"][:, 0] * co[mine] + s["off"][:, 1] * si[mine] + base[mine]
    at = (view * 0.35 - s["sky"]) % 1.0
    cut = lambda a, b: np.clip((at - a) * 28, 0, 1) * np.clip((b - at) * 28, 0, 1)
    second = m.drops >= 2 and busy > 0.4
    wide = 0.05 + 0.05 * ear.rumble * beat
    cold, deep = (c["dawn"], c["violet"]) if second else (c["ice"], c["steel"])
    glass = (cut(0.10, 0.36 + wide)[:, None] * cold * (0.80 + 0.12 * beat)
             + cut(0.36 + wide, 0.42 + wide)[:, None] * c["glint"] * 0.95
             + cut(0.62 - 0.08 * (1 - beat), 0.79)[:, None] * deep * (0.7 + 0.1 * beat))
    if second:  # a cold bar stays among the dawn ones
        glass += cut(0.86, 0.95)[:, None] * c["ice"] * 0.7
    # The black between them opens as they slide apart
    part = 0.014 + 0.05 * np.clip(out, 0, 1)
    whole = np.clip((s["crack"] - part[mine]) * 45, 0, 1)
    here = np.ones(COUNT)
    gone = m.drops == 1 and s["apart"] < 0.6
    if gone:
        here[0] = 0.0
        here[s["mate"][0]] = 0.75
    glass *= (whole * here[mine])[:, None]
    rgb += glass * (alive * (0.8 + 0.2 * beat) * (1 - 0.35 * h.shine))

    # --- the snare runs along the cracks from the last blow ---
    if s["vein"] < 1.6:
        ring = s["vein"] * 3.4
        line = np.clip(1.25 - s["crack"] / 0.036, 0, 1) * np.clip((ring - s["vein_at"]) * 6, 0, 1)
        rgb += c["glint"] * (line * np.exp(-s["vein"] / 0.5) * beat * alive)[:, None]
    # The hole has a thin bright rim
    if gone:
        rim = (mine != 0) & (s["crack"] < 0.05) & (np.linalg.norm(s["xyz"] - s["seeds"][0], axis=1) < 0.62)
        rgb += c["glint"] * (rim * 0.5 * (1 - s["apart"]))[:, None]
    if m.since < 1.5:  # the lock: every cut glints as its piece arrives
        rgb += c["glint"] * (np.clip(1.4 - s["crack"] / 0.05, 0, 1) * np.exp(-np.square((m.since * 1.5 - 1.3 * s["late"][mine] - 0.8) / 0.25)))[:, None]
    rgb *= m.light

    # --- the singer: one splinter at a time, all of it rose ---
    if h.note:
        s["who"] = (s["who"] + 1) % len(s["front"])
    s["sung"] *= np.exp(-beats / 0.9)
    if h.on:
        me = s["front"][s["who"]]
        s["sung"][me] = max(s["sung"][me], 0.55 + 0.45 * h.level)
        for k in s["mate"][me]:
            s["sung"][k] = max(s["sung"][k], 0.45 * h.level)
    sung = s["sung"].copy()
    if second:
        sung[0] = max(sung[0], 0.8 + 0.2 * h.level)  # the missing piece is back
    glow = sung[mine] * np.clip((s["crack"] - 0.012) * 45, 0, 1)
    own = np.clip(glow * 1.6, 0, 1)[:, None]
    rgb *= 1 - own * m.hero_light
    rgb += (c["rose"] * 1.05 + c["glint"] * 0.12) * (glow * alive * m.hero_light)[:, None]
