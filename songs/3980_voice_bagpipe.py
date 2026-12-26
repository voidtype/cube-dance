"""A bagpipe wakes up in a silent room. A slack tartan bag in green and wine lies along the floor, and
with each verse a breath goes in and it rounds up the posts, groaning on every kick. Long black pipes
ringed with ivory lift their heads out of it one after another. Handclaps land on the floor in front
like boots gathering. The voice, and later the pipes, are blue fingers running along the top front rail.

Chorus: the squeeze. The bag heaves up to half the cube, gold air stands in every pipe and spills
along the roof from the pipe heads. Second chorus: the crossed lacing in the corners turns into white
saltires that answer the claps, and the gold runs the other way round the roof."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "You're The Voice", "artist": "John Farnham", "bpm": 170.63, "seconds": 302}
SWATCHES = {"green": "#00642c", "wine": "#8c0626", "thread": "#ffc02e", "gold": "#ff9a10",
            "ivory": "#fff0cf", "finger": "#1c6bff", "tip": "#bfe2ff", "wood": "#3a1420"}
STEPS = np.array([-0.45, 0.45, -0.15, 0.7, 0.15, -0.7])


def setup(cube):
    at = Place(cube)
    front = at.z > 0.8
    side = np.abs(at.x) > 0.8
    along = np.where(front | (at.z < -0.8), at.x, at.z)  # the way a rail runs
    along = np.where(at.post, at.x * 0.2, along)
    pipe = np.where(at.z > 0, np.where(at.x < 0, 0, 1), 2)  # left, right, and the pair at the back
    saltire = np.asarray(cube.diagonals).astype(float)
    return {"hero": Hero("voice", 330, 1450), "score": Score(), "at": at, "front": front, "side": side,
            "along": along, "pipe": pipe, "saltire": saltire,
            "column": at.post,
            "roof": at.up > 0.86, "head": at.corner & (at.up > 0.5) & (at.z > 0),
            "sack": np.where((at.z < -0.8) & ~at.post, 0.0, 1.0).astype(np.float32),
            "rail": np.flatnonzero((at.up > 0.86) & front & ~at.corner),
            "floor": np.flatnonzero((at.up < 0.14) & (at.z > -0.7) & ~at.post & ~at.corner),
            "bag": 0.1, "lift": np.zeros(3), "kick": 0.0, "flow": 0.0, "weave": 0.0, "clap": 0.0,
            "step": 0, "keys": [], "bloom": 0.0, "shaft": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    at, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, span = s.ear, s.span
    if f.discontinuity:
        st["keys"].clear()
    beats = dt / span
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive, s.storm
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))

    # The last bar before a chorus: the piper holds his breath and everything draws in
    hold = float(np.clip((s.togo - 0.5) / 6, 0, 1)) if s.togo < 7 else 1.0
    if s.drop:
        st["bloom"], st["kick"] = 1.0, 1.0
    st["bloom"] *= np.exp(-beats / 10)
    if ear.kick:
        st["kick"] = 1.0
    st["kick"] *= np.exp(-beats / 1.0)
    if ear.snap:
        st["clap"], st["step"] = 1.0, st["step"] + 1
    st["clap"] *= np.exp(-beats / 0.9)
    kick, clap = st["kick"], st["clap"]

    # --- the bag
    breath = 0.5 - 0.5 * np.cos(2 * np.pi * f.t / (16 * span))
    acts = min(3, s.opened // 32) if not s.drops else 3
    full = 0.11 + 0.07 * breath + 0.04 * acts * drive + 0.12 * storm + 0.10 * st["bloom"]
    st["bag"] = ease(st["bag"], full * (0.35 + 0.65 * hold), 1.2)
    st["weave"] += beats * (0.03 + 0.10 * drive)
    top = st["bag"] * (1 + 0.45 * kick * drive) + 0.05 * np.sin(2.2 * at.x + 1.7 * at.z + st["weave"] * 5)
    cloth = np.clip((top - at.up) * 14, 0, 1) * st["sack"]
    u = st["along"] * 1.5 + 0.12 * kick * np.sign(st["along"])
    v = at.up * 3.4 - st["weave"]
    wu, wv = u % 1.0, v % 1.0
    wide = np.where(at.post, wv < 0.42, wu < 0.42).astype(float)
    line = np.where(at.post, np.abs(wv - 0.71) < 0.055, np.abs(wu - 0.71) < 0.055).astype(float)
    gap = np.where(at.post, np.abs(wv - 0.49) < 0.10, np.abs(wu - 0.49) < 0.10)
    glow = cloth * ~gap * alive * (0.42 + 0.35 * ear.rumble + 0.55 * kick * drive) * (0.5 + 0.5 * hold)
    rgb += c["green"] * (glow * (1 - wide) * (1 - line) * 1.25)[:, None]
    rgb += c["wine"] * (glow * wide)[:, None]
    rgb += c["thread"] * (glow * line * 0.9)[:, None]
    # its rounded back catches the light
    rgb += c["thread"] * (np.clip(1 - np.abs(top - at.up) * 26, 0, 1) * st["sack"] * alive * (0.25 + 0.6 * kick) * hold)[:, None]

    # --- the pipes lift their heads one after another
    for i in range(3):
        due = drive * np.clip(s.opened / 24 - i * 0.9, 0, 1) if not s.drops else max(0.45, drive)
        st["lift"][i] = ease(st["lift"][i], due * (0.45 + 0.55 * hold), 5.0 if not s.drop else 0.2)
    head = st["bag"] + (1.02 - st["bag"]) * st["lift"][st["pipe"]]
    pipe = st["column"] * np.clip((head - at.up) * 20, 0, 1) * np.clip((at.up - top) * 14, 0, 1) * alive
    ring = np.abs((at.up * 4.0) % 1.0 - 0.5) < 0.085
    tip = st["column"] * (np.abs(at.up - head + 0.03) < 0.04) * (st["lift"][st["pipe"]] > 0.05) * alive
    rgb += c["wood"] * (pipe * 0.45)[:, None]
    rgb += c["ivory"] * (np.maximum(pipe * ring * (0.45 + 0.6 * clap * drive), tip * 0.9))[:, None]
    # air through them: gold slugs that leave on the beat, a steady shaft in the chorus
    st["flow"] += beats * (0.25 + 0.25 * storm)
    slug = ((at.up * 1.3 - st["flow"] - 0.33 * st["pipe"]) % 1.0) > 0.66 - 0.24 * storm
    st["shaft"] = ease(st["shaft"], drive * (0.35 + 0.65 * storm), 0.8)
    rgb += c["gold"] * (pipe * slug * ~ring * st["shaft"] * (0.5 + 0.6 * kick) * hold)[:, None]
    # and out along the roof from each head
    reach = (0.15 + 0.55 * storm + 0.25 * st["bloom"]) * (0.55 + 0.45 * kick)
    turn = -1 if s.drops >= 2 else 1
    puffs = ((at.arm * 1.5 - turn * st["flow"] * 1.5) % 1.0) < 0.6
    roof = st["roof"] * ~st["front"] * ~at.corner * (at.arm < reach * 1.25) * puffs
    rgb += c["gold"] * (roof * st["shaft"] * alive * (0.35 + 0.55 * kick) * hold)[:, None]
    rgb += c["gold"] * (st["head"] * storm * kick * alive)[:, None]

    # --- handclaps: boots on the floor in front
    n, floor = st["step"], st["floor"]
    for k in (0, 1):
        spot = STEPS[(2 * n + k) % 6]
        boot = np.abs(st["along"][floor] - spot) < 0.11
        rgb[floor] += c["ivory"] * (boot * clap * alive * 1.2 * hold)[:, None]
    if s.drops >= 2:
        rgb += c["tip"] * (st["saltire"] * clap * alive * (0.35 + 0.65 * storm) * np.where(at.z > 0, 1.1, 0.7))[:, None]

    rgb *= s.light * (1 - 0.25 * h.shine)
    # --- the fingers
    if h.note:
        st["keys"] = st["keys"][-4:] + [[0.0, h.pitch]]
    if st["keys"] and h.on:
        st["keys"][-1][1] += (h.pitch - st["keys"][-1][1]) * min(1.0, dt * 14)
    rail, rx = st["rail"], at.x[st["rail"]]
    fingers = np.zeros((len(rail), 3), np.float32) + c["finger"] * (alive * (0.04 + 0.07 * h.level))
    for i, key in enumerate(st["keys"]):
        held = h.on and i == len(st["keys"]) - 1
        key[0] += 0 if held else beats
        fade = np.exp(-key[0] / 0.9)
        if fade < 0.04:
            continue
        x = -0.68 + 1.36 * key[1]
        press = np.clip((0.21 - np.abs(rx - x)) * 14, 0, 1)
        fingers += (c["tip"] * fade + c["finger"] * 0.8) * (press * fade * 1.3 * alive)[:, None]
    rgb[rail] += fingers * s.hero_light
