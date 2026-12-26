"""New Year rice cakes pounded against the clock. A steaming white lump sits on the floor, showing only where
it bulges through the four bottom rails. Pale wooden mallets drop down the left posts, then the right, and
land on the beat, and between the blows a coral hand darts in along the floor to turn the dough. Each part of
the song leaves less room for the fingers. At the drop the hand snatches clear and every mallet lands at once:
the dough sticks to them and is pulled up the posts in white strings that neck, thin and snap. Later the
mallets go round one after another, hands clap across the roof, and the lump is batted through the air.
"""
import numpy as np

from cube_dance.songkit import Hero, Score, ball

API = 1
SONG = {"title": "Push The Tempo (Odd Mob Extended)", "artist": "Sub Focus, Katy B", "bpm": 136.0, "seconds": 268}
SWATCHES = {"rice": "#fff4f0", "wood": "#d98a4a", "hand": "#ff3a4c", "steam": "#6a78b8"}
ROUND = np.array([0.0, 1.0, 3.0, 2.0])  # the posts in order, going round: x-z-, x-z+, x+z+, x+z-


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    col = (x > 0) * 2 + (z > 0)
    ox, oz = np.abs(x) > 1.15, np.abs(z) > 1.15
    upright = (np.abs(x) > 0.95) & (np.abs(z) > 0.95)
    return {"voice": Hero("voice", 250, 1400), "score": Score(), "x": x, "y": y, "z": z, "col": col,
            "upright": upright, "bar": np.where(ox & oz, 0, np.where(ox, 1, np.where(oz, 2, 3))),
            "floor": y < -0.95, "roof": y > 0.95, "frontal": (np.abs(z) > 0.95), "sideways": np.abs(x) > 0.95,
            "clock": 0.0, "hit": np.full(4, 9.0), "was": np.zeros(4), "squash": 0.0, "push": 0.0, "turns": 0.0,
            "fold": 0.0, "steam": 0.0, "stir": 0.0}


def fingers(gap, spread=0.115):
    """Four fingers side by side. ``gap`` is metres behind the fingertip side."""
    return (gap > 0) & (gap < 4 * spread) & (gap % spread < 0.62 * spread)


def render(f, rgb):
    g, c = f.state, f.colour
    voice = g["voice"]
    s = g["score"].follow(f, voice)
    beats = f.dt / s.span
    x, y, z, col = g["x"], g["y"], g["z"], g["col"]
    if f.discontinuity:
        g["hit"][:] = 9.0
        g.update(clock=0.0, squash=0.0, push=0.0)
    # A beat counter that stays locked to the music's own
    g["clock"] += beats
    miss = (f.audio.beat - g["clock"] + 0.5) % 1.0 - 0.5
    g["clock"] += miss * min(1.0, 4 * beats)
    if s.drop:
        g["clock"] = 0.0
    clock = max(0.0, g["clock"])
    alive = 0.35 + 0.65 * min(1.0, 3 * f.energy)
    wild = s.storm > 0.4 and s.drops > 0
    scene = (s.scene + 2 * (s.drops - 1)) % 4 if wild else -1
    calm = not wild and s.drive < 0.35

    # --- when each mallet lands. One number a post: beats since its blow, and beats to its next ---
    if scene == 0:
        every, late = 2.0, np.zeros(4)
    elif scene == 1:
        every, late = 4.0, ROUND
    elif scene == 2:
        every, late = 4.0, np.zeros(4)
    else:
        gap = 2.0 if scene == 3 or s.opened < 32 and not s.drops else 0.5 if s.ear.lift > 0.6 else 1.0
        every, late = 2 * gap, np.array([0.0, 0.0, gap, gap])
    after = (clock - late) % every
    fall = min(0.62, 0.3 * every)
    down = 1 - np.square(1 - np.clip((every - after) / fall, 0, 1))
    lift = np.clip((after - 0.14) / (0.42 * every), 0, 1)
    height = np.minimum(down, lift * lift * (3 - 2 * lift))
    if calm:
        height = np.ones(4)
    landed = (after < g["was"] - 0.5 * every) & (not calm)
    if s.drop:
        landed[:] = True
    g["was"] = after
    g["hit"] = np.where(landed, 0.0, g["hit"] + beats)
    if landed.any():
        g["squash"] = 1.0
        side = float(landed[2:].any()) - float(landed[:2].any())
        g["push"] = -0.30 * side
        g["turns"] += 1.0
    g["squash"] *= np.exp(-beats / 0.40)
    g["push"] *= np.exp(-beats / 0.55)
    g["fold"] += (g["turns"] - g["fold"]) * (1 - np.exp(-beats / 0.15))

    # --- steam: slow soft puffs up the posts, only when nobody is pounding ---
    g["steam"] += beats * 0.10
    g["stir"] += ((0.55 if calm else 0.12 * (not wild)) - g["stir"]) * (1 - np.exp(-beats / 2.0))
    if g["stir"] > 0.02:
        puff = np.sin(2 * np.pi * (0.55 * y - g["steam"] * 2 + 0.27 * col)) + 0.5 * np.sin(5 * x + 3 * y - 6 * g["steam"])
        rgb += c["steam"] * (np.clip(puff - 0.45, 0, 1) * g["stir"] * g["upright"] * np.clip(1.1 - 0.5 * (y + 1.3), 0, 1) * alive)[:, None]

    # --- the lump: a squashed ball on the floor, lit where it bulges through the rails ---
    wide = 1.29 + 0.17 * g["squash"] + 0.09 * s.ear.thump - 0.05 * height.mean() + 0.02 * np.sin(np.pi * clock / 4)
    if scene == 3:
        wide -= 0.09
    lump = np.square((x - g["push"]) / wide) + np.square((y + 1.15) / 0.62) + np.square(z / wide) < 1
    seam = (0.25 + 0.42 * s.ear.rumble) * np.sin(1.7 * g["fold"])
    crease = np.abs(np.where(g["frontal"], x, z) - seam) < 0.035
    white = (0.38 + 0.19 * s.ear.rumble + 0.22 * g["squash"]) * (0.75 if calm else 1.0)
    rgb += c["rice"] * (lump * ~crease * white * alive)[:, None]

    # --- dough stuck to the mallets, pulled up in strings that neck and snap ---
    head = (-0.98 + 2.0 * height).astype(np.float32)[col]
    if wild:
        span = np.maximum(head + 1.15, 0.05)
        q = (y + 1.15) / span
        neck = 1 + 3 * np.abs(2 * q - 1) ** 1.4 - 1.2 * np.clip(span - 0.9, 0, 1)
        snap = np.clip((after / every - 0.52) / 0.22, 0, 1).astype(np.float32)[col]
        tight = g["upright"] & (q > 0) & (q < 1) & (g["bar"] < np.maximum(neck, 1.0))
        tight &= np.abs(q - 0.5) > 0.5 * np.maximum(snap, s.ear.crack)
        rgb += c["rice"] * (tight * (0.43 + 0.24 * s.ear.rumble) * (0.45 if scene == 2 else 1.0))[:, None]

    # --- the mallets: a wooden block, and two thin bars of handle above it ---
    if not calm:
        slant = 0.35 * (np.abs(x) - 1.15)
        block = g["upright"] & (np.abs(y - head - 0.10 - slant) < 0.19)
        fresh = np.exp(-g["hit"] / 0.25).astype(np.float32)[col]
        handle = g["upright"] & (y > head + 0.32) & (g["bar"] == 0)
        near = 1 - 0.55 * height.astype(np.float32)[col]           # dimmer up at the top, where it waits
        rgb += c["wood"] * (handle * 0.28 * near * alive)[:, None]
        rgb[block] = (c["wood"] * (0.95 * near[block])[:, None] + c["rice"] * (0.5 * fresh[block])[:, None]) * alive

    # --- the lump in the air, batted from side to side over the frame ---
    if scene == 3:
        t = clock % 4 / 2                                           # left to right, then back
        go = t if t < 1 else 2 - t
        there = (-1.25 + 2.5 * go, -0.55 + 5.6 * (t % 1) * (1 - t % 1), 0.95 * np.tanh(3 * np.cos(np.pi * clock / 8)))
        flying = ball(f.cube.xyz - np.array(there, np.float32), 0.72 + 0.08 * np.sin(2 * np.pi * clock))
        rgb[flying < 0.12] = 0
        rgb[flying < 0] = c["rice"] * 0.95
    rgb *= s.light

    # --- the hand ---
    glow = (0.62 + 0.38 * max(voice.level * voice.shine, 0.0)) * alive * s.hero_light
    if wild and (s.since < 2 or scene != 2 and max(voice.shine, s.ear.crack) < 0.25):
        return                                                      # snatched clear
    if wild or calm and s.togo > 8:
        # over the roof: in a drop hands clap in from both ends, in a breakdown one strokes slowly across
        if wild:
            way = max(s.ear.crack, voice.shine * abs(np.sin(np.pi * (clock + 0.5) / 2)) ** 0.7)
            tip = 1.25 - 1.18 * way
            pair = g["frontal"] if int(clock // 4) % 2 == 0 else g["sideways"]
            a = np.where(g["frontal"], x, z)
            behind = np.abs(a) - tip
            claw = g["roof"] & pair & (fingers(behind, 0.09 + 0.06 * s.ear.air) | (behind > 0.50))
            glow *= 0.72
        else:
            tip = 0.75 * np.sin(np.pi * clock / 8)
            claw = g["roof"] & (z > 0.95) & fingers(x - tip + 0.23)
            glow *= 0.45 + 0.55 * voice.shine
        rgb[claw] = c["hand"] * glow
        return
    blow = every / 2
    phase = (clock / blow) % 1.0
    turn = int(clock // blow) % 2                                   # whose blow it was. The other falls next
    away = 1.0 if turn == 1 else -1.0                               # come in on the side that has just been hit
    reach = float(np.sin(np.pi * np.clip((phase - 0.10) / 0.62, 0, 1)))
    if reach > 0.02 or calm:
        tip = 1.30 - 1.15 * (reach if not calm else 0.5)
        behind = x * away - tip
        claw = g["floor"] & g["frontal"] & (fingers(behind) | (behind > 0.50))
        round_it = g["floor"] & g["frontal"] & (behind > -0.09) & ~claw
        rgb[round_it] = 0
        rgb[claw] = c["hand"] * glow
