"""Taking down the wall. Seven tall concrete slabs stand shoulder to shoulder across the front, grey and shut, with
the far side of the cube nearly dark. Every kick is a hammer blow that throws sparks, the snare rattles the slabs, and
pinholes of gold start to come through.

At the drop a crane lifts slabs out by the top, the front posts first, and people pour through the gap: a stream of
gold and turquoise dots from the back of the cube, along the sides, out of the hole and up the front to the sky.
Each kick is a surge in the crowd. More slabs go every four bars until none is left, and then the last ones hop up
and down like gates nobody can shut. In a breakdown the wall is back and only the pinholes glitter.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Liberator", "artist": "Kove", "bpm": 174, "seconds": 231}
SWATCHES = {"slab": "#8794b0", "gold": "#ffa414", "sea": "#00d8b4", "spark": "#fff0c8"}
SLABS = 7
LIFTS = [3, 0, 6, 2, 4, 1, 5]  # the order they go


def setup(cube):
    x, y, z = cube.xyz.T
    u, v = (x + 1.35) / 2.7, (y + 1.35) / 2.7
    front, back = z > 1.0, z < -1.0
    ax, post = np.abs(x) / 1.35, np.abs(y) < 1.0
    # One long road for the crowd: out along the back, down the sides, out of the gap and up the front
    road = 1 + (z + 1.35) / 1.35
    road = np.where(back, np.where(post, np.abs(y) / 1.35, ax), road)
    road = np.where(front, np.where(np.abs(x) > 1.0, 3 + 2 * v, np.where(y < 0, 2 + ax, 5 + 1 - ax)), road)
    k = np.clip((u * SLABS).astype(int), 0, SLABS - 1)
    part = u * SLABS % 1
    joint = (part < 0.09) | (part > 0.91)
    # Pinholes: little pieces of the front, each with its own turn to break through
    cell = np.floor(u * 22).astype(int) * 40 + np.floor(v * 22).astype(int)
    turn = cube.rng.random(1000)[cell]
    spots = np.array([(-1.3, 0.5), (0.4, 1.3), (1.3, -0.4), (-0.5, -1.3), (-1.3, -0.7), (1.3, 0.8), (-0.6, 1.3), (0.7, -1.3)])
    return {
        "hero": Hero("lead", 400, 1000), "score": Score(), "at": Place(cube),
        "front": front, "road": road, "k": k, "v": v, "solid": front & ~joint, "turn": turn,
        "stain": 0.75 + 0.25 * np.sin(9 * v + 4 * k), "grain": cube.rng.random(cube.n),
        "far": [np.hypot(x - a, y - b) + 5.0 * ~front for a, b in spots],
        "up": np.zeros(SLABS), "holes": 0.0, "flow": 0.0, "kick": 9.0, "snare": 9.0, "kicks": 0, "snares": 0,
        "arrived": 999.0, "open": False, "calm": 0.0, "steady": 0.0, "age": 0.0, "fast": 0.0, "slow": 0.0, "blows": [], "blow": 0,
    }


def render(f, rgb):
    q, c, h = f.state, f.colour, f.state["hero"]
    s = q["score"].follow(f, h)
    ear, beats, drive = s.ear, f.dt / s.span, s.drive
    if f.discontinuity:
        q.update(kick=9.0, snare=9.0, arrived=999.0, open=False, age=0.0, fast=0.0, slow=0.0, holes=0.0, blows=[])
        q["up"][:] = 0
    for name in ("kick", "snare", "arrived", "age"):
        q[name] += beats
    alive = min(1.0, 3 * f.energy)

    # --- the weight arriving, which this song does before its marked chorus too
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else f.audio.level
    q["fast"] += (loud - q["fast"]) * (1 - np.exp(-beats / 0.8))
    q["slow"] += (loud - q["slow"]) * (1 - np.exp(-beats / min(14, 1 + q["age"] / 3)))
    jump = ear.beat and drive > 0.7 and q["age"] > 32 and q["arrived"] > 40 and q["fast"] > 1.35 * q["slow"]
    q["steady"] = q["steady"] + beats if drive > 0.8 else 0.0
    # once it has come down, the wall can't stay shut while the drums are at full weight
    again = s.drops > 0 and not q["open"] and q["steady"] > 2 and ear.beat and s.togo > 8
    if s.drop or jump or again:
        q["arrived"], q["open"] = 0.0, True
    q["calm"] = q["calm"] + beats if drive < 0.5 else 0.0
    if q["calm"] > 10:
        q["open"] = False
    opened = q["open"]
    hold = float(np.clip((s.togo - 0.5) / 7.5, 0, 1)) if s.togo < 8 else 1.0  # the wall slams shut before a drop

    kick = snare = False
    if drive > 0.3:
        if ear.kick and q["kick"] > 0.8 or ear.beat and q["kick"] > 2.4:
            kick, q["kick"], q["kicks"] = True, 0.0, q["kicks"] + 1
        elif (ear.snap and q["snare"] > 1.4 or ear.beat and q["snare"] > 2.4) and q["kick"] > 0.4:
            snare, q["snare"], q["snares"] = True, 0.0, q["snares"] + 1
    thump, crack = np.exp(-q["kick"] / 0.5) * drive, np.exp(-q["snare"] / 0.45) * drive

    # --- the slabs, and how far the crane has each one off the ground
    want = np.zeros(SLABS)
    if opened and hold > 0.95:
        gone = 3 + int(q["arrived"] // 16)
        want[LIFTS[:gone]] = 1.15
        if gone > SLABS:  # gates that hop with the kick, in turn
            down = np.arange(SLABS) % 2 == q["kicks"] % 2
            want[down] = 0.45 + 0.7 * (1 - thump)
    pace = 1 - np.exp(-beats / (0.35 if opened else 0.8))
    q["up"] += (want - q["up"]) * pace
    swing = 0.03 * np.sin(2.2 * q["arrived"]) * np.exp(-q["arrived"] / 10)
    bottom = q["up"][q["k"]] + swing * (q["up"][q["k"]] > 0.05)
    stands = q["solid"] & (q["v"] >= bottom)
    rattle = crack * (np.arange(SLABS) % 2 == q["snares"] % 2)
    grey = (0.24 + 0.80 * rattle)[q["k"]] * q["stain"] * alive * (0.45 + 0.55 * hold)
    rgb += c["slab"] * (stands * grey)[:, None]
    lip = q["solid"] & (np.abs(q["v"] - bottom) < 0.045) & (bottom > 0.04)
    rgb += c["spark"] * (lip * 0.9 * alive)[:, None]

    # --- light coming through
    if drive > 0.5 and not opened:
        q["holes"] = min(0.42, q["holes"] + beats / 380)
    elif opened:
        q["holes"] = 0.14
    shine = 0.45 + 0.55 * np.sin(6.283 * (q["turn"] * 9 + 0.12 * q["age"])) ** 2
    hole = stands & (q["turn"] < max(q["holes"], 0.10))
    rgb *= (1 - 0.8 * hole)[:, None]
    rgb += c["gold"] * (hole * shine * alive * hold * (0.55 + 0.5 * thump))[:, None]

    # --- the crowd
    q["flow"] += beats * (0.12 + (0.55 + 1.5 * thump) * drive * (1.0 if opened else 0.25))
    place = q["road"] * 2.4 - q["flow"]
    who = np.floor(place)
    size = np.where(q["front"], 0.44 + 0.22 * thump, 0.20 + 0.16 * thump)
    dots = (place - who < size) & ~(q["front"] & (q["v"] >= bottom))
    free = q["front"] * 1.0 if opened else np.zeros_like(place)
    behind = ~q["front"] * ((0.55 + 0.45 * thump) * drive if opened else 0.15 + 0.12 * thump)
    crowd = dots * np.maximum(free * (0.70 + 0.45 * thump), behind) * alive * hold
    gold = (who % 2 == 0) if opened else np.zeros(len(who), bool)
    rgb += c["gold"] * (crowd * gold)[:, None] + c["sea"] * (crowd * ~gold)[:, None]
    if opened:  # the drop itself: light bursts out of the gap, and later the snare fires it up the posts
        rush = q["arrived"] * 1.6
        burst = np.clip(1 - np.abs(q["road"] - 2 - rush) / 0.8, 0, 1) * (rush < 5) * q["front"]
        rgb += c["spark"] * (burst * 0.9)[:, None]
        if crack > 0.03:
            shot = 3 + 3.2 * min(q["snare"] / 0.9, 1.2)
            bar = np.clip(1.4 - np.abs(q["road"] - shot) / 0.45, 0, 1) * q["front"] * (q["v"] < bottom)
            rgb += c["sea"] * (bar * min(1.0, 1.6 * crack) * hold)[:, None]
    rgb *= (1 - 0.3 * h.shine * (drive < 0.5)) * s.light

    # --- the hammers: one blow for each kick on the wall, and one for each note of the lead
    if h.note or kick and not opened:
        q["blow"] += 1
        q["blows"] = q["blows"][-3:] + [[0.0, q["blow"] * 3 % 8, 1.0 if h.note else 0.8]]
    for one in q["blows"]:
        one[0] += beats
        if one[0] < 2:
            reach = 0.18 + 0.85 * one[0]
            ring = np.clip((0.16 - np.abs(q["far"][one[1]] - reach)) * 12, 0, 1) + (q["far"][one[1]] < 0.22) * (one[0] < 0.5)
            bits = ring * (q["grain"] > 0.2 + 0.4 * one[0]) * np.exp(-one[0] / 0.7) * one[2]
            rgb += c["spark"] * (bits * alive * s.hero_light * (0.5 + 0.5 * hold))[:, None]
