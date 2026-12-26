"""A finishing school in the small hours. Four stiff chalk-white figures walk the floor square in step with the
synth, a quarter of a side on every beat, each with a flame-orange crop and a white book level on its head. They
only stand up in full when they reach a post. A cold green cane leans along behind and taps on the snare, and the
riff itself is an orange block that jumps along the front top edge to the pitch. At the drop all four stop dead at
the corners and tip their heads, the books crash through the floor in loose white pages, the cane is snapped in
two, and orange blazes on every post. After that the figures are ink, walking through the orange."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Sweet Dreams (Are Made of This) - Remastered", "artist": "Eurythmics", "bpm": 125.16, "seconds": 216}
SWATCHES = {"chalk": "#f4f1e6", "flame": "#ff5a0a", "cane": "#10ff8a", "floor": "#6f86a8"}


def setup(cube):
    g = Place(cube)
    f32 = lambda m: np.asarray(m, np.float32)
    x, y, z = f32(g.x), f32(g.y), f32(g.z)
    # The way round the floor, 0-4: along the front from left to right, then on round the back
    front_way = np.abs(z) >= np.abs(x)
    way = np.where(front_way, np.where(z > 0, (x + 1) / 2, 2 + (1 - x) / 2), np.where(x > 0, 1 + (1 - z) / 2, 3 + (z + 1) / 2))
    top, floor, front = y > 0.82, y < -0.82, z > 0.82
    post = ~top & ~floor
    # Loose pages: little stretches of frame, each with its own number
    cell = (np.floor((x + 1) * 5) * 121 + np.floor((y + 1) * 5) * 11 + np.floor((z + 1) * 5)).astype(int)
    page = cube.rng.random(cell.max() + 1)[cell]
    # The figure from the ground up: shoes, ink gap, body, collar gap, crop, book
    stripe = ~((np.abs(y + 0.74) < 0.07) | (np.abs(y + 0.02) < 0.06) | (np.abs(y - 0.46) < 0.05))
    crop = (y > 0.52) & (y < 0.82)
    return {"hero": Hero("lead", 200, 900), "score": Score(fade=False), "x": x, "y": y, "z": z, "way": f32(way),
            "top": f32(top), "floor": f32(floor), "front": f32(front), "post": f32(post), "ftop": f32(front & top),
            "chalk": f32(stripe & ~crop), "crop": f32(crop), "page": f32(page), "tile": np.floor(way * 4).astype(int) % 2,
            "near": f32(0.5 + 0.5 * (z + 1) / 2), "lean": f32(np.where(x > 0, 1, -1) * z * 0.12 + x * 0.12),
            "step": 0, "phase": 0.0, "since": 999.0, "drops": 0, "age": 0.0, "fast": 0.0, "slow": 0.0, "mid": 0.0,
            "full": 1e-3, "big": 0.0, "on": False, "rest": False, "spot": 0.0, "goal": 0.0, "hit": 0.0, "kick": 9.0, "tap": 9.0}


def render(f, rgb):
    q, c, h = f.state, f.colour, f.state["hero"]
    s = q["score"].follow(f, h)
    ear, beats, dt = s.ear, f.dt / s.span, f.dt
    if f.discontinuity:
        q.update(since=999.0, drops=0, age=0.0, fast=0.0, slow=0.0, mid=0.0, full=1e-3, big=0.0, on=False, rest=False)
    alive = min(1.0, 3 * f.energy)

    # --- how loud it is, against the loudest so far and against the last few bars
    wave = f.audio.wave
    loud = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) > 32 else 0.1 * float(f.audio.level)
    q["age"] += beats
    for name, over in (("fast", 1.0), ("mid", 2.0), ("slow", 6.0)):
        q[name] += (loud - q[name]) * (1 - float(np.exp(-dt / min(over, 0.05 + q["age"] * s.span))))
    q["full"] = max(q["full"] * float(np.exp(-dt / 300)), q["mid"], 1e-3)
    part_of = q["mid"] / q["full"]
    q["since"] = min(999.0, q["since"] + beats)
    q["phase"] = min(1.0, q["phase"] + beats)
    q["kick"] += beats
    q["tap"] += beats
    if ear.kick:
        q["kick"] = 0.0
    if ear.snap and q["tap"] > 0.9:
        q["tap"] = 0.0
    if q["age"] > 24 and q["slow"] < 0.85 * q["full"]:
        q["rest"] = True  # only a quieter stretch earns a drop
    drop = q["rest"] and ear.beat and q["age"] > 24 and q["since"] > 32 and (q["fast"] > 1.16 * q["slow"] or s.drop)
    if ear.beat:
        q["phase"] = 0.0
        if q["since"] > 4:
            q["step"] += 1
    if drop:
        q["since"], q["on"] = 0.0, True
        q["drops"] += 1
        q["rest"] = False
        q["step"] = 4 * round(q["step"] / 4)  # caught on the corners
    elif q["since"] > 32 and part_of < 0.80:
        q["on"] = False
    elif q["drops"] and part_of > 0.92:
        q["on"] = True
    q["big"] += (q["on"] - q["big"]) * (1 - float(np.exp(-beats / 0.8)))
    since = q["since"]
    big = 1.0 if since < 4 else q["big"]
    second = q["drops"] and int(since // 32) % 2 == 1  # every eight bars they swap places with the light
    still = since < 4
    kick, tap = float(np.exp(-q["kick"] / 0.5)), float(np.exp(-q["tap"] / 0.5))
    weight = float(np.clip((part_of - 0.55) / 0.4, 0.3, 1))
    near = q["near"]

    # --- the walk: a stiff step, then a pose
    go = 0.0 if still else min(1.0, q["phase"] / 0.4)
    go = go * go * (3 - 2 * go)
    walked = (q["step"] - 1 + go) / 4 if not still else q["step"] / 4
    paces = (0.0, 1.0, 2.0, 3.0)
    figure, cane = np.zeros_like(near), np.zeros_like(near)
    tip = q["lean"] * min(1.0, since / 0.4) * (q["y"] > 0.4) if still else 0.0
    for i, start in enumerate(paces):
        gap = (q["way"] - start - walked + tip + 2) % 4 - 2
        figure = np.maximum(figure, inside(np.abs(gap) - 0.15, 0.01))
        if not still:
            cane = np.maximum(cane, inside(np.abs(gap + 0.36 + 0.10 * q["y"]) - 0.035 - 0.03 * tap, 0.01))

    # --- the room
    tiles = q["floor"] * (q["tile"] == q["step"] % 2)
    rgb += c["floor"] * (tiles * (0.18 + 0.24 * q["front"] + 0.12 * kick) * near * alive * (1 - figure))[:, None]

    # --- after the drop the light is orange, and they are ink
    if big > 0.01:
        if second and not still:
            field = q["front"] * (q["top"] + q["floor"]) * (0.5 + 0.2 * kick)
            ink = 0.0
        else:
            field = q["post"] * inside(np.abs(q["y"]) - 0.62 - 0.22 * kick - (0.2 if still else 0.0)) * (0.7 + 0.3 * kick)
            ink = 1.0
        rgb *= (1 - figure * big)[:, None]
        rgb += c["flame"] * (field * near * (1 - figure * ink) * big * alive)[:, None]
    else:
        ink = 0.0
    shown = 1 - ink * big if not still else 0.0
    white = figure * near * alive * shown * weight
    rgb += c["chalk"] * (white * (q["chalk"] * (1 - q["top"]) * 0.8 + q["top"]))[:, None]
    rgb += c["flame"] * (white * q["crop"])[:, None]
    if ink and not still:  # the ink figures keep their books, and a chalk line down each side
        rgb += c["chalk"] * (figure * near * alive * big * (q["top"] + 0.7 * q["floor"]))[:, None]
    rgb += c["cane"] * (cane * (0.55 + 0.45 * tap) * near * alive * max(weight, big))[:, None]

    # --- the crash
    if since < 6:
        fall = 1.05 - 2.3 * min(1.0, since / 0.9) ** 2
        book = inside(np.abs(q["y"] - fall) - 0.16, 0.02) * (since < 1.3)
        rgb *= (1 - book)[:, None]
        rgb += c["chalk"] * (book * near)[:, None]
        if since > 0.7:  # loose pages thrown up from the floor, thinning out as they settle
            t = since - 0.7
            puff = -1.1 + 2.2 * (1 - np.exp(-t / 0.8))
            pages = (q["page"] < 0.42 * (1 - t / 5.3)) * (q["y"] < puff)
            rgb *= (1 - 0.8 * pages)[:, None]
            rgb += c["chalk"] * (pages * near * 0.95)[:, None]
        if since < 3:  # the cane snaps in the middle of the front, half each way
            out = np.where(q["top"] > 0, np.abs(q["x"]), 1 + (1 - q["y"]))
            half = q["front"] * inside(np.abs(out - 0.25 - 1.1 * since) - 0.28, 0.02)
            rgb *= (1 - half)[:, None]
            rgb += c["cane"] * half[:, None]

    # --- the riff: one orange block on the front top edge, as far along as the note is high
    if h.note:
        q["goal"] = float(np.clip(2.4 * h.pitch - 1.0, -0.8, 0.8))
        q["hit"] = 1.0
    q["hit"] *= float(np.exp(-beats / 0.8))
    q["spot"] += (q["goal"] - q["spot"]) * (1 - float(np.exp(-beats / 0.06)))
    show = max(h.shine, q["hit"]) * alive
    if show > 0.02 and since > 1.5:
        block = q["ftop"] * inside(np.abs(q["x"] - q["spot"]) - 0.15 - 0.08 * q["hit"], 0.02)
        rim = q["ftop"] * skin(np.abs(q["x"] - q["spot"]) - 0.30, 0.08)
        rgb *= (1 - np.maximum(block, rim) * show)[:, None]
        rgb += (c["flame"] * (1 - 0.35 * q["hit"]) + c["chalk"] * 0.35 * q["hit"]) * (block * show)[:, None]
