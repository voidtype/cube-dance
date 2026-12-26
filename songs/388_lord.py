"""Strict black and white: a ragged lid of heavy cloud over the cube with one hole in it, and a single
hard shaft of light that leans across the front like a finger. Its foot steps with the kick, its top is
jerked along by the snare, and it swells with the voice. At the drop the lid tears from the middle
outwards and a shaft stands in every corner; then they lean, turn, go black against white cloud, and split."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Lord", "artist": "High Contrast", "bpm": 173, "seconds": 273}
SWATCHES = {"white": "#ffffff", "cloud": "#dfe3ea"}
STEPS = (-0.92, 0.35, 0.92, -0.35, 0.92, -0.92, -0.2, 0.92)  # where the finger points next, mostly down a front post


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # Once round the cube from the front left post: 0 to 1 is the front, and every post is a whole number
    front, right, back = (z >= np.abs(x)), (x > np.abs(z)), (-z >= np.abs(x))
    ring = np.where(front, (x + 1) / 2, np.where(right, 1 + (1 - z) / 2, np.where(back, 2 + (1 - x) / 2, 3 + (z + 1) / 2)))
    return {"hero": Hero("voice", 280, 1200), "score": Score(), "ring": ring.astype(np.float32),
            "x": x.astype(np.float32), "y": y.astype(np.float32), "z": z.astype(np.float32),
            "down": ((1 - y) / 2).astype(np.float32), "face": np.where(z > 0.55, 1.0, 0.0).astype(np.float32),
            "rag": (0.12 * np.sin(9 * x + 5 * z) + 0.08 * np.sin(17 * z - 11 * x)).astype(np.float32),
            "drift": 0.0, "top": -0.6, "foot": -0.92, "top_to": -0.6, "foot_to": -0.92, "n": 0, "m": 0,
            "tear": 0.0, "lean": 0.0, "turn": 0.0, "turn_to": 0.0, "stamp": 0.0, "clap": 0.0, "busy": 0.0}


def render(f, rgb):
    st = f.state
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, span = s.ear, f.dt, s.span
    beats = dt / span * (0 if f.freeze else 1)
    way = -1 if f.reverse else 1
    white, grey = f.colour["white"], f.colour["cloud"]
    x, y, down, ring = st["x"], st["y"], st["down"], st["ring"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(tear=0.0, turn=0.0, turn_to=0.0, lean=0.0, stamp=0.0, clap=0.0)

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- what the drums do ---
    if ear.kick:
        st["n"] += 1
        st["foot_to"], st["stamp"] = STEPS[st["n"] % 8], 1.0
    if ear.snap and s.drive > 0.4:
        st["m"] += 1
        st["top_to"], st["clap"] = STEPS[(3 * st["m"] + 2) % 8], 1.0
        st["turn_to"] += 0.5 * way
    st["stamp"] *= np.exp(-beats / 0.55)
    st["clap"] *= np.exp(-beats / 0.55)
    storm = s.storm if s.drops else 0.0
    big = max(storm, 0.0)
    ease("busy", s.drive, 1.0)
    if s.drive < 0.4 and h.note:  # with no drums the voice moves the finger instead
        st["n"] += 1
        st["foot_to"] = STEPS[st["n"] % 8]
    slow = 0.18 if s.drive > 0.4 else 1.6
    ease("foot", st["foot_to"], slow)
    ease("top", st["top_to"] if s.drive > 0.4 else 0.55 * np.sin(st["drift"] * 0.5), slow)
    ease("turn", st["turn_to"], 0.22)
    st["drift"] += way * beats * 0.22
    d = st["drift"]
    ease("tear", 1.35 if big > 0.45 else 0.0, 0.7 if big > 0.45 else 3.0)
    scene = s.scene % 4 if s.drops else 0
    if s.drops % 2 == 0 and s.drops:
        scene = (3, 1, 2, 0)[scene]
    shut = np.clip((s.togo - 1) / 15, 0, 1) if s.togo < 16 else 1.0  # the hole closes before a drop

    # --- the lid: a hard ragged underside, lumps of grey, and nothing where it has torn ---
    lump = (np.sin(2.6 * x + 1.9 * st["z"] + 2 * d) + np.sin(4.3 * st["z"] - 3.4 * x - 1.4 * d) + np.sin(5 * y + 3 * x + d)) / 3
    under = 0.62 + st["rag"] + 0.10 * lump - 0.10 * (1 - st["busy"]) + 0.2 * (1 - shut)
    lid = np.clip((y - under) * 25, 0, 1)
    tone = np.clip(0.08 + 0.46 * lump, 0.03, 0.5) + 0.35 * np.exp(-np.square((y - under) / 0.06))  # a silver lining
    gone = np.clip((np.abs(x) + st["rag"] - st["tear"] + 0.45) * 12, 0, 1)
    lid *= gone * (0.75 + 0.5 * ear.rumble * s.drive) * shut
    if big > 0.02 and scene == 2:  # the photograph turns to its negative: white cloud, black shafts
        fog = np.clip((lump + 0.9 * st["stamp"] * (down - 0.2) + 0.12) * 14, 0, 1)
        lid = np.maximum(lid, fog * big)
        tone = np.maximum(tone, 0.62 * fog * big)
    light = lid * tone * alive

    # --- the shafts in the corners, standing, leaning, turning ---
    if big > 0.02:
        ease("lean", (0.0, 1.0, 0.5, 0.0)[scene], 2.0)
        turn = st["turn"] if scene in (1, 2) else 0.0
        if scene not in (1, 2):
            st["turn"] = st["turn_to"] = 0.0
        many = 2 if scene == 3 else 1
        line = (ring + st["lean"] * down - turn) * many
        gap = np.abs(line - np.round(line)) / many
        wide = 0.10 + 0.22 * st["stamp"] * down**2 + 0.17 * st["clap"] * (1 - down) ** 2
        rip = np.clip((st["tear"] * 1.2 - down) * 8, 0, 1)  # they fall out of the tear
        shaft = np.clip((wide - gap) * 40, 0, 1) * rip
        if scene == 3:  # split in two: the ones in the corners answer the ones between them
            odd = np.round(line).astype(int) % 2
            shaft *= np.where(odd == 1, 0.35 + st["clap"], 0.6 + 0.4 * st["stamp"])
        force = big * (0.78 + 0.22 * max(st["stamp"], ear.rumble))
        if scene == 2:
            light *= 1 - np.clip((0.15 - gap) * 40, 0, 1) * big
        else:
            light = np.maximum(light, shaft * force)
    # A drum in the verses rolls light through the lid from the hole, and shakes the floor
    hit = st["busy"] * (1 - big)
    if hit > 0.02:
        off = np.abs(x - st["foot"])
        light = np.maximum(light, np.clip((0.75 * st["stamp"] - off) * 12, 0, 1) * (y < -0.72) * hit * 0.55)
        off = np.abs(x - st["top"])
        light = np.maximum(light, lid * np.clip((1.3 * st["clap"] - off) * 8, 0, 1) * hit * 0.6)
    rgb += (light * s.light)[:, None] * grey

    # --- the finger: always there, always the hardest and whitest thing, on the front ---
    voice = max(h.level, 0.35 if s.drive > 0.4 else 0.2)
    middle = st["top"] + (st["foot"] - st["top"]) * down
    half = (0.13 + 0.12 * down + 0.10 * voice) * (0.25 + 0.75 * shut) * f.size
    gap = np.abs(x - middle)
    beam = np.clip((half - gap) * 30, 0, 1) * st["face"]
    halo = np.clip((half + 0.16 - gap) * 30, 0, 1) * st["face"]  # a hard black edge keeps it clear of the rest
    rgb *= (1 - halo * 0.92 * s.hero_light)[:, None]
    # Behind it, the same light thrown fainter on the far side
    ghost = np.clip((half + 0.1 - np.abs(x + middle)) * 30, 0, 1) * (st["z"] < -0.55) * 0.22
    strong = alive * (0.42 + 0.58 * voice) * s.hero_light
    rgb += ((beam + ghost * (1 - big)) * strong)[:, None] * white
