"""An apple shot on film with a single flash. In the dark one fat crimson apple fills the middle of the front, and a thin brass
streak comes in from the left so slowly that each beat moves it a finger's width, caught by a blue-white wink that leaves
the apple as a black cut-out. The drop is the click: the streak is out the far side already and ragged fans of wet cream pulp
stand frozen in the air. After that every kick is another shot from another side, while the flash walks round the faces."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball

API = 1
SONG = {"title": "3275090_One_Click_Headshot_Original_Mix", "artist": "", "bpm": 110, "seconds": 287}
SWATCHES = {"peel": "#e8001c", "shade": "#5a0010", "pulp": "#ffe2a8", "wet": "#ff7a30", "brass": "#ffb020", "flash": "#a8c8ff"}
SHARDS = 52


def setup(cube):
    g, rng = Place(cube), cube.rng
    x, y, z = cube.xyz.T
    turn = np.arctan2(y, x) / (2 * np.pi) % 1.0  # as the crowd sees it: 0 right, a quarter is up
    face = np.select([z > 0.9, x > 0.9, z < -0.9], [0, 1, 2], 3)
    # Shards: some long, some short, with nothing between them
    long = rng.uniform(0.1, 1.0, SHARDS) * (rng.random(SHARDS) < 0.8)
    fly = (1.35 - z) / 2.7 + 0.5 * (np.hypot(x, y) - 1.0)  # how far the pulp has to travel to get to each light
    return {"hero": Hero("bass", 45, 240), "score": Score(), "at": g, "turn": turn, "face": face, "front": z > 0.9,
            "round": ball(cube.xyz - np.array([0, 0, 0.55]), 0.0).astype(np.float32), "long": long, "fly": np.clip(fly, 0, None),
            "shine": np.hypot(x + 0.42, y - 1.15) < 0.24, "stem": (np.abs(x - 0.05) < 0.10) & (y > 0.9),
            "fans": [], "streak": -1.3, "want": -1.3, "shot": 9.0, "count": 0, "flash": 0.0, "side": 0, "clicked": False, "spin": 0.0}


def render(f, rgb):
    m, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        m["fans"], m["want"], m["streak"], m["clicked"] = [], -1.3, -1.3, False
    first = not m["clicked"] and s.drive > 0.5 and (ear.drop and s.opened > 6 or s.opened >= 14)
    click = s.drop or first
    m["clicked"] = m["clicked"] or click
    drive = s.drive if m["clicked"] else 0.3 * s.drive
    playing = drive > 0.45
    act = s.scene % 4
    m["shot"] += beats
    m["spin"] += beats * (0.012 if act < 2 else 0.06) * (1 if act % 2 else -1)
    m["flash"] *= np.exp(-f.dt / 0.10)

    # --- shots ---------------------------------------------------------------------------------
    if click or playing and ear.kick:
        m["count"] += 1
        m["shot"] = 0.0
        n = m["count"]
        aim = [(0.0, 0.5), (0.25, 0.75), (0.125, 0.625), (0.0, 0.25)][act][n % 2]  # turns: which way it leaves
        if act == 3:
            aim = n * 0.25 + 0.125
        big = 1.0 if click else 0.62
        m["fans"] = m["fans"][-1:] + [[0.0, aim + m["spin"], 0.20 * big + 0.07, int(f.cube.rng.integers(SHARDS)), 1.0]]
        if click:  # the entry wound as well
            m["fans"].append([0.0, aim + 0.5, 0.17, int(f.cube.rng.integers(SHARDS)), 1.0])
    if ear.snap and playing or click:
        m["side"] = 0 if click else (m["side"] + 1) % 4
        m["flash"] = 1.0
    if not playing:
        if ear.beat:  # a finger's width
            m["want"] = m["want"] + 0.045 if m["want"] < -0.45 else -1.3
        if (ear.beats % 4 == 0) and ear.beat:
            m["side"], m["flash"] = 0, 0.7
    m["streak"] += (m["want"] - m["streak"]) * (1 - np.exp(-f.dt / 0.08))
    if m["want"] < -1.2:
        m["streak"] = min(m["streak"], m["want"] + 0.05)

    # --- the pulp, frozen in the air -----------------------------------------------------------------
    for fan in m["fans"]:
        fan[0] += beats
        age, aim, wide, seed, _ = fan
        off = (m["turn"] - aim - 0.25 * m["spin"] + 0.5) % 1 - 0.5
        shard = ((off + 0.5) * SHARDS).astype(int)
        reach = m["long"][(shard + seed) % SHARDS]
        near = np.abs(off) < wide * (0.35 + 0.65 * reach)
        out = age * 4.5 - m["fly"]  # it leaves the front first and runs back down the sides
        lit = near * (reach > 0) * (out > 0) * (m["fly"] < 0.45 + reach)
        fade = np.exp(-max(0.0, age - 0.4) / 2.2) if playing else np.exp(-age / 4)
        wet = np.clip(1 - 1.4 * np.maximum(out, 0) / 1.5, 0, 1)
        power = lit * fade * alive * (0.6 + 0.5 * wet)
        rgb += (c["wet"] * 0.75 + (c["pulp"] - c["wet"] * 0.75) * np.clip(wet + 0.35, 0, 1)[:, None]) * power[:, None]
    m["fans"] = [fan for fan in m["fans"] if fan[0] < 9]

    # --- the apple. Bass swells it, and it takes a dent from every shot -----------------------------------
    r = 1.40 + 0.03 * np.sin(m["spin"] * 20) + drive * (0.16 * h.level - 0.10 * np.exp(-m["shot"] / 0.15))
    skin = r - m["round"]
    apple = (skin > 0) & m["front"]
    glow = (0.34 + 0.18 * drive + 0.12 * ear.voice + 0.30 * drive * h.level) * alive
    rgb[apple] = 0
    edge = np.clip(skin * 7, 0, 1)
    rgb += (c["shade"] + (c["peel"] - c["shade"]) * edge[:, None]) * (apple * glow)[:, None]
    rgb += c["pulp"] * (apple * m["shine"] * glow * 0.8)[:, None]
    rgb += c["brass"] * (m["stem"] * m["front"] * glow * 0.7)[:, None]

    # --- the one flash: everything but the apple --------------------------------------------------------------
    if m["flash"] > 0.02:
        where = (m["face"] == m["side"]) | (m["side"] % 2 == 1) & m["front"] & (g.x * (2 - m["side"]) > 0.6)
        wink = where * ~apple * m["flash"] * alive * (0.75 if playing else 0.5)
        rgb += c["flash"] * wink[:, None]
        if m["side"] == 0:
            rgb[apple & m["front"]] *= 1 - 0.85 * m["flash"]
    rgb *= s.light

    # --- brass ------------------------------------------------------------------------------------------------
    if playing:  # too quick to see: only the line it left, straight through
        aim = 1 if m["count"] % 2 else -1
        head = -1.5 + 10 * m["shot"]
        behind = head - g.x * aim
        line = m["front"] * (behind > 0) * np.exp(-np.maximum(behind, 0) / 0.5) * (np.abs(g.y) > 0.7) * np.exp(-m["shot"] / 0.5)
        rgb += c["brass"] * (line * alive * s.hero_light)[:, None]
    else:
        behind = m["streak"] - f.cube.xyz[:, 0]
        head = m["front"] * (np.abs(behind) < 0.05)
        tail = m["front"] * (behind > 0) * np.exp(-np.maximum(behind, 0) / 0.35) * 0.55
        rgb += c["brass"] * (np.maximum(head, tail) * alive * s.hero_light)[:, None]
