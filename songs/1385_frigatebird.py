"""A frigatebird, the pirate of the air, for Pirate Bay.

Silver fish are carried home along the lower rails under a violet dusk. The bird is a black gap with two
bright wingtips, hanging dead still in the lit front of the roof. Each note of the tune makes a fish flash
where the pitch says. On a snare the bird drops down a front post, and one fish goes back up it in gold.
At the drop its throat blows up into a tight scarlet balloon filling the front face, and it drums: each kick
stretches it out to the corners and ripples run through the skin, while the whole shoal bolts round
the frame. Then two rivals puff at each other from the two front posts, one on the kick, one on the snare.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Score

API = 1
SONG = {"title": "Pirate Bay", "artist": "Netsky", "bpm": 174.0, "seconds": 338}
SWATCHES = {"throat": "#ff0f1e", "tight": "#ff6a5a", "dusk": "#6a24ff", "silver": "#d8f0ff", "sea": "#00a6c8", "gold": "#ffb41e"}


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T
    front_back = np.abs(z) >= np.abs(x)
    side = np.where(front_back, np.where(z > 0, 0, 2), np.where(x > 0, 1, 3))
    walk = np.where(front_back, np.where(z > 0, x, -x), np.where(x > 0, -z, z))
    post = (np.abs(x) > 0.92) & (np.abs(z) > 0.92)
    apart = lambda a: np.sqrt((x - a) ** 2 + y**2 + (0.65 * (z - 1.2)) ** 2).astype(np.float32)
    return {
        "hero": Hero("lead", 300, 1100), "score": Score(), "x": x, "y": y, "z": z,
        "lap": ((side + walk / 2.7 + 0.5) / 4).astype(np.float32),
        "low": y < -0.93, "high": y > 0.93, "inner": np.abs(y) < 1.15, "front": z > 0.92,
        "post": post & (np.abs(y) < 0.95), "wing": [post & (z > 0) & (x < 0), post & (z > 0) & (x > 0)],
        "middle": apart(0.0), "rivals": [apart(-1.2), apart(1.2)],
        "size": 0.0, "puffs": [0.0, 0.0], "drum": 0.0, "clack": 0.0, "swim": 0.0, "dart": 0.0, "ripple": 0.0,
        "raids": [], "which": 0, "bird": 0.0, "leaps": [], "glide": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y = s.ear, st["x"], st["y"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["raids"], st["leaps"], st["size"], st["puffs"] = [], [], 0.0, [0.0, 0.0]
    drive = s.drive
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    hold = min(1.0, max(0.0, s.togo / 8)) if s.togo < 8 else 1.0
    for name, length in (("drum", 0.55), ("clack", 0.4), ("dart", 0.6)):
        st[name] *= np.exp(-beats / length)
    if ear.kick:
        st["drum"] = st["dart"] = 1.0
    puffed = s.drops > 0 and drive > 0.45
    if s.drop:
        st["size"] = 1.0
    if ear.snap:
        st["clack"] = 1.0
        if drive > 0.3 or s.calm > 2:
            st["which"] = 1 - st["which"]
            st["raids"] = st["raids"][-1:] + [[0.0, st["which"]]]
    if h.note:
        st["leaps"] = st["leaps"][-3:] + [[0.0, -1.1 + 2.2 * h.pitch]]
    st["swim"] += beats * (0.012 + 0.03 * drive + 0.06 * st["dart"] * drive)
    st["ripple"] += beats * (0.5 + 1.0 * h.level)
    st["glide"] += beats
    scene = (s.scene + 2 * (s.drops - 1)) % 4 if s.drops else 0
    duel = puffed and scene == 2

    # --- the fish going home along the lower rails ------------------------------------------
    lane = np.where(st["inner"], 0.0, 0.45)
    pack = 16 if puffed else 12
    body = ((st["lap"] - st["swim"]) * pack + lane) % 1.0
    long = 0.44 if puffed else 0.32
    fish = np.where(body < long, 0.25 + 0.75 * (body / long) ** 2, 0)
    rgb += c["silver"] * (st["low"] * fish * alive * hold * (0.34 + 0.16 * drive + 0.40 * st["dart"] * drive + 0.15 * puffed))[:, None]
    if puffed:  # the shoal bolts: up the posts and round behind the roof as well
        climb = (y * 0.75 - st["swim"] * 9 + st["lap"] * 8) % 1.0
        shoal = np.where(climb < 0.36, 0.25 + 0.75 * climb / 0.36, 0) * st["post"]
        rush = np.where(body < 0.30, 0.8, 0) * st["high"] * (scene % 2 == 1)
        rgb += c["sea"] * (np.maximum(shoal, rush) * alive * (0.75 + 0.25 * st["clack"]))[:, None]
    else:
        swell = -0.92 + 0.35 * ear.voice + 0.16 * np.sin(TAU * (st["glide"] / 8 + st["lap"] * 2))
        rgb += c["sea"] * (st["post"] * (y < swell) * 0.5 * alive * hold)[:, None]
    for leap in st["leaps"]:  # a note: one fish flashes on the front rail and jumps
        age = leap[0]
        near = np.abs(x - leap[1]) < 0.26
        jump = -1.3 + 1.3 * np.sin(np.pi * min(1.0, age / 1.2))
        spray = st["wing"][int(leap[1] > 0)] & (np.abs(y - jump) < 0.20)
        rgb += c["silver"] * ((st["front"] & st["low"] & near | spray) * np.exp(-age / 0.7) * alive * hold)[:, None]
        leap[0] += beats
    st["leaps"] = [v for v in st["leaps"] if v[0] < 2]

    # --- the bird, a hole in the dusk ------------------------------------------------------------
    small = 1.0 - min(1.0, st["size"])
    if small > 0.05:
        st["bird"] += (0.55 * np.sin(TAU * st["glide"] / 64) - st["bird"]) * (1 - np.exp(-beats))
        raid = min((v[0] for v in st["raids"]), default=9.0)
        span = 0.62 if raid > 1.6 else 0.62 * max(0.0, raid - 1.0) / 0.6  # it's away while it hunts
        off = np.abs(x - st["bird"])
        roof = st["high"] & st["front"]
        glow = roof * (off > span) * (0.28 + 0.20 * ear.voice + 0.35 * st["drum"] * drive)
        rgb += c["dusk"] * (glow * small * alive * (0.3 + 0.7 * hold))[:, None]
        tips = roof & (np.abs(off - span - 0.06) < 0.06)
        rgb += c["silver"] * (tips * small * alive * 0.9)[:, None]
        behind = st["high"] & ~st["front"] & ((st["lap"] * 24) % 1.0 < 0.25)
        rgb += c["dusk"] * (behind * small * alive * hold * (0.08 + 0.5 * st["drum"] * drive))[:, None]
    for raid in st["raids"]:  # down like a stone, back up with somebody else's fish
        age, post = raid[0], st["wing"][raid[1]]
        if age < 0.45:
            spot = 1.3 - 2.6 * (age / 0.45) ** 1.5
            rgb += c["silver"] * (post * (y > spot) * (y < spot + 0.9) * alive * hold)[:, None]
        else:
            spot = -1.3 + 2.6 * (age - 0.45) / 1.15
            rgb += c["gold"] * (post * (np.abs(y - spot) < 0.24) * alive * hold)[:, None]
        raid[0] += beats
    st["raids"] = [v for v in st["raids"] if v[0] < 1.6]
    rgb *= s.light

    # --- the throat ---------------------------------------------------------------------------------
    st["size"] += ((1.0 if puffed else 0.0) - st["size"]) * (1 - np.exp(-beats / (0.12 if puffed else 1.5)))
    beat_of = (st["drum"], st["clack"])
    balloons = []
    if puffed and not duel:
        balloons.append((st["middle"], 1.42 + 0.55 * st["drum"] + 0.12 * h.level))
    elif duel:
        for k in (0, 1):
            balloons.append((st["rivals"][k], 0.95 + 0.75 * beat_of[k]))
    elif st["size"] > 0.05:  # letting go
        balloons.append((st["middle"], 1.45 * st["size"]))
    for away, r in balloons:
        r *= max(0.3, min(1.0, 0.8 + s.since / 1.2)) if s.since < 1 else 1.0
        full = away < r * (0.3 + 0.7 * hold)
        skin = np.clip(1 - np.abs(away - r + 0.07) / 0.09, 0, 1)
        veins = np.sin(TAU * (away * 1.9 - st["ripple"]))
        flesh = full * np.where(veins > -0.45, 0.82 + 0.18 * st["drum"], 0.10)
        rgb *= (1 - 0.92 * full)[:, None]
        rgb += c["throat"] * (flesh * s.hero_light * alive)[:, None]
        rgb += c["tight"] * (skin * s.hero_light * (0.6 + 0.4 * h.level) * alive)[:, None]
