"""Candyfloss on a single stick. One front post is the stick, a cream line turning slowly, and every sung note
throws a pale pink wisp along the rails that catches on it, until the wool is wider than the corner of the cube.
You can see it spin: darker curls of sugar wind through the wool, and it puffs out on each kick. At the drop the
ball comes off the stick, sails up through the roof and leaves blue sugar threads drifting down, while a new
one is already winding. Later the drum spins threads in from every side, two sticks take turns on the beat,
and one ball is tossed from stick to stick along the top. In the breakdown it's back to one stick, growing.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "So High (Hot Since 82 Remix)", "artist": "Shadow Child, Hot Since 82", "bpm": 122.0, "seconds": 464}
SWATCHES = {"floss": "#ff9ccb", "curl": "#ff2f92", "thread": "#1f6bff", "ice": "#5fd6ff", "stick": "#ffe2b0",
            "lilac": "#b48cff", "sugar": "#ffffff"}


def setup(cube):
    # Everything hangs on the side the crowd sees: two posts, the rails between them, a little of the sides
    z = cube.xyz[:, 2]
    use = np.flatnonzero(z > 0.5)
    x, y, z = cube.xyz[use].T.astype(np.float32)
    front = np.clip((z - 0.5) / 0.4, 0, 1).astype(np.float32)
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    lane = cube.rng.random(len(cube.runs)).astype(np.float32)[run[use]]
    pace = (0.75 + 0.5 * cube.rng.random(len(cube.runs))).astype(np.float32)[run[use]]
    post = np.abs(x) > 0.92
    # How far along the frame from the foot of each stick's wool, for threads being wound in
    way = [np.where(np.abs(x - 1.2 * a) < 0.35, np.abs(y - 0.2), 1.0 + np.abs(x - 1.2 * a)
           + np.where(np.abs(x + 1.2 * a) < 0.35, 1.2 - np.abs(y), 0)).astype(np.float32) for a in (-1, 1)]
    return {"hero": Hero("voice"), "score": Score(), "use": use, "x": x, "y": y, "back": (1.3 - z) * 0.9,
            "front": front, "lane": lane, "pace": pace, "post": post, "way": way,
            "spin": 0.0, "fall": 0.0, "wind": 0.0, "puff": 0.0, "clap": 0.0, "size": 0.3, "cycle": 0.0,
            "wisps": np.full(6, 9.0), "next": 0, "wait": 0.0, "toss": 0.0, "blue": 0.0, "drum": 0.0}


def render(f, whole):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, drive, storm = s.ear, f.dt / s.span, s.drive, s.storm
    x, y, front, lane = st["x"], st["y"], st["front"], st["lane"]
    rgb = np.zeros((len(x), 3), np.float32)
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))
    if f.discontinuity:
        st["wisps"][:] = 9
        st.update(size=0.3, cycle=0.0, blue=0.0)
    if s.drop:
        st["cycle"], st["size"], st["blue"], st["puff"], st["clap"] = 0.0, 1.25, 1.0, 1.0, 1.0
    party = storm > 0.55
    scene = s.scene % 4 if party else -1
    stick = -1.0 if s.drops % 2 == 0 else 1.0     # each drop, the other post is the stick
    alive = min(1.0, 0.4 + 2 * f.energy)

    if ear.beat:
        st["puff"] = 1.0
        st["toss"] += 1.0
    if ear.snap:
        st["clap"] = 1.0
    st["puff"] *= np.exp(-beats / 0.40)
    st["clap"] *= np.exp(-beats / 0.35)
    kick = st["puff"] * drive
    st["spin"] += beats * (0.45 + 0.9 * drive + 1.2 * kick)
    st["fall"] += beats * (0.10 + 0.20 * drive + 0.25 * kick)
    st["wind"] += beats * (0.25 + 0.55 * drive + 0.7 * kick)
    st["cycle"] += beats
    st["blue"] = ease(st["blue"], max(storm, 0.55 * drive), 1.0)
    st["drum"] = ease(st["drum"], 1.0 if scene == 1 else 0.0, 0.8)

    # --- blue sugar threads drifting down the posts and hanging off the rails
    much = st["blue"]
    if much > 0.02:
        length = 0.20 + 0.16 * much + 0.10 * st["clap"] + 0.10 * np.exp(-s.since / 5)
        down = (y / 1.5 + st["fall"] * st["pace"] + lane) % 1.0
        along = (x / 0.62 + 0.4 * np.sin(st["fall"] * 1.6 + 6 * lane) + 3 * lane) % 1.0
        thread = np.where(st["post"], down < length, along < 0.8 * length) * front * much
        bright = 0.42 + 0.30 * kick + 0.28 * st["clap"] + 0.4 * np.exp(-s.since / 5)
        rgb += (thread * bright)[:, None] * (c["thread"] + (c["ice"] - c["thread"]) * 0.45 * lane[:, None])
        # the clap turns the far post to white sugar
        far = np.clip(1 - np.abs(x + 1.2 * stick) / 0.35, 0, 1) > 0.05
        crisp = far * thread * st["clap"] * drive
        rgb += crisp[:, None] * c["sugar"]

    # --- threads wound in along the frame: the drum in full spin
    way = st["way"][int(stick > 0)]
    if st["drum"] > 0.02:
        step = way / 0.85 + st["wind"] + 0.35 * lane
        n = np.floor(step)
        strand = np.clip((0.27 + 0.12 * kick - np.abs(step - n - 0.5)) / 0.05, 0, 1) * front * st["drum"]
        rgb *= (1 - strand)[:, None]
        strand *= 0.62 + 0.38 * kick
        pink = (n.astype(int) % 2 == 0)
        rgb += (strand * pink)[:, None] * c["curl"] + (strand * ~pink)[:, None] * c["ice"]

    hold = 1 - 0.6 * np.clip((14 - s.togo) / 9, 0, 1) if s.since > 19 else 1.0
    rgb *= s.light * hold * alive

    # --- the stick: one line at a time round the post, so it's seen to turn
    turning = (lane + st["spin"] * 0.16) % 1.0
    for a in ((-1.0, 1.0) if scene == 2 else (stick,)):
        rod = (np.abs(x - 1.2 * a) < 0.35) * front * (np.abs(y) < 1.0)
        rgb += (rod * np.where(turning < 0.45, 0.55, 0.10) * s.hero_light * alive * (0.5 + 0.5 * hold))[:, None] * c["stick"]

    # --- a wisp for every sung note, flying in along the rails to the stick
    st["wait"] -= beats
    if h.note and st["wait"] <= 0:
        st["wisps"][st["next"]] = 0.0
        st["next"] = (st["next"] + 1) % 6
        st["wait"] = 0.45
        st["size"] += 0.05
    st["wisps"] += beats
    for k in range(6):
        age = st["wisps"][k]
        if age < 1.6:
            head = 4.6 * (1 - age / 1.6)
            tail = way - head
            wisp = ((tail > 0) & (tail < 0.75)) * front * (1 - tail / 0.9) * (0.5 + 0.5 * h.level) * s.hero_light * hold
            rgb += wisp[:, None] * c["floss"]

    # --- the wool: where each ball is and how big
    if party:
        st["size"] = ease(st["size"], 1.0, 4.0)
    else:   # it winds on slowly, over about sixteen bars
        full = 0.50 + 0.75 * (min(1.0, s.calm / 56) if s.calm > 1 else min(1.0, s.opened / 48))
        st["size"] = ease(st["size"], full, 5.0)
    balls = []
    t = st["cycle"] % 8.0
    beat = np.clip(f.audio.beat, 0, 1) if drive > 0.4 else 0.0
    if scene < 2:
        if scene == 0:   # off the stick, up through the roof, and a new one winds behind it
            up = np.clip(t / 3.6, 0, 1)
            if up < 1:
                balls.append((1.2 * stick * (1 - 0.95 * up), 0.1 + 2.5 * up ** 1.3, 1.25 - 0.15 * up, 0))
            young = np.clip((t - 1.5) / 5.5, 0, 1)
            if young > 0:
                balls.append((1.2 * stick, 0.1, 0.15 + 0.95 * young, 1 if s.drops % 2 == 0 else 0))
        else:
            balls.append((1.2 * stick, 0.15, st["size"] * (0.85 if scene == 1 else 1.0), 0))
    elif scene == 2:   # two sticks, turn about on the beat
        odd = int(st["toss"]) % 2
        for j, a in enumerate((-1.0, 1.0)):
            swell = st["puff"] if j == odd else 0.0
            balls.append((1.2 * a, 0.35 * swell, 0.50 + 0.75 * swell, j))
    else:   # tossed across the top from stick to stick, a throw every two beats
        u = (st["toss"] % 2 + beat) / 2
        there = -1 if int(st["toss"]) // 2 % 2 else 1
        balls.append((1.2 * there * (2 * u - 1), 0.45 + 1.0 * np.sin(np.pi * u), 0.98, int(there > 0)))
    shine = (0.60 + 0.25 * kick + 0.30 * h.level) * s.hero_light * (0.45 + 0.55 * hold) * alive
    for bx, by, r, tint in balls:
        dx, dy = x - bx, y - by
        d = np.sqrt(dx * dx + dy * dy + st["back"] * st["back"])
        ang = np.arctan2(dy, dx)
        r = r + 0.17 * kick + 0.10 * h.level
        # A ragged edge and curls that wind as it turns
        rag = 0.10 * np.sin(5 * ang + 2 * st["spin"] + 5 * lane) + 0.06 * np.sin(11 * ang - 3 * st["spin"])
        wool = np.clip((r + rag - d) / 0.10, 0, 1) * front
        curl = np.sin(2 * ang + 6.5 * d - 2 * st["spin"]) > 0.35
        rgb *= (1 - wool)[:, None]
        wool = wool * shine
        pale, deep = (c["lilac"], c["thread"]) if tint else (c["floss"], c["curl"])
        rgb += (wool * ~curl)[:, None] * pale + (wool * curl * 0.8)[:, None] * deep
    whole[st["use"]] += rgb
