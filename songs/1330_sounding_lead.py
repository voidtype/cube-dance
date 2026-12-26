"""Sounding the depth with a lead. A blunt grey weight swings along the top of the front, is let go at a corner and
falls down the post with its line running out behind it, knotted with leather, white rag and red rag. It stops where
the bottom really is, and leaves a mark there: a little higher each cast, left post, right post. The drop is the reef
itself. Jagged teeth, deep red with bone-white tips, come up through the floor and stand exactly as high as the line
said, heaving on the beat, with the bass glowing in their cracks. Until then the sea laps along the front floor, while the lead still strikes sparks off their tips. Later the reef
slides past, all four posts are sounded at once, and a second row of teeth closes from above."""
import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "We Don't Lie", "artist": "The Upbeats", "bpm": 175.0, "seconds": 224}
SWATCHES = {"lead": "#a9bccb", "leather": "#d07a26", "rag": "#fff4e0", "red": "#ff1608", "liver": "#a80014", "sea": "#0c8f96"}
TEETH = 12
BOB = 0.30  # half the length of the lead, in metres


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    x, y, z = xyz.T
    out = np.maximum(np.abs(x), np.abs(z))
    a, b = x / out, z / out
    # along the horizontal square, clockwise from the front left post: the front is 0 to 1/4
    way = np.select([b >= 0.9999, a >= 0.9999, b <= -0.9999], [(a + 1) / 8, 0.25 + (1 - b) / 8, 0.5 + (1 - a) / 8],
                    0.75 + (b + 1) / 8).astype(np.float32)
    posts, lines = [], []
    for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        post = np.flatnonzero((x * sx > 0.95) & (z * sz > 0.95))
        posts.append(post)
        lines.append(z[post] * sz > 1.25)  # the line runs down the face of the post
    top = np.flatnonzero((y > 0.95) & (z > 0.95))
    rng = cube.rng
    tall = 1.1 + 1.6 * rng.random(TEETH)
    tall[1:3] = 2.75, 2.55  # the two between the front posts bite right through the top
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": Place(cube), "y": y, "way": way, "posts": posts,
            "lines": lines, "top": top, "topx": x[top], "low": np.flatnonzero((y < -0.95) & (z < 0.95)),
            "floor": np.flatnonzero((y < -0.70) & (z > 0.95)), "tide": 0.0, "x": x, "z": z,
            "strata": np.mod(y * 3.1 + x * 1.3 - z * 0.9, 1.0) < 0.70, "grain": rng.random(cube.n).astype(np.float32),
            "tall": tall.astype(np.float32), "heave": np.ones(TEETH, np.float32), "rise": 0.0, "slide": 0.0,
            "clock": 0.0, "cast": 0, "found": [-1.15, -1.15], "marks": [0.0, 0.0], "spark": [9.0, 9.0], "struck": False,
            "bite": 0.0, "calm": 0.0, "glow": 0.0}


def fall(phase):
    """The lead during one cast, 0 to 1: how far it is from the top to the bottom, and whether it's still swinging."""
    if phase < 0.42:
        return 0.0, True
    if phase < 0.58:
        return ((phase - 0.42) / 0.16) ** 2, False
    if phase < 0.86:
        knock = (phase - 0.58) / 0.28
        return 1 - 0.07 * abs(np.sin(knock * 9)) * (1 - knock) ** 2, False
    return 1 - ((phase - 0.86) / 0.14) ** 1.5, False


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(found=[-1.15, -1.15], marks=[0.0, 0.0], spark=[9.0, 9.0], rise=0.0, clock=0.0)

    def ease(name, to, over):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / over))

    reef = s.storm > 0.5 or s.drops > 0 and s.drive > 0.6
    order = (0, 1, 2, 3) if s.drops % 2 else (3, 1, 0, 2)
    act = order[s.scene % 4] if reef else -1
    if s.drop:
        st.update(clock=0.0, rise=0.0, spark=[0.0, 0.0])
    # beats to a cast
    cycle = 4.0 if act == 2 else 8.0
    st["clock"] += beats * abs(way) / cycle
    if ear.beat:  # land on the beat
        near = round(st["clock"] * cycle) / cycle
        st["clock"] += (near - st["clock"]) * 0.4
    if st["clock"] >= 1:
        st["clock"] -= 1
        st["cast"] += 1
        st["struck"] = False
    side = st["cast"] % 2
    ease("glow", h.level * (0.5 + 0.5 * h.pitch), 0.10)
    ease("rise", 1.0 if reef else 0.0, 0.55 if reef else 2.0)
    ease("bite", 1.0 if act == 3 else 0.0, 0.8)
    st["spark"] = [v + beats for v in st["spark"]]
    y = st["y"]

    # --- the reef ---
    tips = [st["found"][0], st["found"][1], -0.5, -0.4]
    if st["rise"] > 0.02:
        kicked = np.where((np.arange(TEETH) + ear.beats) % 2 == 0, 1.0, 0.78).astype(np.float32)
        st["heave"] += (kicked - st["heave"]) * (1 - np.exp(-beats / 0.14))
        if act == 1:
            st["slide"] += way * beats * 0.25
        else:
            ease("slide", float(np.round(st["slide"] / TEETH) * TEETH), 1.5)
        tall = st["tall"].copy()
        if act != 1:  # the two front posts are as deep as the line said
            tall[0], tall[3] = max(1.9, st["found"][0] + 1.35), max(1.75, st["found"][1] + 1.35)
        tall[6], tall[9] = 1.7, 2.2
        tall = np.maximum(tall, 0.6) * st["heave"] * (0.75 if act == 2 else 1.12)
        burst = float(np.clip(1.25 - s.since / 16, 0, 1))  # straight after a drop they stand taller, all bone at the tip
        tall = tall * (1 + 0.30 * burst)
        place = st["way"] * TEETH + 0.5 + st["slide"]
        tooth = np.floor(place)
        lean = np.abs(place - tooth - 0.5) * 2  # 0 at its tip
        which = tooth.astype(int) % TEETH
        over = -1.35 + (tall[which] - 1.15 * lean) * st["rise"] - y  # metres below the surface of the rock
        over = np.where(lean > 0.84, -1.0, over)  # black between one tooth and the next
        rock = over > 0
        if st["bite"] > 0.02:  # the row above, its teeth in the gaps of the one below
            up = np.mod(place + 0.5, 1.0)
            drop = (0.55 + 0.75 * (1.78 - st["heave"][which])) * st["bite"] - 1.7 * np.abs(up - 0.5) * 2 * 0.6
            over = np.maximum(over, drop - (1.35 - y))
            rock = over > 0
        near = 0.35 + 0.65 * (st["z"] > 0.95)
        edge = rock & (over < 0.26 + 0.55 * burst)  # bone-white tips
        solid = rock & ~edge & st["strata"]
        crack = rock & ~edge & ~st["strata"]
        rgb += np.outer(solid * near * (0.80 + 0.35 * st["heave"][which]), c["liver"]) * s.light * alive
        rgb += np.outer(edge * near * 0.9, c["rag"]) * s.light * alive
        rgb += np.outer(crack * near * min(1.0, 1.2 * st["glow"]), c["red"]) * s.hero_light * alive
        for k, tooth_at in enumerate((0, 3, 6, 9)):
            n = int(np.floor(tooth_at + 0.5 + st["slide"])) % TEETH
            tips[k] = min(0.95, -1.35 + float(tall[n]) * st["rise"])
    if st["rise"] < 0.98:  # only dark water at the back, a slow swell
        low = st["low"]
        swell = np.sin(st["way"][low] * 25 + f.t / s.span * 0.4) > 0.2
        rgb[low] += np.outer(swell * 0.7, c["sea"]) * ((1 - st["rise"]) * s.light * alive)

        front, run = st["floor"], beats * abs(way)
        st["tide"] = (st["tide"] + run / 16) % 1.0
        x, level = st["x"][front], -1.02 + 0.16 * np.sin(2.4 * st["x"][front] - TAU * st["tide"])
        level = level + 0.05 * np.sin(6.0 * st["x"][front] + TAU * 2 * st["tide"]) + 0.06 * ear.thump
        under = level - y[front]
        # on the beam itself the wave is seen as crests running along it
        crest = np.sin(4.8 * x - TAU * 2 * st["tide"]) > 0.35
        wet = (under > 0) * np.where(crest, 1.0, 0.30)
        foam = np.abs(under) < 0.05
        sea = (1 - st["rise"]) * s.light * alive
        rgb[front] += np.outer(wet, c["sea"]) * sea + np.outer(foam * (0.35 + 0.65 * crest), c["rag"]) * (0.6 * sea)

    # --- the lead and its line ---
    phase = st["clock"]
    down, swinging = fall(phase)
    if not swinging and not st["struck"] and phase >= 0.58:
        st["struck"] = True
        if not reef:
            st["found"][side] = min(0.65, max(st["found"]) + 0.24) if st["cast"] else -1.05
        st["spark"][side] = 0.0
        st["marks"][side] = 1.0
    if not reef and s.since > 20 and s.calm > 4 and st["rise"] > 0.5:
        st["found"] = [-1.1, -1.1]  # deep water again
    shine = (0.75 + 0.25 * ear.thump) * s.hero_light * alive
    casting = (0, 1, 2, 3) if act == 2 else (side,)
    for k in casting:
        post, face = st["posts"][k], st["lines"][k]
        py = y[post]
        sound = tips[k]
        if not reef and k < 2 and not st["struck"]:
            sound = min(0.65, max(st["found"]) + 0.24) if st["cast"] else -1.05  # where it's about to stop
        at = 1.15 + (sound + BOB - 1.15) * down
        # The whole post is line, from the moment the lead is over it. In the reef only what's above the lead is.
        free = (py > at) | (not reef)
        rgb[post[free]] *= 0.12  # nothing competes with it
        if not (reef and swinging):
            line = free & (np.abs(py - at) > BOB)
            rgb[post] += np.outer(line * np.where(face, 1.0, 0.45), c["lead"]) * (0.30 * shine)
            knot = 1.15 - py + (at - sound - BOB)  # fixed to the line, so they run down with it
            number = np.floor(knot / 0.52).astype(int)
            tied = (np.mod(knot, 0.52) < 0.22) & line
            tone = np.stack((c["leather"], c["rag"], c["red"]))[number % 3]
            rgb[post] += tone * (tied * (0.6 + 0.4 * h.shine) * shine)[:, None]
            if not swinging:
                rgb[post] += np.outer(np.abs(py - at) < BOB, c["lead"]) * (1.25 * shine)
    if swinging and act != 2:  # wider each time, then over to the post it'll go down
        T, tx = st["top"], st["topx"]
        go = phase / 0.42
        end = 1.15 if side else -1.15
        here = end * np.sin(go * np.pi * 2.5) * (0.35 + 0.65 * go)
        rgb[T] *= 0.25
        rgb[T] += np.outer(np.abs(tx - here) < 0.42, c["lead"]) * (1.25 * shine)
        # the line trails behind it
        trail = (np.abs(tx - here * 0.5) < abs(here) * 0.5) & (np.abs(tx - here) > 0.42)
        rgb[T] += np.outer(trail & (np.mod(tx, 0.42) < 0.21), c["leather"]) * (0.9 * shine)

    # --- what it found: a mark that stays, and mud or sparks where it hit ---
    for k in (0, 1):
        post, age = st["posts"][k], st["spark"][k]
        py = y[post]
        if not reef and st["marks"][k] > 0:
            st["marks"][k] *= float(np.exp(-beats / 60))
            mark = np.abs(py - st["found"][k] + 0.02) < 0.11
            rgb[post] = np.where(mark[:, None], 0, rgb[post]) + np.outer(mark, c["rag"]) * (1.0 * st["marks"][k] * s.light * alive)
        if age < 2:
            spread = 0.08 + 0.55 * (1 - np.exp(-1.8 * age))
            hit = (np.abs(np.abs(py - tips[k]) - spread) < 0.05 + 0.05 * age) & (st["grain"][post] < 0.75)
            rgb[post] += np.outer(hit, c["rag"] if reef else c["leather"]) * ((1 - age / 2) * s.hero_light * alive)
