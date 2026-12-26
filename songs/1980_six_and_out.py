"""Backyard cricket behind a weatherboard house. A wheelie-bin-green block on the left post is the stumps and a
timber bat leans over it, twitching on the squelch. A scuffed yellow ball runs in along the roof, down the front
post and skids across the concrete; the bat swings down flat and it's away round the frame, or it hits the bin.
In a breakdown play stops while two shirts, one blue and one orange, argue the rules from post to post, the ball
sitting still on the concrete. The drop is a six: up one front post, over the top and out of the back, and
both of the umpire's arms go up the front in six boards until they meet, and then the dog after it. Later the batters run
singles that are chalked up on the far post, and the ball rattles round the palings.
As long as the drums play the whole yard joins in: every kick thuds the concrete and rattles the fence all the way round,
the bass fills a bin at each end of the pitch, and on the snare two fielders sprint past each other along the front's top.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Bogan Philosophy", "artist": "Electrocado", "bpm": 126, "seconds": 494}
SWATCHES = {"bin": "#0c8a3a", "ball": "#e6ff1f", "bat": "#ff9d4d", "board": "#ffe9c4", "singlet": "#2458ff",
            "thongs": "#ff4a12", "dog": "#c4500f", "concrete": "#56647a"}
AWAY = ((1, 3, 7, 6, 4), (1, 0, 4, 6, 7), (1, 3, 2, 6, 4), (1, 5, 7, 6, 2), (1, 0, 2, 3, 7))


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    posts = {k: (np.sign(x) == np.sign(cube.corner_xyz[k][0])) & (np.sign(z) == np.sign(cube.corner_xyz[k][2]))
             & (np.abs(x) > 0.95) & (np.abs(z) > 0.95) for k in (0, 1, 4, 5)}
    pitch = (y < -0.95) & (z > 0.95)
    # The fence: palings along every rail but the front ones, and a pair of sheds' boards up the back posts
    fence = np.flatnonzero((z < 0.95) & (np.abs(y) > 0.95))
    along = np.where(np.abs(x) > 0.95, z, x)[fence]
    paling = np.floor((along + 1.3) / 0.15).astype(int) % 3
    return {
        "palings": fence, "paling": paling, "far": 1.3 - z[fence] + 0.3 * (y[fence] > 0), "side": 0, "thud": 9.0, "bass": 0.0,
        "bins": np.flatnonzero((z > 0.95) & (np.abs(x) > 0.95)), "top": np.flatnonzero((y > 0.95) & (z > 0.95)),
        "sprint": 9.0, "end": 1,
        "squelch": Hero("lead", 280, 1300), "score": Score(), "x": x, "y": y, "z": z, "posts": posts, "pitch": pitch,
        "plank": (np.floor((y + 1.3) / 0.145) % 2 == 0), "bin": posts[1] & (y < -0.25),
        "batter": np.flatnonzero((z > 0.95) & ((x < -0.95) | (y < -0.95))),
        "window": (y > 0.95) & (x > 0.95) & (np.abs(z + 0.1) < 0.28),
        "pos": 0.0, "ball": -1, "away": AWAY[0], "miss": False, "bowled": 9.0, "swing": 9.0, "tap": 0.0,
        "walk": [1, 5], "gone": 0.0, "scene": -1, "runs": 0, "fence": np.zeros(8), "leg": 0,
    }


def add(rgb, tone, much):
    """Add a colour to the lights that get any of it."""
    lit = np.flatnonzero(much > 0.004)
    rgb[lit] += tone * much[lit, None].astype(np.float32)


def streak(f, rgb, path, head, tail, tint, size=0.09):
    """Something running along a list of corners: a hard front end and a tail that wears off."""
    for i in range(max(0, int(head - tail)), min(len(path) - 1, int(head) + 1)):
        idx, along = f.cube.route(path[i], path[i + 1])
        behind = head - i - along
        solid = (behind > 0) & (behind < size * f.size)
        worn = (behind >= size) & (behind < tail) & ((along * 9) % 1 < 0.55)
        rgb[idx] += tint * (solid * 1.2 + worn * 0.55 * (1 - behind / max(tail, 0.01)))[:, None]


def ways(cube, path, flat):
    """Carry on to the next corner without turning straight back."""
    turns = [path[-1] ^ d for d in ((4, 1) if flat else (4, 2, 1)) if path[-1] ^ d != path[-2]]
    return path[-7:] + [int(turns[int(cube.rng.integers(len(turns)))])]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["squelch"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    if f.discontinuity:
        st.update(pos=0.0, ball=-1, bowled=9.0, swing=9.0, walk=[1, 5], gone=0.0, scene=-1, runs=0, leg=0, thud=9.0, sprint=9.0)
    step = 0.0 if f.freeze else f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    st["pos"] += step
    if ear.beat:  # keep the over in time
        st["pos"] += 0.5 * (np.round(st["pos"]) - st["pos"])
    if s.drop:
        st.update(pos=0.0, ball=-1, swing=0.0, bowled=9.0, scene=-1)
    for name in ("bowled", "swing"):
        st[name] += step
    st["fence"] *= np.exp(-step / 0.6)
    if h.note:
        st["tap"] = 1.0
    st["tap"] *= np.exp(-step / 0.35)
    wild = s.storm > 0.45 and s.drops > 0
    row = s.calm > 3 and not wild
    six = wild and s.since < 8
    scene = (s.scene + (s.drops - 1)) % 4 if wild else -1
    if wild and s.since < 32:
        scene = 0  # it always starts with the dog
    if scene != st["scene"]:
        st.update(scene=scene, walk=[1, 5], gone=0.0, runs=0, leg=0)
    bowling = not row and (not wild or scene == 1) and not six

    # --- the yard ------------------------------------------------------------------
    crash = np.exp(-st["bowled"] / 0.8)
    add(rgb, c["bin"], st["bin"] * (not six) * (0.55 + 0.35 * ear.thump) * (1 - 0.7 * crash))
    if crash > 0.03:  # the lid comes off
        hop = -0.25 + 1.3 * min(1.0, st["bowled"] * 1.2)
        add(rgb, c["bin"], st["posts"][1] * (np.abs(y - hop) < 0.13) * 1.3 * crash)
    if not six:
        add(rgb, c["concrete"], st["pitch"] * (y < -1.25) * (0.12 + 0.45 * ear.thump * s.drive))
        add(rgb, c["thongs"], st["window"] * 0.28)

    # --- the din: as strong as the drums, in the first over as much as in a chorus --------------
    din = s.drive if not row else 0.0
    st["bass"] += (ear.rumble * din - st["bass"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    st["thud"] += step
    st["sprint"] += step
    if (ear.kick or s.drop) and st["thud"] > 0.6:
        st["thud"], st["side"] = 0.0, (st["side"] + 1) % 3
    if ear.snap and not ear.kick and st["sprint"] > 1.4:
        st["sprint"], st["end"] = 0.0, -st["end"]
    if din > 0.1:
        # every third paling, the ones beside them on the next kick, and the rattle runs from the front to the back
        come = st["far"] < 0.5 + 5.0 * st["thud"]
        turn = np.where(come, st["side"], (st["side"] - 1) % 3)
        rattle = np.exp(-st["thud"] / 0.45)
        much = (st["paling"] == turn) * (0.36 + 0.46 * rattle * come + 0.15 * six) * din
        up = np.flatnonzero(much)
        rgb[st["palings"][up]] += c["board"] * much[up, None].astype(np.float32)
        add(rgb, c["concrete"], st["pitch"] * (0.08 + 1.15 * np.exp(-st["thud"] / 0.22)) * din)
        bins = st["bins"]
        full = y[bins] < -0.65 + 1.45 * st["bass"]
        slats = (y[bins] * 6.2 + 0.5) % 1 < 0.60
        rgb[bins] += c["bin"] * (full * slats * (0.55 + 0.5 * rattle) * din * (not six))[:, None]
        if st["sprint"] < 1.5 and not six:  # two fielders, one from each end
            at = 1.5 - 2.0 * st["sprint"]
            for way, tint in ((st["end"], "singlet"), (-st["end"], "thongs")):
                rgb[st["top"]] += c[tint] * ((np.abs(x[st["top"]] - way * at) < 0.30) * 1.15 * din)[:, None]

    # --- the bowling ----------------------------------------------------------------
    if bowling:
        over = 4 if wild else 8
        n, t = int(st["pos"] // over), st["pos"] % over * 8 / over
        if n != st["ball"]:
            st["ball"] = n
            st["miss"] = n % 6 == 4
            st["away"] = AWAY[int(f.cube.rng.integers(len(AWAY)))]
        if t < 4:  # along the roof, down the front post, and in off the concrete
            head = t / 1.6 if t < 1.6 else 1 + (t - 1.6) if t < 2.6 else 2 + (t - 2.6) / 1.4
            streak(f, rgb, (6, 7, 5, 1), head, 0.45, c["ball"])
        elif st["miss"]:
            if st["bowled"] > 6:
                st["bowled"] = 0.0
        else:
            if st["swing"] > 3.9 * over / 8:
                st["swing"] = 0.0
            run = 4 * (1 - np.exp(-(t - 4) / 1.7))
            if t < 7.5:
                streak(f, rgb, st["away"], run, 0.8, c["ball"])

    # --- the drop: six, and out ---------------------------------------------------------
    if six:
        t = s.since
        streak(f, rgb, (5, 1, 3, 7, 6, 4), 0.4 + t * 2.2, 1.7, c["ball"] * 1.3, 0.4)
        add(rgb, c["board"], st["posts"][0] * st["plank"] * (0.35 + 0.6 * np.exp(-max(0.0, t - 1.1)) * (t > 1.1)))
        for side in (1, 5):  # the umpire's arms, three boards each, up the crowd's two posts
            for k in range(3):
                if t > k:  # the first board goes up on the drop itself
                    low = -0.95 + 0.68 * k
                    pop = np.exp(-(t - k) / 0.7)
                    add(rgb, c["board"], st["posts"][side] * (y > low) * (y < low + 0.5) * (0.7 + 0.5 * pop))
        if t > 3:  # and his hands meet over his head
            add(rgb, c["board"], (y > 0.95) * (z > 0.95) * (np.abs(x) < 1.02) * (np.abs(x) > 1.02 - 0.55 * (t - 3)) * (0.65 + 0.5 * np.exp(-st["thud"] / 0.4)))
    elif wild and scene in (0, 3):
        # The ball gets away, and in the first of these the dog is after it
        st["gone"] += step * (1.0 if scene == 0 else 1.5)
        while st["gone"] > len(st["walk"]) - 1:
            before = len(st["walk"])
            st["walk"] = ways(f.cube, st["walk"], scene == 0 and s.drops < 2)
            st["gone"] -= before + 1 - len(st["walk"])
            st["fence"][st["walk"][-2]] = 1.0
        streak(f, rgb, st["walk"], st["gone"], 0.5, c["ball"], 0.13)
        if scene == 0:
            nose = st["gone"] - 0.62 - 0.10 * np.sin(np.pi * st["pos"])
            stretch = 0.30 + 0.14 * np.sin(2 * np.pi * st["pos"])
            for i in range(len(st["walk"]) - 1):
                if i - 0.1 < nose < i + 1.8:
                    idx, along = f.cube.route(st["walk"][i], st["walk"][i + 1])
                    b = nose - i - along
                    rgb[idx] += c["dog"] * ((b > 0) & (b < stretch))[:, None] * (0.9 + 0.3 * ear.thump)
                    rgb[idx] += c["board"] * (((b > 0) & (b < 0.06)) * 0.9 + (np.abs(b - stretch - 0.07) < 0.025) * 0.6)[:, None]
        else:  # palings shake where it hits
            for k, hit in enumerate(st["fence"]):
                if hit > 0.05:
                    add(rgb, c["board"], st["posts"][k & 5] * st["plank"] * hit * 0.75)
    elif wild and scene == 2:
        # Quick singles: they cross in the middle and one more board goes up on the far post
        t = st["pos"] / 2
        leg, part = int(t), t % 1
        if leg != st["leg"]:
            st["leg"], st["runs"] = leg, st["runs"] % 6 + 1
        ease = part * part * (3 - 2 * part)
        for who, tint in ((ease, "singlet"), (1 - ease, "thongs")):
            at = 1.15 - 2.3 * (who if leg % 2 == 0 else 1 - who)
            add(rgb, c[tint], st["pitch"] * (np.abs(x - at) < 0.26) * 1.1)
        add(rgb, c["board"], st["posts"][4] * ((y + 1.2) % 0.4 < 0.24) * (y < -1.2 + 0.4 * st["runs"]) * 0.75)

    # --- arguing the rules ------------------------------------------------------------
    if row:
        cross = float(np.clip(s.calm / 32, 0, 1))
        speaker = int(st["pos"] // 2) % 2
        for who, (post, tint) in enumerate(((5, "singlet"), (4, "thongs"))):
            loud = h.level if who == speaker or cross > 0.8 else 0.0
            mouth = 0.17 + (0.45 + 0.65 * cross) * loud
            add(rgb, c[tint], st["posts"][post] * (np.abs(y - 0.15) < mouth) * (0.6 + 0.5 * loud))
        add(rgb, c["ball"], st["pitch"] * (np.abs(x - 0.1) < 0.12) * 0.8)
    rgb *= alive * s.light * (1 - 0.3 * h.shine)

    # --- the bat, on the squelch --------------------------------------------------------
    if not (wild and scene == 2):
        q = st["swing"]
        big = 1.35 if six else 1.0
        lean = np.clip(q / 0.22, 0, 1) if q < 0.7 else np.clip(1 - (q - (6.5 if six else 0.7)) / 0.9, 0, 1)
        angle = lean * np.pi / 2 + 0.16 * st["tap"] * (lean < 0.05)
        near = st["batter"]
        px, py = x[near] + 1.15, y[near] + 1.15
        co, si = np.cos(angle), np.sin(angle)
        length, off = px * si + py * co, px * co - py * si
        start = 1.0 * (1 - lean) + 0.1  # it rests on the lid, and comes down to the ground
        blade = (length > start) & (length < start + 1.05 * big) & (np.abs(off) < 0.22)
        grip = (length >= start + 1.05 * big) & (length < start + 1.35 * big) & (np.abs(off) < 0.22)
        hit = np.exp(-q / 0.5)
        shine = alive * s.hero_light * (0.40 + 0.85 * max(h.level * h.shine, st["tap"], hit))
        rgb[near] *= (1 - 0.8 * blade)[:, None]
        rgb[near] += (c["bat"] * (blade * shine)[:, None] + c["concrete"] * (grip * 0.5 * shine)[:, None])
        rgb[near] += c["board"] * (blade * hit * 0.7 * alive)[:, None]
