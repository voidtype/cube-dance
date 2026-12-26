"""The raincloud that kept one person company. A small bruise-grey cloud sits over a single post and
rains straight down it in thin pewter lines, on a coral dot at the bottom who bobs with the singing.
When she runs to the next post the rain breaks off, the cloud hurries after and starts again. At the
drop she's gone, up through the roof as a hard tilted streak, and the cloud is left on the floor
crying rings into its own puddle. The next time she has company: a gold streak that crosses hers.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "642976_Cry For You_(Darren Styles Remix)", "artist": "", "bpm": 144.0, "seconds": 326}
SWATCHES = {"coral": "#ff3320", "hot": "#ffd2c2", "bruise": "#5b5480", "pewter": "#6d7f9c", "gold": "#ffb01e"}
LAP = (5, 7, 3, 1, 0, 2, 6, 4)  # once along eight edges: up, over, down, along...
LUMPS = ((0.0, 0.0, 0.52), (-0.62, -0.03, 0.36), (0.60, 0.0, 0.42), (0.12, 0.10, 0.44))


def setup(cube):
    g = Place(cube)
    x, z = g.x, g.z
    front = np.abs(z) >= np.abs(x)
    u = np.where(front, np.where(z > 0, (x + 1) / 2, 2 + (1 - x) / 2),
                 np.where(x > 0, 1 + (1 - z) / 2, 3 + (z + 1) / 2)) % 4
    key = np.round(cube.xyz[:, 0] * 25).astype(int) * 1000 + np.round(cube.xyz[:, 2] * 25).astype(int)
    _, strand = np.unique(key, return_inverse=True)
    strand = strand.ravel()
    luck = cube.rng.random(strand.max() + 1).astype(np.float32)[strand]
    upright = g.post | g.corner
    legs = [cube.route(LAP[k], LAP[(k + 1) % 8]) for k in range(8)]
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "u": u.astype(np.float32),
            "y": g.up.astype(np.float32), "x": x.astype(np.float32), "z": z.astype(np.float32), "luck": luck,
            "upright": upright.astype(np.float32), "floor": ((g.y < -0.84) & ~g.post).astype(np.float32),
            "roof": ((g.y > 0.84) & ~g.post).astype(np.float32), "legs": legs,
            "her": 1.0, "goal": 1.0, "still": 0.0, "bob": 0.0, "cloud": 1.0, "high": 0.90, "showers": [], 
            "drift": 0.0, "tears": [], "run": 0.0, "pass": 0.0, "turn": 0.0, "hot": 0.0,
            "since": 999.0, "drops": 0, "rested": False, "quiet": 9.0, "rolling": 0.0, "calm": 0.0, "storm": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, u, y = st["hero"], st["u"], st["y"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, float(f.dt / s.span)
    if f.discontinuity:
        st["showers"].clear(), st["tears"].clear()
        st.update(high=0.90, still=0.0, since=999.0, drops=0, rested=False, quiet=9.0, rolling=0.0, calm=0.0, storm=0.0)
    alive = min(1.0, 3 * f.energy)
    thump, drive = float(ear.thump), float(s.drive)

    def ease(name, to, over):
        st[name] = float(st[name] + (to - st[name]) * (1 - np.exp(-beats / over)))
        return st[name]

    def add(tone, amount):
        lit = np.flatnonzero(amount > 0.004)
        rgb[lit] += tone * amount[lit][:, None].astype(np.float32)

    def round_gap(at):
        """How far round from a place, in metres, with a sign."""
        d = u - float(at) % 4
        return (d - 4 * (d > 2) + 4 * (d < -2)) * 2.6

    # A run of kicks at full weight after a rest is the drop. One boom isn't: that only makes her jump.
    st["calm"] = st["calm"] + beats if ear.drive < 0.4 else 0.0
    ease("storm", 1.0 if ear.drive > 0.6 else 0.0, 2.0)
    st["rested"] = st["rested"] or st["calm"] > 10 and st["since"] > 20
    st["quiet"] = 0.0 if ear.kick else st["quiet"] + beats
    st["rolling"] = st["rolling"] + beats if st["quiet"] < 1.3 and ear.drive > 0.5 else 0.0
    st["since"] = min(999.0, st["since"] + beats)
    drop = st["since"] > 20 and st["rolling"] > 2.6 and (s.drop or st["rested"] and ear.kick)
    if drop:
        st["since"], st["rested"] = 0.0, False
        st["drops"] += 1
    since = st["since"]
    gone = since < 24 or st["storm"] > 0.6 and not st["rested"] and (st["drops"] > 0 or s.opened > 96)
    scene = (int(min(since, 992) // 32) + (2 if st["drops"] % 2 == 0 and st["drops"] else 0)) % 4 if gone else -1
    if since < 14:
        scene = 0
    pair = st["drops"] >= 2
    chase = scene == 3
    ease("bob", float(h.level) if h.on else 0.0, 0.12 if h.on else 0.4)
    ease("hot", 1.0 if h.on else 0.0, 0.08 if h.on else 0.4)
    st["drift"] += beats * 0.25

    # --- where she is, and where the cloud thinks she is ------------------------------
    st["still"] += beats
    if not gone:
        if st["still"] > 7.5 and (h.note or ear.beat or st["still"] > 9):
            now = int(st["goal"]) % 4  # the front three posts: she runs out and back
            st["goal"] += 1 if now == 0 else -1 if now == 2 else 1 if now == 3 or f.cube.rng.random() < 0.5 else -1
            st["still"] = 0.0
        step = beats / 1.3
        st["her"] = float(st["her"] + np.clip(st["goal"] - st["her"], -step, step))
        slow = beats / 2.4 if st["still"] > 1.0 else 0.0  # it notices late, and it's not fast
        st["cloud"] = float(st["cloud"] + np.clip(st["goal"] - st["cloud"], -slow, slow))
    elif chase:
        st["turn"] += beats * 0.5
        st["cloud"] = float(st["cloud"] + beats * 0.40)
    else:  # left behind at the nearest post
        st["cloud"] = float(st["cloud"] + (round(st["cloud"]) - st["cloud"]) * (1 - np.exp(-beats / 0.5)))
        st["her"] = st["goal"] = float(round(st["cloud"]))
        st["still"] = 4.0
    ease("high", 0.90 if not gone or chase else 0.10, 0.45 if gone else 2.0)

    # --- the rain: one post, thin lines, starting and stopping from the top -------------
    there = abs(st["cloud"] - round(st["cloud"])) < 0.03 and not gone and st["high"] > 0.8
    raining = st["showers"] and st["showers"][-1][2] is None
    if there and not raining:
        st["showers"].append([round(st["cloud"]) % 4, 0.0, None])
    elif not there and raining:
        st["showers"][-1][2] = 0.0
    for shower in st["showers"]:
        shower[1] += beats
        if shower[2] is not None:
            shower[2] += beats
        depth = 0.86 - y
        d = np.abs(round_gap(shower[0]))
        fall = depth * 3.2 - shower[1] * 1.9 + st["luck"] * 9
        fall = fall - np.floor(fall)
        lines = (fall > 0.50) * (st["luck"] * 5 % 1 < 0.72) * (depth > 0) * (depth < shower[1] * 0.6)
        if shower[2] is not None:
            lines = lines * (depth > shower[2] * 0.6)
        add(c["pewter"], lines * (d < 0.36) * st["upright"] * (alive * (0.60 + 0.25 * drive)))
        # Splashes where it lands
        hop = (np.abs(d - 0.20 - 0.30 * (shower[1] % 1.0)) < 0.035) * st["floor"]
        if shower[1] > 1.6 and shower[2] is None:
            add(c["pewter"], hop * (alive * (1 - shower[1] % 1.0)))
    st["showers"] = [w for w in st["showers"] if w[2] is None or w[2] < 1.8]

    # --- the cloud ------------------------------------------------------------------------
    way, up = round_gap(st["cloud"]), (y - st["high"]) * 2.6
    body = np.full(len(u), 9.0, np.float32)
    for dx, dy, r in LUMPS:
        r = r * (1.0 + 0.10 * thump * drive)
        body = np.minimum(body, ((way - dx) ** 2 + ((up - dy) * 1.25) ** 2) / (r * r))
    near = np.flatnonzero(body < 1)
    puff = np.sin(way[near] * 9 + st["drift"] * 5) * np.sin(up[near] * 11 - st["drift"] * 3 + st["luck"][near] * 5)
    full = np.zeros(len(u), np.float32)
    full[near] = 0.30 + 0.70 * (puff > -0.45)
    rim = (body < 1) & (body > 0.80)
    sad = 0.75 if gone and not chase else 1.0
    add(c["bruise"], full * (alive * sad * 0.85))
    add(c["pewter"], rim * (alive * sad * 0.55))

    # Left on the floor, it cries: a ring in the puddle every other beat
    if gone and not chase:
        if ear.beat and ear.beats % 2 == 0:
            st["tears"] = st["tears"][-4:] + [0.0]
        puddle = np.abs(way)
        add(c["bruise"], st["floor"] * (puddle < 1.1) * (np.sin(way * 21) > 0.2) * 0.5)
        for age in st["tears"]:
            ring = np.abs(puddle - 0.35 - age * 0.42) < 0.06
            add(c["pewter"], ring * st["floor"] * max(0.0, 1 - age / 5.5))
    st["tears"] = [t + beats for t in st["tears"] if t < 5.5 and gone]

    rgb *= (1 - 0.35 * h.shine) * s.light
    bright = float(s.hero_light) * max(alive, 0.3)
    coral = c["coral"] + (c["hot"] - c["coral"]) * (0.22 * st["hot"])

    # --- her ---------------------------------------------------------------------------------
    if not gone:
        d = np.abs(round_gap(st["her"]))
        size = 0.17 + 0.05 * thump * drive
        low = 0.05 + 0.24 * st["bob"]
        jump = min(1.0, st["rolling"] / 2.6) if st["rested"] else 0.0  # up the post, ready to go
        dot = (d < size) & (np.abs(y - low) * 2.6 < size) | (d < 0.36) & (y < 0.95 * jump) & (st["upright"] > 0) & (jump > 0)
        lag = np.sign(st["goal"] - st["her"]) * round_gap(st["her"])
        dash = (lag < 0) & (lag > -0.8) & (y < 0.08) & (abs(st["goal"] - st["her"]) > 0.02)
        on = np.flatnonzero(dot | dash)
        rgb[on] = coral * bright
        return
    if drop:
        st["pass"], st["run"] = 0.45, 0.0
    st["pass"] += beats
    st["run"] += beats * 1.0

    if scene == 0:  # up through the roof at full tilt, again and again
        n, part = int(st["pass"] // 2), st["pass"] % 2 / 2
        for j in range(2 if pair else 1):
            tilt = (n + j) % 2 * 2 - 1
            plane = (y - 0.5) * 2.6 + 0.80 * tilt * st["x"] + 0.35 * st["z"]
            head = -2.55 + 5.4 * part
            thick = 0.34 if since < 4 else 0.24
            for back, wide in ((0.0, thick), (0.55, 0.10), (0.90, 0.06)):
                on = np.flatnonzero(np.abs(plane - head + back) < wide)
                rgb[on] = (c["gold"] if j else coral) * (bright * (1.0 if back == 0 else 0.8))
        if since < 2.2:  # she leaves by the post she was standing at
            d = np.abs(round_gap(st["her"]))
            shot = (d < 0.36) & (st["upright"] > 0) & (y < 0.25 + 1.6 * since) & (y > 1.3 * since - 1.3)
            rgb[np.flatnonzero(shot)] = coral * bright
    elif scene == 1:  # running the frame: over the roof, down, along, and up again
        for j in range(2 if pair else 1):
            for k, (idx, along) in enumerate(st["legs"]):
                behind = (st["run"] + 4 * j - k - along) % 8
                on = behind < 1.9
                tail = np.where(behind < 0.35, 1.0, 0.75 * (np.sin(behind * 28) > -0.5))
                rgb[idx[on]] = ((c["gold"] if j else coral) * (tail[on] * bright)[:, None]).astype(np.float32)
    elif scene == 2:  # winding up the posts like a stair
        st["turn"] += beats * 0.25
        for j in range(2 if pair else 1):
            wind = (u / 4 * 2 - y * 0.5 * (1 - 2 * j) + 0.5 * j - st["turn"] * (1 - 2 * j)) % 1.0
            on = np.flatnonzero(wind < 0.15 + 0.05 * thump)
            rgb[on] = (c["gold"] if j else coral) * bright
    else:  # round the roof, with the cloud puffing along behind and never catching up
        for j in range(2 if pair else 1):
            lead = round_gap(st["cloud"] + 1.6 + 0.3 * np.sin(st["turn"]) + 0.62 * j)
            streak = (lead < 0.15) & (lead > -1.15) & (st["roof"] > 0)
            feet = (np.abs(lead) < 0.4) & (y > 0.86 - 0.5 * thump) & (st["upright"] > 0)
            rgb[np.flatnonzero(streak | feet)] = (c["gold"] if j else coral) * bright
