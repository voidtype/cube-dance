"""A wall of pet-shop tanks at midnight in Tokyo. Every corner of the cube is a glass box of aqua, peach or violet water with
one restless thing inside, and it keeps bumping the glass: one diagonal pair of tanks on the kick, the other on the snare.
The growl of the bass slops the water up the sides. More tanks are switched on as the intro goes.

Before the drop the shop goes black and only eyes are left. Then the glass flies off, the water's gone and all eight bolt over
the same crossing: they leave the corners on the kick, pass each other in the middle on the snare, where the white stripes
burst open under them, and the bass writes neon signs up the posts. The next drop is a stampede round the front instead.
In the breakdown the tanks stand empty and one of them pads round the front alone, leaving footprints.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shibuya Pet Store", "artist": "The Upbeats/Noisia", "bpm": 172.0, "seconds": 290}
SWATCHES = {"aqua": "#00c8d8", "peach": "#ff7a4a", "violet": "#7028ff", "lime": "#90ff10", "orange": "#ff5a00",
            "pink": "#ff1478", "yellow": "#ffc800", "white": "#f4f4ff"}
GLASS = 0.54     # how far a tank reaches from its corner, 1 is the middle of an edge

# One for each corner, in the cube's own order: left before right, bottom before top, back before front
WATER = ("violet", "aqua", "aqua", "peach", "peach", "violet", "violet", "aqua")
FUR = ("yellow", "orange", "pink", "lime", "lime", "yellow", "orange", "pink")
HOPS = np.array([3, 2, 5, 1, 1, 3, 2, 5])     # how each one runs: 1 glides like a snake, 2 leaps like a frog, 5 scurries
LONG = np.array([.20, .22, .17, .30, .30, .20, .22, .17])
OPEN = np.array([6, 0, 7, 2, 5, 3, 4, 1])     # the order the tanks are switched on, the front four first


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    u = p[np.arange(cube.n), axis]
    front = at.z > 0.7
    back = at.z < -0.7
    face = front | back
    # Right round the front (and the back) picture, 0 to 4
    x, y = at.x, at.y
    ring = np.where(np.abs(x) > np.abs(y), np.where(x > 0, 1.5 - y / 2, 3.5 + y / 2), np.where(y > 0, 0.5 + x / 2, 2.5 - x / 2)) % 4
    # The two corners at the ends of each light's edge
    half = np.array([4, 2, 1])[axis]
    low = at.near & ~half
    pair = np.isin(at.near, (1, 7, 2, 4))     # diagonal tanks go together
    return {
        "hero": Hero("bass", 50, 400), "score": Score(), "at": at, "axis": axis, "u": u.astype(np.float32),
        "deep": (1 - np.abs(u)).astype(np.float32), "front": front, "face": face, "ring": ring.astype(np.float32),
        "from": low, "to": low | half, "pair": pair, "near": np.where(front, 1.0, np.where(back, 0.5, 0.65)).astype(np.float32),
        "path": np.where(axis == 0, 1, -1) * (1 - np.abs(u)).astype(np.float32),     # through a tank: along the rail or up the post
        "high": ((np.abs(p[:, 1]) - 0.54) / 0.46 * np.sign(p[:, 1])).astype(np.float32),
        "row": np.clip(((at.y + 0.72) / 1.44 * 7).astype(int), 0, 6), "gap": (at.y + 0.72) / 1.44 * 7 % 1.0 < 0.8,
        "stripe": np.floor((u + 1) * 5.5).astype(int) % 2 == 0, "plain": ~at.corner,
        "water": None, "signs": np.zeros((4, 7), int), "step": 0, "wrong": 0, "loose": 0.0, "hush": 0.0, "growl": 0.0,
        "kick": 9.0, "snare": 9.0, "walk": 0.0, "run": 0.0, "slop": 0.0,
    }


def gait(q, hops):
    """0 to 1 across the road, in so many leaps."""
    n = q * hops
    whole = np.floor(n)
    part = np.clip((n - whole) * 1.35, 0, 1)
    return np.clip((whole + part * part * (3 - 2 * part)) / hops, 0, 1)


def loose_yet(song):
    """True from a chorus until the next breakdown."""
    past = [x.kind for x in song.phrases if x.time <= (song.elapsed or 0) and x.kind in ("chorus", "down", "intro")]
    return bool(past) and past[-1] == "chorus"


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if st["water"] is None:
        st["water"] = np.stack([c[k] for k in WATER])[g.near]
        st["fur"] = np.stack([c[k] for k in FUR])
        st["neon"] = np.stack([c[k] for k in ("pink", "aqua", "violet", "lime", "yellow")])
    if f.discontinuity:
        st.update(loose=0.0, hush=0.0, kick=9.0, snare=9.0)
    alive = min(1.0, 3 * f.energy)
    for name in ("kick", "snare", "walk"):
        st[name] += beats
    st["growl"] += (h.level - st["growl"]) * (1 - np.exp(-beats / (0.08 if h.level > st["growl"] else 0.4)))
    growl = st["growl"]
    song = f.track if f.track and f.track.phrase else None

    # Two beats to a crossing: off on the kick, in the middle on the snare
    if ear.beat:
        st["step"] += 1
    beat = song.beat if song else None
    if beat:
        st["step"] += (beat - 1 - st["step"]) % 4
    elif ear.snap and f.audio.beat < 0.3 and s.drive > 0.5:
        st["wrong"] = max(0, st["wrong"] + (1 if st["step"] % 2 == 0 else -1))
        if st["wrong"] > 5:
            st["step"], st["wrong"] = st["step"] + 1, 0
    if ear.beat:
        st["snare" if st["step"] % 2 else "kick"] = 0.0
    q = (st["step"] % 2 + min(f.audio.beat, 0.999)) / 2
    away = st["step"] // 2 % 2 == 1

    if s.drop:
        st["loose"], st["hush"] = 1.0, 0.0
    elif song and s.drive > 0.7 and loose_yet(song):     # the deck was started in the middle of the chase
        st["loose"] = min(1.0, st["loose"] + beats)
    if s.calm > 6 and s.since > 8:
        st["loose"] = max(0.0, st["loose"] - beats / 4)
    st["hush"] += (float(s.drive < 0.4 and s.drops > 0) - st["hush"]) * (1 - np.exp(-beats / 2))
    loose, hush = st["loose"], st["hush"]
    going = float(np.clip((8 - s.togo) / 7, 0, 1))
    front, near, deep, path = st["front"], st["near"], st["deep"], st["path"]
    kick, snare = np.exp(-st["kick"] / 0.4), np.exp(-st["snare"] / 0.4)

    # --- the shop ------------------------------------------------------------------------------------------------------------------
    if loose < 0.98:
        shop = (1 - loose) * alive
        bar = song.bar if song and song.bar else s.opened // 4
        lit = 8 if s.drops or s.togo < 40 else 2 + bar // 4
        on = (OPEN < lit)[g.near]
        pair = st["pair"]
        inside = deep < GLASS
        bump = np.where(pair, kick, snare) * s.drive
        # the water slops from side to side, and up when the bass growls
        st["slop"] += beats * 0.25
        level = 0.18 + 0.75 * growl * s.drive + 0.22 * np.sin(2 * np.pi * st["slop"] + 5 * g.x + 2 * g.y)
        wet = np.where(g.y > 0, st["high"] - 0.15, st["high"] + 1.1) < level
        full = (1 - hush) * (1 - 0.85 * going)
        water = inside & on & wet
        rgb += st["water"] * (water * (0.30 + 0.60 * bump) * full * shop * near)[:, None]
        pane = on & (np.abs(deep - GLASS) < 0.035)
        rgb += (0.55 * st["water"] + 0.45 * c["white"]) * (pane * np.clip(0.30 + 0.9 * bump, 0, 1) * (1 - 0.6 * going) * (1 - 0.35 * hush) * shop * near)[:, None]
        # each one throws itself at the glass, there and back
        swing = np.cos(2 * np.pi * np.where(np.isin(np.arange(8), (1, 7, 2, 4)), q, q - 0.5))
        side = np.where(np.arange(8) % 3 == 0, -1, 1) * (1 if st["step"] // 16 % 2 else -1)
        there = side * (GLASS - 0.16) * np.sign(swing) * np.abs(swing) ** (1 / np.minimum(HOPS, 3)) * (0.35 + 0.65 * s.drive)
        body = np.clip((0.18 - np.abs(path - there[g.near])) / 0.04, 0, 1) * st["face"] * on * inside
        body = body * (1 - hush) * (1 - 0.7 * going) * shop * near
        rgb *= (1 - body)[:, None]
        rgb += st["fur"][g.near] * body[:, None]
        if hush > 0.03:     # everyone's gone but one, padding round the front, and its wet footprints dry behind it
            nose = st["walk"] * 0.125 % 4
            behind = (nose - st["ring"]) % 4
            prints = front * np.clip(1 - behind / 2.2, 0, 1) * (st["ring"] * 7 % 1.0 < 0.5) * 0.6
            pet = front * np.clip((0.15 - np.abs((behind + 0.15) % 4 - 0.15)) / 0.03, 0, 1)
            here = np.maximum(prints, pet) * hush * shop
            rgb *= (1 - pet * hush)[:, None]
            rgb += np.where(pet[:, None] > 0.1, c["lime"], c["aqua"]) * here[:, None]

    # --- Shibuya crossing ------------------------------------------------------------------------------------------------------------
    if loose > 0.02:
        wild = loose * (1 - 0.8 * going) * (0.35 + 0.65 * s.drive)
        axis, u, plain = st["axis"], st["u"], st["plain"]
        stampede = (s.drops + s.scene // 2) % 2 == 0
        upward = not stampede and s.scene % 2 == 1      # the second eight bars they take the posts, and the signs move to the sides
        road = axis != 2 if upward else axis != 1
        # white stripes burst open from the middle as they pass
        reach = 1.25 * (1 - np.exp(-st["snare"] / 0.25))
        burst = (np.abs(u) < reach) * snare
        paint = (road if not stampede else axis != 1) & st["stripe"] & plain
        rgb += c["white"] * (paint * (0.10 * front + 0.75 * burst) * wild * near)[:, None]
        # neon signs, as tall as the bass is loud, and new ones each time it speaks
        if h.note:
            st["signs"] = f.cube.rng.integers(0, 5, (4, 7))
        if upward:
            place, row, gap = axis == 2, np.clip((u + 1) * 3.5, 0, 6).astype(int), (u + 1) * 3.5 % 1.0 < 0.8
        else:
            place, row, gap = axis == 1, st["row"], st["gap"]
        sign = place & plain & gap & (np.abs(row - 3) < 0.4 + 2.4 * growl)
        rgb += st["neon"][st["signs"][g.quarter, row]] * (sign * (0.35 + 0.5 * growl) * wild * near)[:, None]
        swell = 1 + 0.35 * growl
        if stampede:
            # round and round the front, a side to each crossing, nose to tail
            st["run"] += beats * (0.35 + 0.35 * np.exp(-st["kick"] / 0.5)) * (1 if s.scene % 2 == 0 else -1)
            way = 1 if s.scene % 2 == 0 else -1
            behind = (way * (st["run"] - np.where(front, st["ring"], -st["ring"]))) % 4
            who = (behind).astype(int) % 4
            behind = behind % 1.0
            size = 0.34 * swell
            feet = np.sin(2 * np.pi * (behind * 5 + 2 * q)) > -0.55
            body = st["face"] * np.clip((size - behind) / 0.04, 0, 1) * np.where(behind < 0.2, 1.0, 0.55 * feet)
            coat = st["fur"][np.array([1, 3, 5, 7])[who]]
        else:
            # everyone at once from both kerbs, back again two beats later
            run = gait(q, HOPS)
            run = 1 - run if away else run
            size = LONG * 1.25 * swell
            here = 2 * run - 1
            a, b = st["from"], st["to"]
            flip = -1 if away else 1
            ahead_a, ahead_b = flip * (here[a] - u), flip * (u + here[b])     # how far behind each nose
            tail_a = np.where(ahead_a > -0.10, np.clip(1 - ahead_a / (2.0 * size[a]), 0, 1), 0)
            tail_b = np.where(ahead_b > -0.10, np.clip(1 - ahead_b / (2.0 * size[b]), 0, 1), 0)
            first = tail_a >= tail_b
            body = np.maximum(tail_a, tail_b) * road
            body = np.where(body > 0.45, 1.0, np.where(body > 0.12, 0.35, 0.0))
            coat = np.where(first[:, None], st["fur"][a], st["fur"][b])
        body = body * wild * near
        rgb *= (1 - np.minimum(1, 1.5 * body))[:, None]
        rgb += coat * body[:, None]
        # the glass flies off the tanks and smashes together in the middle of every edge
        if s.since < 2 and s.drops:
            fly = GLASS + (1.05 - GLASS) * (1 - (1 - min(1, s.since)) ** 2)
            shard = (deep > GLASS - 0.1) & (np.abs(deep - fly) < 0.17) * (2 - s.since > 0.5)
            fade = np.clip(2 - s.since, 0, 1)
            rgb *= (1 - shard * fade)[:, None]
            rgb += c["white"] * (shard * fade * near)[:, None]

    rgb *= s.light
    # lights out: nothing left but eyes, then they blink
    if s.togo < 4.5 and s.togo > 0.12:
        rgb *= 0.25 if s.togo > 1.2 else 0.04
        blink = 0.0 if 0.9 < s.togo % 2 < 1.05 else 1.0
        eyes = st["face"] & (np.abs(np.abs(path) - 0.20) < 0.045)
        rgb *= (1 - eyes)[:, None]
        rgb += c["yellow"] * (eyes * blink * near * alive * 0.9)[:, None]
