"""The salt pans at Salinas. The floor is still rose-pink brine in shallow squares, white crust creeping in from
the borders, small bright cones of raked salt on the corners, and nothing at all above. Every plucked note
shows something long and silver-green sliding beneath the pink. The drop is its tail: the stalk shoots up a
post, two broad flukes spread along the roof, hang there with the scales running, then smack the floor, and
every pan jumps up the posts as spray. Later the whole animal leaps over the frame and dives, and then two
tails rise from opposite corners and come down together."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Mermaid of Salinas - Boris Brejcha Remix", "artist": "Basement Jaxx", "bpm": 125.0, "seconds": 442}
SWATCHES = {"brine": "#ff2f6e", "blush": "#ff8fa6", "salt": "#fff4ea", "scale": "#0fb877", "silver": "#c2ffe2"}

LEAP = (5, 7, 3, 1, 0, 2, 6, 4, 5)  # up, over, down, under, up, over, down, under
TAILS = ((5, 7, 3, 6), (0, 2, 3, 6), (1, 3, 7, 2), (4, 6, 7, 2))  # foot, top, and where the flukes point


def setup(cube):
    rng, xyz = cube.rng, cube.xyz
    x, y, z = xyz.T
    floor = np.flatnonzero(y < -0.95)
    fx, fz = x[floor], z[floor]
    side = np.argmax(np.stack((fz, fx, -fz, -fx)), axis=0)
    part = np.choose(side, (fx, -fz, -fx, fz)) / 2.7 + 0.5
    u = (side + np.clip(part, 0, 0.9999)) % 4  # once round the floor is 4
    spot = u * 3
    pan = spot.astype(int) % 12
    bank = np.minimum(spot % 1, 1 - spot % 1)  # 0 on a border between pans, 0.5 in the middle
    # Cones of salt on the four floor corners, each its own height
    lean = np.maximum(1.33 - np.abs(x), 1.33 - np.abs(z))
    corner = (x > 0) * 2 + (z > 0)
    heap = np.flatnonzero((lean < 0.60) & (y < 0.1))
    # Uprights for the spray: every strip throws two drops of its own
    up = np.flatnonzero((np.abs(x) > 0.95) & (np.abs(z) > 0.95) & ~cube.diagonals)
    _, strip = np.unique(np.round(xyz[up][:, [0, 2]] / 0.07).astype(int), axis=0, return_inverse=True)
    strip = np.ravel(strip)
    k = strip.max() + 1
    high = np.stack([0.5 + 1.9 * rng.random(k) ** 1.3, 0.3 + 1.0 * rng.random(k)], 1)[strip]
    legs = []
    for i in range(8):
        idx, along = cube.route(LEAP[i], LEAP[i + 1])
        legs.append((idx, (along + i).astype(np.float32), ((along * 15 + 0.5 * (rung(xyz, idx) % 2)) % 1.0 < 0.62)))
    tails = []
    for foot, top, *tips in TAILS:
        idx, along = cube.route(foot, top)
        stalk = (idx, along.astype(np.float32), (0.5 * (rung(xyz, idx) % 2) + along * 13).astype(np.float32))
        flukes = []
        for tip in tips:
            j, out = cube.route(top, tip)
            sink = (1.36 - y[j]) / 0.40  # 0 at the top of the beam, 1 underneath
            shape = sink < 1.15 - 1.0 * np.clip(out / 0.94, 0, 2) ** 1.7
            down, fall = cube.route(tip, tip ^ 2)
            flukes.append((j, out.astype(np.float32), shape, (0.5 * (rung(xyz, j) % 2) + out * 11).astype(np.float32),
                           down, fall.astype(np.float32)))
        tails.append((stalk, flukes, (foot > 3) * 2 + foot % 2))
    return {"hero": Hero("stab", 300, 1800), "score": Score(), "floor": floor, "u": u.astype(np.float32), "pan": pan,
            "bank": (bank + 0.05 * (rung(xyz, floor) % 3 - 1)).astype(np.float32), "full": np.zeros(12),
            "order": rng.permutation(12), "heap": heap, "cone": (y[heap] + 1.33 + 0.95 * lean[heap]).astype(np.float32),
            "whose": corner[heap].astype(int), "tall": np.array([0.75, 1.15, 0.90, 1.35], np.float32), "up": up,
            "high": high.astype(np.float32), "y0": (y[up] + 1.33).astype(np.float32), "post": corner[up].astype(int),
            "legs": legs, "tails": tails, "crust": 0.05, "swim": 0.4, "show": 0.0, "rings": [], "sprays": [],
            "big": 0.0, "now": 0.0, "act": 0, "slick": 0.0, "kick": 0.0, "was": 0.0, "round": 0, "pile": 0.35}


def rung(xyz, idx):
    """Which strip of a beam this is, near enough: neighbours differ."""
    return np.round((xyz[idx] % 0.35).sum(axis=1) / 0.11).astype(int)


def tail(rgb, c, one, t, strong, run, glow):
    """Up in half a beat, spread by one and a half, down on the sixth."""
    (idx, along, scale), flukes, _ = one
    rise = np.clip(t / 0.45, 0, 1)
    fall = np.clip((t - 5.45) / 0.55, 0, 1) ** 2
    if t >= 6:
        return
    bright = np.where((scale - run) % 1.0 < 0.58, 1.0, 0.0)
    body = (along < rise) & (along > 1.6 * fall - 0.6)
    lit = body * bright * (0.62 + 0.38 * glow) * strong
    lip = np.clip(1 - np.abs(along - rise) / 0.08, 0, 1) * (rise < 1)
    rgb[idx] += c["scale"] * (lit * (1 - 0.4 * along))[:, None] + c["silver"] * (lit * 0.45 * along + lip * strong)[:, None]
    spread = np.clip((t - 0.25) / 0.9, 0, 1) ** 0.6 * 0.97
    for j, out, shape, scale, down, dropped in flukes:
        if fall < 1 and t > 0.25:
            here = shape & (out < spread) & (out > 1.3 * fall)
            fin = here * np.where((scale - run) % 1.0 < 0.66, 1.0, 0.12) * (0.65 + 0.35 * glow) * strong
            edge = here & (out > spread - 0.09)
            rgb[j] += c["scale"] * (fin * (1 - 0.5 * out))[:, None] + c["silver"] * (fin * 0.65 * out + edge * 0.6 * strong)[:, None]
        if fall > 0.02:  # the tips come down the next posts
            rgb[down] += c["silver"] * ((np.abs(dropped - fall) < 0.15) * strong)[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"].clear(), st["sprays"].clear()
        st.update(big=0.0, crust=0.05, was=0.0, now=0.0)
    alive = 0.12 + 0.88 * min(1.0, 3 * f.energy)
    goal = float(np.clip((s.storm - 0.62) * 5, 0, 1))
    if s.drop or goal > 0.5 and st["was"] <= 0.5:
        st["now"], st["round"] = 0.0, st["round"] + 1
    st["was"] = goal
    st["big"] += (goal - st["big"]) * (1 - np.exp(-f.dt / (0.03 if s.since < 1 else 0.5)))
    big = st["big"]
    before = st["now"]
    st["now"] += beats
    now = st["now"]
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.4)
    st["slick"] += beats * 0.55
    st["show"] = 1.0 if h.note else st["show"] * np.exp(-beats / 0.8)
    st["swim"] += beats * (0.16 + 0.10 * s.drive)
    act = (int(now // 32) + (st["round"] % 2 == 0) * 2) % 3 if big > 0.05 else -1

    # --- what hits the water -------------------------------------------------------------
    def passed(period, at):
        return (before - at) // period != (now - at) // period and beats > 0

    if big > 0.5:
        lap = int(now // 8)
        if act != 1 and passed(8, 6.0):
            st["sprays"] = st["sprays"][-3:] + [[0.0, -1, 1.0]]  # the smack: every pan
            st["crust"] = 0.04
        if act != 1 and (s.drop or passed(8, 0.0)):
            st["sprays"] = st["sprays"][-3:] + [[0.0, st["tails"][lap % 4][2], 0.6]]
        if act == 1 and passed(8, 6.0):
            st["sprays"] = st["sprays"][-3:] + [[0.0, 1 if (now % 16) < 8 else 2, 0.8]]

    # --- the pans --------------------------------------------------------------------------
    st["crust"] = min(0.20, st["crust"] + beats * 0.0016 * (0.4 + s.drive))
    fill = np.zeros(12)
    fill[st["order"][:4 + min(3, s.opened // 32)]] = 1.0
    hit = max((np.exp(-a / 0.9) * p for a, w, p in st["sprays"] if w < 0), default=0.0)
    st["full"] += (fill - st["full"]) * (1 - np.exp(-beats / 6))
    level = st["full"].astype(np.float32)[st["pan"]]
    crust = np.clip((st["crust"] - st["bank"]) * 60 + 0.5, 0, 1)
    ripple = np.zeros_like(st["u"])
    for ring in st["rings"]:  # a note leaves two dark creases going apart in the pink
        gap = np.abs((st["u"] - ring[1] + 2) % 4 - 2)
        ripple = np.maximum(ripple, (np.abs(gap - 0.16 - 0.30 * ring[0]) < 0.035) * np.exp(-ring[0] / 1.5))
        ring[0] += beats
    st["rings"] = [r for r in st["rings"] if r[0] < 4][-2:]
    if h.note:
        st["rings"].append([0.0, st["swim"] % 4])
    calm = 0.36 + 0.16 * ear.rumble + 0.06 * s.drive
    pink = level * (1 - crust) * (1 - ripple) * calm * (1 - 0.35 * big)
    pink = np.maximum(pink, hit * (1 - crust))
    rgb[st["floor"]] += (c["brine"] * pink[:, None] + c["blush"] * (0.35 * hit * (1 - crust))[:, None]
                         + c["salt"] * (crust * (0.26 + 0.3 * hit))[:, None]) * alive

    # --- cones of salt, raked up a little on every kick ----------------------------------------
    st["pile"] = min(1.0, st["pile"] + 0.004) if ear.beat and s.drive > 0.5 else st["pile"]
    if hit > 0.9:
        st["pile"] = max(0.35, st["pile"] - 0.02)
    size = st["tall"][st["whose"]] * (0.35 + 0.65 * st["pile"])
    deep = size - st["cone"]
    turn = st["whose"] == (0, 3, 1, 2)[ear.beats % 4]
    peak = np.clip(1 - deep / 0.12, 0, 1)
    glint = (0.36 + 0.55 * peak + 0.55 * peak * turn * st["kick"] * s.drive) * (deep > 0) * (1 - 0.45 * big)
    rgb[st["heap"]] *= (deep <= 0)[:, None]
    rgb[st["heap"]] += c["salt"] * (glint * alive)[:, None]

    # --- spray -----------------------------------------------------------------------------------
    for one in st["sprays"]:
        t = one[0]
        drops = np.zeros(len(st["up"]), np.float32)
        for k in range(2):
            top = st["high"][:, k] * (0.55 + 0.45 * one[2])
            half = 0.95 * np.sqrt(top)
            h_now = top * (1 - np.square((t - half) / half))
            drops = np.maximum(drops, (np.abs(st["y0"] - h_now) < 0.085) * (t < 2 * half))
        if one[1] >= 0:
            drops = drops * (st["post"] == one[1])
        rgb[st["up"]] += (c["blush"] * 0.55 + c["salt"] * 0.55) * (drops * big)[:, None]
        one[0] += beats
    st["sprays"] = [one for one in st["sprays"] if one[0] < 3.2]
    rgb *= s.light

    # --- the animal --------------------------------------------------------------------------------
    # Under the pink it's only seen when a note is played, a long body with a thin tail
    behind = (st["swim"] - st["u"]) % 4
    body = np.where(behind < 0.85, 1 - 0.6 * behind, 0) * ((behind * 9 + 0.5 * (st["pan"] % 2)) % 1.0 < 0.72)
    seen = (0.10 * (1 - s.drive) + 0.95 * st["show"]) * (1 - 0.35 * big) * alive * s.hero_light
    rgb[st["floor"]] *= 1 - ((behind < 0.92) * min(1.0, 1.3 * seen))[:, None]
    rgb[st["floor"]] += c["scale"] * (body * seen)[:, None] + c["silver"] * (body * seen * 0.55 * (behind < 0.30))[:, None]
    if big > 0.05:
        if act == 1:  # over the frame and down again, a post or a rail every two beats
            head = (now / 2) % 8
            for i, (idx, along, scale) in enumerate(st["legs"]):
                if (head - i) % 8 > 3.2:
                    continue
                gap = (head - along) % 8
                skin = (gap < 1.5) * scale * (1 - 0.35 * gap)
                fin = (gap > 1.5) & (gap < 1.78)  # and the flukes last
                rgb[idx] += c["scale"] * (skin * big * 0.9)[:, None]
                rgb[idx] += c["silver"] * (((gap < 0.22) * 0.8 + fin * 0.75 + skin * 0.35 * st["show"]) * big)[:, None]
        else:
            lap = int(now // 8)
            tail(rgb, c, st["tails"][lap % 4], now % 8, big, st["slick"], st["show"])
            if act == 2:
                other = {0: 1, 1: 0, 2: 3, 3: 2}[lap % 4]
                tail(rgb, c, st["tails"][other], now % 8, big, st["slick"], st["show"])
