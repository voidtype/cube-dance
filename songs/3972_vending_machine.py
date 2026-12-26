"""A vending machine that has taken his money. Four shelves of fat bright packets, tangerine, turquoise and
cherry, sit across the front: the top rail, two short ones on the posts, and the floor. One shelf's silver coil
turns, turns and stops, and a big packet is left hanging by a corner on a front post. Every kick he thumps the
machine: the rows shiver and the packet swings, and won't let go. The horns and voices make packets light up.

Every 64 beats he's had enough. The shelves go dark one by one until only the packet hangs there, then he tips
the machine: everything leans over and rocks, all the coils spin at once, and the lot comes tumbling down the
posts and piles up from the floor with gold coins skipping through it. Next time he tips it the other way.
"""
import numpy as np

from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Give It Up", "artist": "KC", "bpm": 125.05, "seconds": 318}
SWATCHES = {"tangerine": "#ff6a00", "turquoise": "#00cfc0", "cherry": "#ff0f45", "coil": "#a8c4e8", "coin": "#ffc21a"}
ROUND, TIP = 64.0, 20.0  # beats from one tipping to the next, and how long the avalanche lasts
CELL = 0.45


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    front, back = z > 0.93, z < -0.93
    # Along the shelves, carrying on round the corners
    u = np.where(front, x, np.where(back, 5.4 - x, np.where(x > 0, 2.7 - z, z - 2.7)))
    row = np.clip(((y + 1.35) / 0.675).astype(int), 0, 3)
    shelf = np.where(row == 0, y < -0.95, np.where(row == 3, y > 0.95, np.abs(np.abs(y) - 0.38) < 0.27))
    return {"x": x, "y": y, "u": u, "row": row, "shelf": shelf, "front": front,
            "bright": np.where(front, 1.0, 0.42).astype(np.float32), "post": (np.abs(x) > 0.93) & (np.abs(z) > 0.93),
            "lane": (x > 0) * 2 + (z > 0) * 1,
            "hero": Hero("stab", 350, 2000), "score": Score(fade=False),
            "pos": TIP, "slide": np.zeros(4), "goal": np.zeros(4), "hot_at": np.zeros(4), "hot": np.zeros(4), "next": 0,
            "swing": 0.4, "speed": 0.0, "shake": 0.0, "side": 1, "clock": 0.0, "coil": 0.0, "fall": 0.0, "lean": 0.0, "tips": 0}


def render(f, rgb):
    st, c, x, y = f.state, f.colour, f.state["x"], f.state["y"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(pos=TIP, lean=0.0, shake=0.0, swing=0.4, speed=0.0)
    alive = min(1.0, 6 * f.energy)
    playing = s.drive > 0.35
    paint = np.stack((c["tangerine"], c["turquoise"], c["cherry"]))
    st["clock"] += beats
    before = st["pos"]
    st["pos"] += beats if playing or before < TIP else 0.0
    if ear.beat:  # keep the count on the beat that's heard
        st["pos"] += 0.4 * (round(st["pos"]) - st["pos"])
    tipped = st["pos"] >= ROUND or s.drop and st["pos"] > TIP + 8
    if tipped:
        st["pos"], st["side"], st["fall"] = 0.0, -st["side"], 0.0
        st["tips"] += 1
    pos, row, front = st["pos"], st["row"], st["front"]
    beat = int(pos)
    stepped = beat != int(before)

    # --- the thump ------------------------------------------------------------------------------------
    if ear.kick:
        st["shake"] = 1.0
        st["speed"] += 2.6 * (1 if st["speed"] >= 0 else -1)
    st["shake"] *= float(np.exp(-beats / 0.22))
    st["speed"] += beats * (-9.0 * st["swing"] - 1.1 * st["speed"])
    st["swing"] = float(np.clip(st["swing"] + beats * st["speed"], -1.0, 1.0))
    shiver = 0.13 * st["shake"] * np.sin(2 * np.pi * 2.5 * st["clock"])

    # --- horns and voices ask for a packet -----------------------------------------------------------------
    if h.note:
        r = (3, 1, 0, 2)[st["next"] % 4]
        st["hot"][r] = 1.0
        st["hot_at"][r] = ((st["next"] * 5) % 6 - 2.5) * CELL if r in (0, 3) else 1.12 * (-1) ** (st["next"] // 4)
        st["next"] += 1
    st["hot"] *= float(np.exp(-beats / 0.5))

    if pos < TIP:
        avalanche(f, rgb, st, c, paint, pos, beats, alive, ear)
        return

    # --- the shelves ------------------------------------------------------------------------------------------
    part = pos - TIP
    chosen = (3, 0, 1, 2, 3, 0)[int(part // 8) % 6]
    turning = part % 8 < 3 and part < 40
    if stepped:
        if part < 16:  # the coil turns, turns, and stops
            if beat % 8 in (4, 5, 6):
                st["goal"][chosen] += 1
        elif part < 32:  # the shelves shuffle against each other
            st["goal"] += np.array([1, -1, 1, -1]) * (1 if beat % 8 < 4 else -1)
        elif beat % 2 == 0:  # and jump two at a time, top and bottom in turn
            st["goal"] += 2 * np.array([1, 0, 0, -1] if beat % 4 else [0, 1, -1, 0])
    st["slide"] += (st["goal"] - st["slide"]) * (1 - float(np.exp(-beats / 0.16)))
    along = st["u"] / CELL - st["slide"][row] + shiver / CELL * np.where(row % 2, 1, -1)
    which = np.floor(along)
    packet = st["shelf"] & (np.abs(along - which - 0.5) < 0.38)
    kind = ((which + 2 * row) % 3).astype(int)
    stocked = np.array([1.0, 1.0, 1.0, 1.0])
    if part < 4:  # filled up again from the floor
        stocked = np.clip(part * 1.5 - np.arange(4), 0, 1)
    left = ROUND - pos
    if left < 6:  # they go out one by one
        stocked = np.clip(left - 1.6 - np.arange(4), 0, 1)
    hot = st["hot"][row] * (np.abs(x - st["hot_at"][row]) < 0.27) * front
    level = (0.44 + 0.26 * st["shake"] + 0.10 * h.level) * st["bright"] + 0.65 * hot
    if not playing:
        level = level * 0.55
    level = packet * level * stocked[row]
    rgb += paint[kind] * (level * alive)[:, None]
    rgb += (packet * hot * hot * stocked[row] * 0.22 * alive)[:, None]

    if turning and left > 6:
        st["coil"] += beats * 1.6
        wire = st["shelf"] & (row == chosen) & front
        rgb *= (1 - wire)[:, None]
        wound = (st["u"] / 0.36 + y / 0.55 - st["coil"]) % 1 < 0.42
        rgb += c["coil"] * (wire * wound * alive * 0.85)[:, None]

    # --- the packet that won't let go -----------------------------------------------------------------------------
    turn = 0.55 * st["swing"] + 0.35
    px, py = 0.98 * st["side"], 0.86  # the corner it hangs by
    dx, dy = (x - px) * st["side"], y - py
    a = np.cos(turn) * dx + np.sin(turn) * dy
    b = -np.sin(turn) * dx + np.cos(turn) * dy
    size = 0.78 + (0.25 * (1 - left / 6) if left < 6 else 0)
    held = front & (np.abs(a) < 0.40) & (b < 0.1) & (b > -size)
    rim = held & ((np.abs(a) > 0.27) | (b < 0.13 - size))
    rgb *= (1 - held)[:, None]
    rgb += paint[(st["tips"] + 2) % 3] * (held * alive * (0.62 + 0.4 * st["shake"]))[:, None]
    rgb += c["coin"] * (rim * alive * 0.35)[:, None]


def avalanche(f, rgb, st, c, paint, pos, beats, alive, ear):
    x, y = st["x"], st["y"]
    # Over it goes in one beat, rocks every two, and is let down again at the end
    rock = 0.50 + 0.20 * np.cos(np.pi * pos)
    goal = st["side"] * rock * (1.0 if pos < TIP - 3 else 0.0)
    st["lean"] += (goal - st["lean"]) * (1 - float(np.exp(-beats / 0.22)))
    st["fall"] += beats * (1.5 + 0.8 * ear.thump)
    co, si = np.cos(st["lean"]), np.sin(st["lean"])
    a, b = co * x + si * y, -si * x + co * y
    glow = np.where(st["front"], 1.0, 0.55) * alive
    fading = float(np.clip((TIP - pos) / 3, 0, 1))

    # The shelves, leaning, each running the opposite way as its coil spins
    row = np.floor((b + 1.9) / 0.62).astype(int)
    run = a / CELL + st["fall"] * np.where(row % 2, 1.6, -1.6)
    which = np.floor(run)
    packet = (np.abs(run - which - 0.5) < 0.36) & ((b + 1.9) / 0.62 - row < 0.78) & ~st["post"]
    rgb += paint[((which + 2 * row) % 3).astype(int)] * (packet * glow * fading * (0.72 + 0.28 * ear.thump))[:, None]

    # Down the posts
    lane = st["lane"]
    drop = y / 0.62 + st["fall"] * 1.25 + 0.37 * lane + 0.25 * st["side"] * x
    which = np.floor(drop)
    packet = st["post"] & (np.abs(drop - which - 0.5) < 0.36)
    rgb += paint[((which + lane) % 3).astype(int)] * (packet * glow * fading)[:, None]
    coin = st["post"] & ((y / 0.9 + st["fall"] * 2.1 + 0.5 * lane) % 1 < 0.13)
    rgb *= (1 - coin)[:, None]
    rgb += c["coin"] * (coin * glow * 1.2 * fading)[:, None]

    # And the heap, deepest on the side it's tipped to
    deep = -1.35 + 1.15 * min(1.0, pos / 14) * (0.75 + 0.35 * st["side"] * x / 1.35) + 0.10 * ear.thump
    deep = np.where(fading < 1, -1.35 + (deep + 1.35) * fading, deep)
    tile = np.floor(st["u"] / 0.36 + 0.5 * (np.floor(y / 0.24) % 2)) + 2 * np.floor(y / 0.24)
    gap = ((st["u"] / 0.36 + 0.5 * (np.floor(y / 0.24) % 2)) % 1 > 0.14) & (y / 0.24 % 1 > 0.12)
    heap = y < deep
    rgb *= (1 - heap)[:, None]
    rgb += paint[(tile % 3).astype(int)] * (heap * gap * glow * (0.62 + 0.38 * ear.thump))[:, None]
