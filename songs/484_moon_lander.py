"""An old vector arcade game about landing on the moon. Thin grey jagged hills run along the bottom of
the frame and one small white craft with splayed legs comes down a post on short amber puffs, one for
each note of the lead, while its fuel ticks away on the next post. The last of the fuel and
the first beat of the drop come together: the legs touch, the hills jolt, and curtains of silver dust
spread out from the feet and take eight slow beats to fall. After that it bounds between the two
front posts in low gravity, skims over hills that scroll by, and stops to watch a blue Earth come up. Every
kick shakes more dust out of the ground, the bass heaves the hills up, and each snare drops a meteor. From
the second landing on there are two craft, one on each side, passing each other overhead."""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "To The Moon (Original Mix)", "artist": "Bensley", "bpm": 100, "seconds": 274}
SWATCHES = {"hill": "#8d97a6", "craft": "#f4f8ff", "puff": "#ff9a1c", "dust": "#c3cad8", "earth": "#1657ff",
            "land": "#27d6a0"}
KNOBS = {"dust": Knob(1.0, 0, 1.5), "gravity": Knob(1.0, 0.5, 2.0)}
C = 1.15   # the middle of a post
POSTS = np.array([[C, C], [C, -C], [-C, -C], [-C, C]], np.float32)  # x and z, going round


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    rng = cube.rng
    peaks = rng.random(37)
    peaks[::2] *= 0.45  # a low one, then a high one: jagged
    return {"hero": Hero("lead", 330, 800), "score": Score(), "x": x, "y": y, "z": z,
            "around": (np.arctan2(z, x) / (2 * np.pi) % 1.0).astype(np.float32),
            "grain": rng.random(cube.n).astype(np.float32), "peaks": peaks.astype(np.float32),
            "far": [np.hypot(x - a, z - b) for a, b in POSTS], "low": np.flatnonzero(y < 0.4),
            "roof": np.flatnonzero((y > 0.93) & (z > 0.9)), "face": np.flatnonzero(z > 0.93), "side": [np.flatnonzero((np.hypot(x - a, z - b) < 0.30) & (np.abs(y) < 0.85))
                                                       for a, b in POSTS],
            "clock": 0.0, "post": 0, "scroll": 0.0, "tall": 0.0, "jolt": 0.0, "puff": 0.0, "fuel": 1.0,
            "lift": 0.0, "speed": 0.0, "dust": [], "stars": [], "rocks": [], "heave": 0.0, "earth": 0.0, "beat": 0, "was": 0.0}


def bound(q):
    """One leap: up a post, over the top rail and down the next. Gives how far along and how high."""
    up, down = min(q / 0.36, 1), min((1 - q) / 0.36, 1)
    high = 1 - (1 - min(up, down)) ** 2
    over = np.clip((q - 0.36) / 0.28, 0, 1)
    return over * over * (3 - 2 * over), high


def draw(s, c, rgb, at, flame, shine):
    """The craft: a cabin on a wide body on two legs, with the engine burning under it."""
    dy = s["y"] - at[1]
    near = np.flatnonzero(np.abs(dy) < 0.55 + flame)
    dy = dy[near]
    dx, dz = s["x"][near] - at[0], s["z"][near] - at[2]
    w = np.maximum(np.abs(dx), np.abs(dz))
    out = dx * np.sign(at[0]) + dz * np.sign(at[2]) > 0.1  # the outside of the post has the legs, the inside the cabin
    own = w < 0.30
    body = own & (dy > -0.14) & (dy < np.where(out, 0.10, 0.34))
    legs = own & out & (dy < -0.19) & (dy > -0.36)
    rgb[near] *= (~((w < 0.4) & (np.abs(dy) < 0.46)))[:, None]  # dark sky right round it
    rgb[near] += c["craft"] * ((body + 0.7 * legs) * shine)[:, None]
    if flame > 0.03:
        down = (np.where(out, -0.42, -0.20) - dy) / (flame * np.where(out, 0.7, 1.3))
        fire = own & (down > 0) & (down < 1)
        rgb[near] += c["puff"] * (fire * (1.4 - 0.6 * down))[:, None]


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear, y, dt = m.ear, s["y"], f.dt
    if f.discontinuity:
        s["dust"].clear(), s["stars"].clear(), s["rocks"].clear()
        s.update(earth=0.0, fuel=1.0, lift=0.0, speed=0.0, jolt=0.0, clock=0.0)
    beats = dt / m.span
    way = 0 if f.freeze else 1
    alive = min(1.0, 3 * f.energy)
    down = m.storm > 0.45 and m.drops > 0
    two = m.drops >= 2
    s["clock"] += beats * way
    act = (m.scene + (1 if two else 0)) % 4 if down else -1
    if m.drop:
        s["clock"] = 0.0
        s["jolt"], s["fuel"] = 1.6, 1.0
    s["jolt"] *= np.exp(-dt / (0.5 * m.span))
    if ear.beat and m.drive > 0.4:
        s["beat"] += 1
        s["jolt"] = max(s["jolt"], 0.45 if down else 0.15)

    # --- where the craft is ---------------------------------------------------------------
    if h.note:
        s["puff"] = 1.0
        s["speed"] = min(s["speed"] + 0.16, 0.3)
        s["fuel"] = max(0.06, s["fuel"] - 0.02)
        s["stars"] = s["stars"][-6:] + [[0.0, (0.07 + 0.31 * len(s["stars"]) + 0.8 * h.pitch) % 1.0]]
    s["puff"] *= np.exp(-dt / (0.35 * m.span))
    s["speed"] -= (0.10 * s["speed"] + 0.22 * s["lift"]) * beats * 4
    s["lift"] = float(np.clip(s["lift"] + s["speed"] * beats, -0.1, 0.3))
    ground, touch, flame = -0.92, False, 0.16 + 0.55 * s["puff"]
    here, there, over = (0, 3)[s["post"] % 2], (3, 0)[s["post"] % 2], 0.0  # the two posts at the front
    if not down:  # coming down: the deck says how long there is, otherwise take 32 beats
        left = min(m.togo, 32) / 32 if m.togo < 90 else 1 - s["clock"] % 32 / 32
        high = ground + 2.0 * left + s["lift"] * min(1, 4 * left)
        s["fuel"] = min(s["fuel"], 0.08 + 0.92 * left) if left < 0.97 else 1.0
    elif act == 1:  # bounding from post to post, eight beats a leap
        q = s["clock"] * f.knob["gravity"] % 8 / 8
        over, up = bound(q)
        high, flame = ground + 2.07 * up, 0.6 * (q < 0.3) + 0.12
        if q < s["was"] and s["was"] > 0.7:
            s["post"] += 1
            here, there, over, touch = (0, 3)[s["post"] % 2], (3, 0)[s["post"] % 2], 0.0, True
        s["was"] = q
    elif act == 2:  # skimming the hills
        high = 0.15 + 0.35 * np.sin(s["clock"] * np.pi / 8) + 1.4 * s["lift"]
        flame = 0.18 + 0.5 * s["puff"]
    else:
        high, flame = ground, 0.0
        touch = ear.beat
    if m.drop:
        touch = True
    place = POSTS[here] + (POSTS[there] - POSTS[here]) * over
    if ear.beat and m.drive > 0.5 and down and not touch and act != 0:  # kicks shake dust loose wherever the craft is
        s["dust"].append([0.0, (0, 3)[s["beat"] % 2], 0.7])
        s["dust"] = s["dust"][-8:]
    if touch:
        s["jolt"] = max(s["jolt"], 0.9)
        for p in (0, 3) if m.drop or two and act == 1 else ((0, 3)[s["beat"] % 2],) if two else (here,):
            s["dust"].append([0.0, p, 1.25 if m.drop else 1.0 if act == 1 else 0.75])
        s["dust"] = s["dust"][-8:]

    # --- the hills --------------------------------------------------------------------------
    s["tall"] += ((1.0 if act == 2 else 0.0) - s["tall"]) * (1 - np.exp(-beats / 1.5))
    s["scroll"] += beats * way * (0.012 + 0.75 * s["tall"])
    low = s["low"]
    walk = (s["around"][low] * 36 + s["scroll"]) % 36
    k = walk.astype(int)
    part = walk - k
    top = s["peaks"][k] * (1 - part) + s["peaks"][(k + 1) % 36] * part
    s["heave"] += (ear.rumble * m.drive - s["heave"]) * (1 - np.exp(-dt / 0.05))
    top = -1.27 + top * (0.42 + 0.95 * s["tall"] + (0.8 if down else 0.35) * s["heave"]) + 0.30 * s["jolt"] * (0.3 + top)
    gap = top - y[low]
    line = np.abs(gap) < 0.045 + 0.03 * s["jolt"]
    fill = gap > 0
    glow = alive * (0.42 + 0.28 * down + 0.5 * min(1, s["jolt"]))
    rgb[low] += c["hill"] * ((line * glow + fill * (0.05 + 0.05 * m.drive + 0.22 * s["jolt"] * m.drive)))[:, None]

    # --- a blue Earth, coming up between the front posts ---------------------------
    s["earth"] += ((1.0 if act == 3 else 0.0) - s["earth"]) * (1 - np.exp(-beats / (7.0 if act == 3 else 2.0)))
    if s["earth"] > 0.02:
        up = -2.4 + 2.7 * s["earth"]
        dx, dy, dz = s["x"], y - up, s["z"] - C
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        turn = np.sin(3.1 * dx + 0.4 * s["clock"]) + np.sin(4.3 * dy + 1.0) + np.sin(3.7 * dz - 0.3 * s["clock"])
        sea = (r < 1.42) * (0.42 + 0.35 * ear.rumble)
        rgb += np.where((turn > 0.75)[:, None], c["land"], c["earth"]) * sea[:, None]
        rgb += c["craft"] * ((np.abs(r - 1.42) < 0.04) * 0.6)[:, None]

    # --- dust: a ring goes out along the ground and hangs for eight beats ---------------------------
    keep = []
    for one in s["dust"]:
        one[0] += beats * way * f.knob["gravity"]
        t = one[0] / 8
        if t >= 1:
            continue
        keep.append(one)
        r = 0.15 + 3.3 * t ** 0.8
        crown = -1.3 + 7.6 * one[2] * t * (1 - t) + 0.25
        on = np.flatnonzero(np.abs(s["far"][one[1]] - r) < (0.17 + 0.12 * t) * (1 + 0.6 * (one[2] > 1)))
        under = crown - y[on]
        thin = s["grain"][on] > 0.25 + 0.6 * t
        veil = (under > 0) * (thin * np.clip(1 - 0.35 * under, 0.3, 1) + (under < 0.16) * 0.7)
        rgb[on] += c["dust"] * (veil * f.knob["dust"] * alive * (1.05 - 0.6 * t))[:, None]
    s["dust"] = keep
    if m.since < 2 and m.drops:  # the first touch throws up a wall of it round the feet
        first = (s["far"][here][low] < 0.45 + 0.9 * m.since) & (y[low] < -0.7 + 1.0 * m.since)
        blast = np.clip(1.2 - m.since, 0, 1) * np.clip(1.3 - 0.35 * s["far"][here][low], 0, 1)
        rgb[low] += c["puff"] * ((fill | line) * blast)[:, None]  # the last burn lights up the ground
        rgb[low] += c["dust"] * (first * (s["grain"][low] > 0.3) * (1 - m.since / 2))[:, None]

    # --- fuel, ticking away on the next post to the craft -----------------------------------------
    if not down:
        gauge = s["side"][there]
        full = (y[gauge] + 0.85) / 1.7
        ticks = (full * 12 % 1) < 0.55
        last = np.floor(full * 12) == np.floor(s["fuel"] * 12)
        blink = 0.35 + 0.65 * max(ear.thump, s["puff"])
        rgb[gauge] += c["puff"] * (ticks * ((full < s["fuel"]) * 0.5 + last * 0.6 * blink) * alive)[:, None]

    # --- a meteor for every snare: along the front of the top rail and down a post ---------------------------
    if ear.snap and m.drive > 0.5 and down:
        s["rocks"] = s["rocks"][-1:] + [[0.0, 1 if len(s["rocks"]) % 2 == s["beat"] % 2 else -1]]
    for rock in s["rocks"]:
        rock[0] += beats * way * 2.6  # metres in half a beat or so
        if rock[0] > 5.5:
            continue
        front = s["face"]
        fx, fy = s["x"][front] * rock[1], y[front]
        run = np.where(fy > 0.93, fx + 1.35, np.where(fx > 0.9, 2.7 + 0.93 - fy, 99.0))
        back = rock[0] + 0.5 - run
        rgb[front] += c["craft"] * ((back > 0) & (back < 0.28))[:, None] * 1.1
        rgb[front] += c["puff"] * (((back >= 0.28) & (back < 0.95)) * np.clip(1.2 - 0.9 * back, 0, 1))[:, None]
    s["rocks"] = [q for q in s["rocks"] if q[0] <= 5.5]

    rgb *= m.light
    # --- stars on the top rail for each note, then the craft --------------------------------------------
    for star in s["stars"]:
        star[0] += beats
        if star[0] < 2:
            roof = s["roof"]
            spot = np.abs(s["x"][roof] - 2.2 * star[1] + 1.1) < 0.09
            rgb[roof] += c["craft"] * (spot * (1 - star[0] / 2) * (1.0 if not down else 0.8) * m.hero_light)[:, None]
    shine = min(1.0, 3 * f.energy + 0.15) * (0.75 + 0.35 * h.level) * m.hero_light
    draw(s, c, rgb, (place[0], high, place[1]), flame * m.hero_light, shine)
    if two and down:
        draw(s, c, rgb, (-place[0], high, place[1]), flame, shine)
