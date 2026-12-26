"""Barricading the front door so tomorrow can't get in. The front is a door with a hairline of raw grey morning
round it, and the party piles hot pink furniture against it: a fridge, a sofa, a table, a wardrobe, one more
shoved over from the back on each clap. Every kick is tomorrow's shoulder: grey light bursts in and the heap
jumps a hand's width. Before the drop tomorrow is winning and the heap slides away; at the drop it all slams
home and everybody leans on one side after another until the grey line there is squashed out."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "All This Love (Tonite Only's Fuck Tomorrow Remix)", "artist": "The Similou", "bpm": 128.0, "seconds": 165}
SWATCHES = {"pink": "#ff1f8a", "berry": "#a80a78", "blush": "#ff6aa8", "hot": "#ffd0e4", "morning": "#aab6c2"}

# left, right, bottom, top in metres, as seen from the crowd
HEAP = np.array([(-1.5, -0.80, -1.5, 0.22),    # fridge
                 (-0.68, 0.52, -1.5, -0.85),   # sofa
                 (0.66, 1.5, -1.5, -0.36),     # table
                 (0.80, 1.5, -0.24, 0.86),     # wardrobe
                 (-0.62, 0.10, 0.85, 1.5),     # shelf
                 (-1.5, -0.80, 0.36, 0.86),    # crate
                 (0.24, 1.5, 0.98, 1.5),       # speaker
                 (-1.5, -0.76, 0.98, 1.5)],    # hat box
                np.float32)
PAINT = ("pink", "blush", "berry", "pink", "berry", "blush", "pink", "berry")
DEEP = 0.42  # half the depth of a piece
SIDES = np.array([(0, 1), (0, -1), (-1, 0), (1, 0)], np.float32)  # top, floor, left, right
ROUNDS = ((2, 3, 0, 1), (0, 1, 0, 1), (0, 3, 1, 2), (2, 3, 2, 3))


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T
    front = z > 0.93
    parts = []  # only the lights each piece can ever reach, however far it's shoved
    for left, right, low, high in HEAP:
        idx = np.flatnonzero((x > left - 0.35) & (x < right + 0.35) & (y > low - 0.35) & (y < high + 0.35))
        parts.append((idx, x[idx], y[idx], z[idx]))
    rim = np.flatnonzero((z > 1.2) & (np.maximum(np.abs(x), np.abs(y)) > 0.93))
    side = [front & (y > 0.93), front & (y < -0.93), front & (x < -0.93), front & (x > 0.93)]
    return {"hero": Hero("stab", 300, 2200), "score": Score(), "parts": parts, "rim": rim, "z": z, "front": front,
            "far": np.maximum(np.abs(x), np.abs(y))[rim], "side": [np.flatnonzero(m) for m in side],
            "edge": [m[rim] for m in side], "cover": np.zeros(cube.n, np.float32),
            "here": np.array([1, 1, 0, 0, 0, 0, 0, 0], bool), "pos": np.array([1.0, 1, 0, 0, 0, 0, 0, 0]),
            "hot": np.zeros(8), "turn": 0, "push": 0.0, "lean": np.zeros(2), "press": np.zeros(4),
            "hop": 0.0, "claps": 0, "quiet": 0.0, "last": 0, "who": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    here, pos, hot = st["here"], st["pos"], st["hot"]
    if f.discontinuity:
        here[:] = np.arange(8) < 2
        pos[:] = here
        st["claps"], st["last"] = 0, 0
        st["press"][:] = hot[:] = 0
    party = s.storm > 0.6
    losing = s.togo < 8 and not party
    alive = float(np.clip(f.energy * 4, 0.4, 1))

    # How much furniture is against the door
    st["quiet"] += beats
    clap = bool(ear.snap and st["quiet"] > 1.4 or ear.beat and ear.beats % 2 == 1 and st["quiet"] > 1.8)
    if clap:
        st["quiet"] = 0.0
        st["claps"] += 1
    if s.drop:
        here[:] = True
        st["claps"] = 0
        np.maximum(pos, 0.85, out=pos)  # it slams home on the beat
    elif losing:  # tomorrow is winning
        here[:] = np.arange(8) < s.togo - 3
    elif party:
        if clap and s.since > 7 and st["claps"] % 2 == 0:  # two at a time are fetched and shoved back
            st["who"] = (st["who"] + 3) % 8
            here[:] = True
            here[[st["who"], (st["who"] + 4) % 8]] = False
    elif clap:
        most = 6 if s.drive > 0.5 or not s.drops else 4
        if here.sum() < most:
            here[np.flatnonzero(~here)[0]] = True
        else:  # swap: the oldest goes back for a run-up
            here[:] = np.roll(here, 1)
    pos += (here - pos) * (1 - np.exp(-beats / np.where(here, 0.22, 0.7)))

    # Tomorrow's shoulder, and the crowd leaning on one side after another
    if ear.kick or ear.beat:
        st["push"] = 1.0
    st["push"] *= np.exp(-beats / 0.33)
    st["press"] *= np.exp(-beats / 0.55)
    if ear.beat and party:
        order = ROUNDS[(s.scene + max(s.drops - 1, 0)) % 4]
        st["last"] = order[ear.beats % 4]
        st["press"][st["last"]] = 1.0
        st["hop"] = 1.0
    st["hop"] *= np.exp(-beats / 0.4)
    st["lean"] += (SIDES[st["last"]] * 0.17 * party - st["lean"]) * (1 - np.exp(-beats / 0.14))
    push = st["push"] * (0.55 if party else 1.0)

    # The hero hits one piece after another
    hot *= np.exp(-beats / 0.6)
    if h.note:
        there = np.flatnonzero(here)
        if len(there):
            st["turn"] += 1
            hot[there[st["turn"] * 3 % len(there)]] = 1.0

    cover = st["cover"]  # where furniture stands right up against the door
    cover[:] = 0
    ram = party and s.scene % 4 == 2  # half the heap takes a run-up while the other half holds
    for i, (left, right, low, high) in enumerate(HEAP):
        if pos[i] < 0.03:
            continue
        idx, x, y, z = st["parts"][i]
        side, up = st["lean"]
        hop = 0.10 * st["hop"] * (1 if (i + ear.beats) % 2 else -1) if party else 0.05 * push
        mid = -1.9 + 2.85 * pos[i] - (0.32 * push if not party else 0.10 * push)
        if ram and (i + ear.beats // 2) % 2:
            mid -= 0.75
        gx = np.maximum(left + side - x, x - right - side)
        gy = np.maximum(low + up + hop - y, y - high - up - hop)
        gap = np.maximum(np.maximum(gx, gy), np.abs(z - mid) - DEEP)
        body = np.clip(-gap / 0.03, 0, 1)
        shell = body * (gap > -0.10)  # lighter along its sides, so each reads as a solid
        glow = 0.95 * hot[i] * s.hero_light
        light = (0.50 + 0.18 * ear.rumble + 0.22 * s.storm) * alive * (1 - 0.8 * glow)
        tint = c[PAINT[i]] * light + c["hot"] * glow
        rgb[idx] += body[:, None] * tint + shell[:, None] * (c["blush"] * (0.18 * alive))
        cover[idx] = np.maximum(cover[idx], body)

    # Where they lean, the whole side is one solid bar of pink
    for k in range(4):
        press = st["press"][k]
        if press > 0.03:
            on = st["side"][k]
            rgb[on] = rgb[on] * (1 - 0.6 * press) + c["pink"] * (0.95 * press)

    # The morning: a hairline all round the door that widens with each shove, but not where it's squashed
    rim, z = st["rim"], st["z"]
    line = np.clip((st["far"] - 1.262 + 0.24 * push * (0.5 + 0.5 * ear.rumble)) / 0.02, 0, 1)
    line *= 1 - 0.92 * cover[rim]
    for k in range(4):
        if st["press"][k] > 0.03:
            line *= 1 - st["edge"][k] * min(1.0, 1.6 * st["press"][k])
    grey = (0.42 + 0.5 * push) * alive * (1 - 0.35 * s.storm)
    rgb[rim] = rgb[rim] * (1 - 0.9 * line)[:, None] + c["morning"] * (line * grey)[:, None]
    # and its light crawls in along the floor and ceiling behind the heap when the party is losing
    reach = 0.95 - 1.3 * push * (1 - s.storm)
    if reach < 0.93:
        crawl = (z > reach) & ~st["front"]
        rgb += c["morning"] * (crawl * 0.28 * push * (1 - s.storm) * alive)[:, None]

    rgb *= s.light * (1 - 0.45 * losing)
