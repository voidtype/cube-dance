"""Somebody presses every button on the entry panel. Two rows of small brass buttons run up the front post, and
every jab of the song pushes one: its window lights up far away at the back of the frame, butter, mint or
tangerine, and goes dark again when they give up. Snares are cross little voices, flickering in other windows.

The drop is an arm dragged down all the buttons at once. The whole building wakes, the lock buzzes round the
front face, and the face swings open like a door with the hall light spilling over the floor. Later the arm
goes up instead, or two hands do it, and the door opens from the other side, or both halves of it open.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "Richard Grey - Everybody (Original Mix)", "artist": "", "bpm": 126, "seconds": 226}
SWATCHES = {"brass": "#ff9a26", "press": "#fff0c4", "butter": "#ffd23c", "mint": "#3cffae", "tangerine": "#ff5a0a",
            "cross": "#ff2418", "buzz": "#8affd0", "hall": "#ffb84a"}
KNOBS = {"windows": Knob(1.0, 0.2, 1.4), "panel": Knob(1.0, 0.2, 1.4)}
PADS = {"all": Pad("fire", "press"), "buzz": Pad("fire", "buzz")}

ROWS, PITCH = 8, 0.232
BUTTONS = 2 * ROWS
ROUND = 16.0                                   # beats from one arm to the next
HINGE = 1.15


def setup(cube):
    p = Place(cube)
    x, y, z = cube.xyz.T
    rng = cube.rng
    # The panel: the front post, its two sides as two columns
    panel = np.flatnonzero((x > 0.90) & (z > 0.90))
    row = (0.928 - y[panel]) / PITCH           # counted from the top
    column = (x[panel] > z[panel]).astype(int)
    on = (np.abs(y[panel]) < 0.92) & (np.abs(row % 1.0 - 0.5) < 0.30)
    button = np.where(on, np.clip(row.astype(int), 0, ROWS - 1) * 2 + column, BUTTONS)
    # The windows: squares along the edges at the back and the left, with dark wall between
    pane = np.full(cube.n, -1)
    count = 0
    places = []
    for along, fixed, cells in ((x, (z < -0.90) & (y > 0.90), 4), (x, (z < -0.90) & (y < -0.90), 4),
                                (y, (z < -0.90) & (x < -0.90) & (np.abs(y) < 0.9), 3),
                                (y, (z < -0.90) & (x > 0.90) & (np.abs(y) < 0.9), 3),
                                (z, (x < -0.90) & (y > 0.90) & (z > -0.9), 4), (z, (x < -0.90) & (y < -0.90) & (z > -0.9), 4)):
        lit = np.flatnonzero(fixed)
        low, high = along[lit].min(), along[lit].max() + 1e-4
        cell = (along[lit] - low) / (high - low) * cells
        keep = np.abs(cell % 1.0 - 0.5) < 0.34
        pane[lit[keep]] = count + cell[keep].astype(int)
        places += range(count, count + cells)
        count += cells
    glass = np.flatnonzero(pane >= 0)
    front = np.flatnonzero(z > 0.90)
    floor = np.flatnonzero(np.abs(y) > 0.90)
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": p,
            "panel": panel, "button": button, "py": y[panel].copy(),
            "glass": glass, "pane": pane[glass], "count": count, "door": rng.permutation(count),
            "hue": np.arange(count) * 7 % 3, "front": front, "round": (np.arctan2(y[front], x[front]) / (2 * np.pi)) % 1.0,
            "floor": floor, "fx": x[floor].copy(), "fz": z[floor].copy(), "low": (y[floor] < 0) & (y[floor] > -1.1),
            "post": [np.flatnonzero((x * s > 0.90) & (z > 0.90) & (np.abs(y) < 0.93) & (np.abs(x) > 1.2)) for s in (-1, 1)],
            "push": np.zeros(BUTTONS + 1), "awake": np.zeros(count), "level": np.zeros(count), "cross": np.zeros(count),
            "beat": 0.0, "storm": 0.0, "last": 0, "step": 0, "arm": 0.0, "buzzer": 9.0}


def smooth(v):
    v = min(1.0, max(0.0, v))
    return v * v * (3 - 2 * v)


def render(f, rgb):
    st, k, c, a, dt = f.state, f.knob, f.colour, f.audio, f.dt
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, span, rng = s.ear, s.span, f.cube.rng
    alive = min(1.0, 3 * f.energy)
    beats = dt / span
    push, awake, level, cross = st["push"], st["awake"], st["level"], st["cross"]
    if f.discontinuity:
        push[:], awake[:], level[:], cross[:] = 0, 0, 0, 0
        st["storm"], st["buzzer"] = 0.0, 9.0
    st["beat"] += beats
    st["beat"] += 0.15 * ((a.beat - st["beat"] + 0.5) % 1.0 - 0.5)
    arrive = s.drop or f.pad["all"].pressed
    if arrive:
        st["beat"], st["storm"], st["arm"] = 0.0, 1.0, 0.0
        awake[:] = 0
    st["storm"] += ((s.storm > 0.5) - st["storm"]) * (1 - np.exp(-beats / 1.5))
    party = st["storm"] > 0.5 and (s.drops > 0 or s.since > 900 and s.opened > 64) or s.since < 16
    beat = max(0.0, st["beat"])
    b = beat % ROUND
    turn = int(beat // ROUND) + max(0, s.drops - 1)
    way = turn % 3                              # the arm goes down, up, or two hands from the middle
    door = turn % 3                             # hinged on the left, on the right, or in two halves

    # --- pressing ------------------------------------------------------------------------
    push *= np.exp(-beats / 0.55)
    awake -= beats
    cross *= np.exp(-beats / 0.35)

    def press(n, stay):
        push[n] = 1.0
        awake[st["door"][n]] = max(awake[st["door"][n]], stay)

    if h.note and h.level > 0.3:                # one jab, one button, never the same twice
        n = (st["last"] + int(rng.integers(1, BUTTONS))) % BUTTONS
        st["last"] = n
        press(n, 6.0 if party else 2.6)
    elif s.togo < 8 and ear.beat:               # nobody answers: one after another, up the panel
        st["step"] += 1
        press(BUTTONS - 1 - st["step"] % BUTTONS, 1.5)
    if ear.snap:
        cross[st["door"][BUTTONS + int(rng.integers(st["count"] - BUTTONS))]] = 1.0

    sweeping = party and b < 1.25
    hands = []
    if sweeping:
        go = b / 1.1
        hands = [(1.3 - 2.6 * go, 1)] if way == 0 else [(-1.3 + 2.6 * go, -1)] if way == 1 else [(1.35 * go, -1), (-1.35 * go, 1)]
        middle = 0.928 - (np.arange(BUTTONS) // 2 + 0.5) * PITCH
        for at, sense in hands:
            for n in np.flatnonzero(np.abs(middle - at) < 0.16):
                press(n, 10.0)
        awake[st["door"][BUTTONS:][: int(np.clip(b * 8, 0, st["count"] - BUTTONS))]] = 9.0

    # --- the windows -----------------------------------------------------------------------
    level += (np.clip(awake * 4, 0, 1) - level) * (1 - np.exp(-beats / 0.06))
    tones = np.stack((c["butter"], c["mint"], c["tangerine"]))[st["hue"]]
    bounce = 0.60 + (0.35 * ear.thump if party else 0.0)
    lamps = tones * (level * bounce * (1 - 0.8 * cross))[:, None] + c["cross"] * (cross * 0.75)[:, None]
    rgb[st["glass"]] += lamps[st["pane"]].astype(np.float32) * (k["windows"] * alive)

    # --- the lock and the door --------------------------------------------------------------
    st["buzzer"] = 0.0 if f.pad["buzz"].pressed else st["buzzer"] + beats
    buzzing = party and 1.1 < b < 2.6 or st["buzzer"] < 1.5
    if buzzing:                                 # a fine comb racing round the face, so it buzzes without flashing
        since = min(b - 1.1 if party else 9.0, st["buzzer"])
        comb = ((st["round"] * 44 - 5 * beat) % 1.0 < 0.5) * np.clip(1.5 - since, 0, 1) ** 0.5
        rgb[st["front"]] += c["buzz"] * (comb * 1.0 * alive)[:, None]
    if party and b > 2.3:
        wide = smooth((b - 2.3) / 1.5) * (1 - smooth((b - 13.2) / 1.6))
        angle = 0.80 * wide
        spill = np.zeros(len(st["floor"]), np.float32)
        leaf = np.zeros(len(st["floor"]), np.float32)
        for side in ((-1,), (1,), (-1, 1))[door]:
            out = HINGE + side * -st["fx"]      # metres from this hinge, across the face
            back = HINGE - st["fz"]
            size = 2.5 if door < 2 else 1.25
            off = np.abs(out * np.sin(angle) - back * np.cos(angle))
            leaf = np.maximum(leaf, np.clip(1.5 - off / 0.09, 0, 1) * (np.hypot(out, back) < size * 1.25))
            spill = np.maximum(spill, (np.arctan2(back, np.maximum(out, 0.02)) < angle) * (out < size + 0.2))
            hinge = st["post"][0 if side < 0 else 1]
            if side < 0:
                rgb[hinge] += c["hall"] * (0.55 * wide * alive)
        pulse = 0.34 + 0.36 * ear.thump
        rgb[st["floor"]] += c["hall"] * (spill * st["low"] * pulse * wide * alive)[:, None]
        rgb[st["floor"]] += c["press"] * (leaf * min(1.0, 3 * wide) * 0.95 * alive)[:, None]

    rgb *= s.light

    # --- the panel, always on top -------------------------------------------------------------
    panel = st["panel"]
    down = push[st["button"]]
    brass = (st["button"] < BUTTONS) * (0.20 + 0.10 * ear.thump * s.drive)
    rgb[panel] *= (1 - 0.85 * (st["button"] < BUTTONS))[:, None]
    rgb[panel] += c["brass"] * (brass * (1 - down) * k["panel"] * alive * s.hero_light)[:, None]
    rgb[panel] += (c["brass"] + (c["press"] - c["brass"]) * down[:, None]) * (np.minimum(1, down * 1.4) * 1.1 * k["panel"] * alive * s.hero_light)[:, None]
    for at, sense in hands:                     # the arm: a blunt hand with the sleeve behind it
        behind = (st["py"] - at) * sense
        sleeve = np.clip((behind + 0.12) / 0.03, 0, 1) * np.clip((0.85 - behind) / 0.3, 0, 1)
        hand = sleeve * (behind < 0.16)
        rgb[panel] += c["tangerine"] * (sleeve * 0.8 * alive)[:, None] + c["press"] * (hand * 1.0 * alive)[:, None]
    f.light("all", c["press"], 0.3 + 0.7 * float(push[:BUTTONS].max()))
