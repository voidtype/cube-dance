"""A medal ceremony. Three plain steps stand on the floor in pewter, buttercup and copper, empty, and every
sung note drops a medal on one of them. As the choir opens, three cloths of light climb the posts at three
speeds and unroll along the top. The build is a lump in the throat: one swollen, trembling blush-pink ball in
the winner's post. Then the anthem goes feral: the steps pump past each other on every beat, first is last
and last is first, they swap places, hang from the ceiling and race to a dead heat. In every second drop a
fourth step nobody invited turns up in ultramarine. Nobody knows who won."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Fine Day Anthem (Extended Mix)", "artist": "Skrillex & Boys Noize", "bpm": 138, "seconds": 262}
SWATCHES = {"butter": "#ffc000", "pewter": "#8aa8d8", "stranger": "#1a2cff", "copper": "#ff3c08",
            "medal": "#fff6d8", "blush": "#ff3f6c"}
FIRST = np.array([0.52, 0.36, 0.0, 0.22])  # butter, pewter, nobody, copper: going round the posts
# Who stands where on each beat: no step ever keeps its place
ORDER = np.array([[2, 0, 1, 1], [0, 1, 2, 2], [1, 2, 0, 0], [2, 1, 0, 1], [0, 2, 1, 2], [1, 0, 2, 0], [2, 0, 1, 1], [0, 2, 0, 2]])
RUNGS = np.array([0.18, 0.50, 0.86])
PACE = np.array([24.0, 15.0, 1e9, 38.0])  # beats each cloth takes to reach the top


def setup(cube):
    at = Place(cube)
    flat = np.minimum(np.abs(np.abs(at.x) - 1), np.abs(np.abs(at.z) - 1))
    side = 1 - np.maximum(np.minimum(np.abs(at.x), np.abs(at.z)), 0)  # 0 at a post, 1 halfway along a rail
    top = (at.up > 0.90)
    # How far each light is along a cloth: up the post, then out along the top rails
    cloth = np.where(at.up > 0.90, 1.0 + side * 0.5, at.up).astype(np.float32)
    winner = np.maximum(1 - at.x, 1 - at.z) / 2  # along the top from the winner's corner
    return {"hero": Hero("voice", 280, 1000), "score": Score(), "at": at, "side": side.astype(np.float32),
            "cloth": cloth, "flat": flat, "top": top, "rail_top": top & ~at.post, "low": at.up < 0.10,
            "winner": winner.astype(np.float32), "tone": None,
            "high": np.zeros(4), "speed": np.zeros(4), "roll": np.zeros(4), "turn": 0.0, "turn_to": 0,
            "medals": [], "thump": 0.0, "hit": np.zeros(4), "lump": 0.0, "shake": 0.0, "count": 0, "line": 0.0,
            "drift": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if st["tone"] is None:
        st["tone"] = np.stack([c["butter"], c["pewter"], c["stranger"], c["copper"]]).astype(np.float32)
    if f.discontinuity:
        st["medals"].clear()
        st["roll"][:], st["lump"] = 0, 0.0
    alive = min(1.0, 0.2 + 3 * f.energy)
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.30)
    st["hit"] *= np.exp(-beats / 0.45)
    calm = s.drive < 0.45
    raging = s.storm > 0.6
    scene = (s.scene + (2 if s.drops % 2 == 0 else 0)) % 4 if raging else -1
    fourth = raging and s.drops % 2 == 0 and s.drops > 0

    # --- who is standing where
    if ear.beat:
        st["count"] += 1
        st["hit"][(1, 0, 3, 0)[st["count"] % 4]] = 1.0
        if scene == 1 and ear.beats % 2 == 0:
            st["turn_to"] += 1
    if s.drop:
        st["hit"][:] = 1.0
    if raging:
        goal = RUNGS[ORDER[ear.beats % 8]].copy()
        if scene == 3:  # neck and neck, up a notch a beat, and down in a heap
            goal[:] = 0.14 + 0.12 * (ear.beats % 8) + 0.03 * np.sin(np.pi * ear.beats + np.arange(4) * 2.1)
        goal[2] = goal[2] if fourth else 0.0
        stiff, loose = 16.0, 4.6
    else:
        shown = 1.0 if s.drops or calm else None
        up = np.array([s.opened >= 16, True, False, s.opened >= 32], float) if shown is None else 1.0
        goal = FIRST * up * (0.55 if calm else 1.0)
        stiff, loose = 5.0, 4.0
    step = min(beats, 0.12)
    for _ in range(2):  # a spring, so they overshoot
        st["speed"] += (stiff**2 * (goal - st["high"]) - 2 * loose * st["speed"]) * step / 2
        st["high"] = np.clip(st["high"] + st["speed"] * step / 2, 0, 1.0)
    if scene != 1 and not raging:
        st["turn_to"] = 4 * round(st["turn_to"] / 4)
    st["turn"] += (st["turn_to"] - st["turn"]) * (1 - np.exp(-beats / 0.16))

    # --- the steps
    place = (at.around * 4 - st["turn"]) % 4
    who = np.minimum(place.astype(int), 3)
    wall = np.abs(place - who - 0.5) < 0.46  # a dark gap between neighbours
    high = st["high"][who].astype(np.float32)
    up = at.up
    hang = scene == 2
    if hang:  # two of them from the ceiling, two from the floor, and they trade
        over = (who + ear.beats // 4) % 2 == 0
        up = np.where(over, 1 - up, up)
    body = (up < high) * wall * (high > 0.03)
    tread = body * (up > high - 0.085)
    hit = st["hit"][who]
    fill = (0.07 + 0.10 * hit) if not raging else (0.68 + 0.35 * st["thump"])
    base = st["low"] & ~at.post
    glow = body * np.where(base, fill * 0.20, fill) + tread * ~base * ((0.45 + 0.5 * hit) if not raging else 0.55)
    glow = glow * alive * (0.75 if calm else 1.0)
    # the front edge of each empty step on the floor
    if not raging:
        glow = glow + base * wall * (high > 0.03) * (0.10 + 0.55 * hit * (s.drive > 0.4)) * (st["side"] < 0.72) * alive

    # --- cloths, unrolling from the floor to the top and out along it
    near = not raging and s.togo < 16
    st["drift"] += beats
    if not raging and not near and (calm or s.opened >= 40):
        st["roll"] = np.minimum(1.5, st["roll"] + beats / PACE)
    else:
        st["roll"] = np.maximum(0.0, st["roll"] - beats / (6.0 if near else 0.7))
    if st["roll"].max() > 0.01:
        long = st["roll"][who].astype(np.float32)
        d = st["cloth"]
        there = (d < long) * (wall | st["top"])
        folds = 0.16 + 0.34 * (np.sin(17 * d - 0.9 * st["drift"] + 2 * who) > 0.15)
        hem = there * (d > long - 0.07)
        glow = np.maximum(glow, (there * folds + hem * 0.7) * alive * (d > high))
    rgb += st["tone"][who] * glow[:, None]

    # The choir itself: a white line that opens along the top from the winner's corner
    st["line"] += ((h.level if h.on else 0.0) - st["line"]) * (1 - np.exp(-beats / 0.25))
    quiet = 1 - 0.35 * h.shine
    rgb *= quiet * s.light
    reach = st["line"] * (0.45 if raging else 0.8)
    if reach > 0.03:
        sung = st["rail_top"] * (st["winner"] < reach) * (at.x + at.z > -0.05)
        rgb += c["medal"] * (sung * (0.75 if not raging else 0.9) * alive * s.hero_light)[:, None]

    # --- a lump in the throat
    grow = np.clip(1 - s.togo / 16, 0, 1) ** 0.6 if near else 0.0
    st["lump"] += (grow - st["lump"]) * (1 - np.exp(-beats / (0.8 if grow > st["lump"] else 0.12)))
    if st["lump"] > 0.02:
        big = st["lump"]
        st["shake"] += beats * (1 + 5 * big)
        y = 0.42 + 0.22 * big + 0.018 * big * np.sin(9 * st["shake"])
        size = 0.05 + 0.19 * big * (0.88 + 0.12 * np.sin(2 * np.pi * st["shake"] / 2))
        off = np.abs(at.up - y) / size
        throat = at.post & (at.x > 0) & (at.z > 0)
        rgb += c["blush"] * (throat * np.clip(3 - 3 * off, 0, 1) * (0.55 + 0.45 * big) * s.hero_light)[:, None]

    # --- a medal for every sung note: low notes to copper, high ones to the winner
    if h.note:
        rank = (3, 1, 0)[int(np.clip(h.pitch * 3, 0, 2))]
        if st["high"][rank] < 0.03:
            rank = 1
        st["medals"] = st["medals"][-3:] + [[0.0, rank]]
    for one in st["medals"]:
        one[0] += beats
        left = np.exp(-one[0] / (0.5 if raging else 0.9))
        if left < 0.05:
            continue
        hop = 0.30 * max(0.0, 1 - one[0] / 0.35) + 0.07 * abs(np.sin(np.pi * one[0] / 0.4)) * np.exp(-one[0] / 0.4)
        disc = at.post * (who == one[1]) * (np.abs(up - high - 0.05 - hop) < 0.062)
        rgb += c["medal"] * (disc * min(1.0, 1.25 * left) * alive * s.hero_light)[:, None]
