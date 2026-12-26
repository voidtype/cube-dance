"""A hoop strung with sinew, hung in the window while the weather turns.

The hoop is far bigger than the frame's sides, so you only see it where it crosses them: rings of willow brown and
pale thread that glide along the rails as it sways, one bar to the left and one to the right with the two chords.
Every kick lets go a pair of smoke-blue drops at the middle of the roof, every snare a lavender pair, and they run
out to the corners, down the front posts and meet at the bottom, where the bass keeps a puddle. The voice is one gold
bead that climbs and sinks with the tune. Each chorus the hoop turns side-on, down to a single line, and opens again
with the rain turned gold and the net shining. Thunder is a violet bruise at the back.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dreams - 2004 Remaster", "artist": "Fleetwood Mac", "bpm": 120.07, "seconds": 257}
SWATCHES = {"willow": "#b04a12", "thread": "#ffd2b8", "smoke": "#2a6cff", "lavender": "#a45cff", "gold": "#ffac1c",
            "bruise": "#4a10a0"}
CELLS = 400  # steps along a drop's way down


def setup(cube):
    at = Place(cube)
    ax, ay = np.abs(at.x), np.abs(at.y)
    along_z = ~at.post & ~at.corner & (ax > 0.65) & (ay > 0.65)
    front = np.where(along_z, 0.45 * ((at.z + 1) / 2) ** 2, np.where(at.z > 0.6, 1.0, 0.09))
    # A drop's way: 0 in the middle of the roof, 1 at the corner, 3 at the foot of the post, 4 where they meet
    way = np.where(at.post | (ax >= ay), 2 - at.y, np.where(at.y > 0, ax, 4 - ax))
    cell = np.clip(way / 4 * CELLS, 0, CELLS - 1).astype(int) + CELLS * (at.x > 0)
    return {"hero": Hero("voice", 300, 1100), "score": Score(fade=False), "at": at,
            "front": front.astype(np.float32), "cell": cell, "steps": (np.arange(CELLS) + 0.5) / CELLS * 4,
            "back": (np.where(at.z < -0.6, 1.0, along_z * 0.5)).astype(np.float32),
            "drops": [], "sway": 0.0, "lean": 0.0, "push": 0.0, "turn": 9.0, "scene": 0, "gold": 2.0, "aim": 2.0,
            "wash": 0.0, "roll": 0.0, "lit": 0.0, "splash": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = min(dt / s.span, 0.5)
    if f.discontinuity:
        st["drops"].clear()
        st.update(turn=9.0, wash=0.0, lit=0.0, splash=0.0)
    alive = min(1.0, 4 * f.energy)
    chorus = float(np.clip((s.storm - 0.58) / 0.3, 0, 1))
    hold = float(np.clip((s.togo - 0.3) / 8, 0.25, 1)) if chorus <= 0 else 1.0  # the rain holds off before a chorus
    drive = max(s.drive, 0.2)

    # --- the hoop -----------------------------------------------------------------------
    if s.drop or chorus > 0.5 and s.scene != st["scene"]:
        st["turn"] = 0.0
    st["scene"] = s.scene
    st["turn"] += beats
    st["wash"] += (chorus - st["wash"]) * (1 - np.exp(-beats / 0.8))
    side = 1 if ear.beats // 4 % 2 else -1  # two chords, a bar each
    st["push"] += beats * (1.5 * (0.34 * side - st["sway"]) - 0.9 * st["push"])
    st["sway"] += beats * st["push"]
    st["lit"] = 1.0 if ear.beat or ear.kick else st["lit"] * np.exp(-beats / 0.5)
    st["roll"] += beats * (0.02 + 0.04 * chorus)
    open_ = abs(np.cos(np.pi * min(st["turn"], 3.0) / 3.0)) if st["turn"] < 3 else 1.0
    px = (g.x - st["sway"]) / max(open_, 0.12)
    py = g.y + 0.35 * abs(st["sway"]) - 0.05
    r = np.hypot(px, py) - 0.05 * st["lit"] * drive
    way = st["front"] * alive * hold
    rim = np.abs(r - 1.12) < 0.075 + 0.03 * chorus
    net = np.abs(r - 1.33) < 0.045  # a second ring, strung only for the chorus
    spoke = (np.arctan2(py, px) / (2 * np.pi) + st["roll"]) * 8 % 1 < 0.10
    chord = c["smoke"] if side > 0 else c["lavender"]
    rgb += c["willow"] * (rim * way * (0.75 + 0.45 * st["lit"]))[:, None]
    rgb += (c["thread"] * 0.5 + chord * 0.5) * (net * way * (0.5 + 0.5 * st["lit"]) * st["wash"])[:, None]
    strung = (spoke & ~rim) * way * (0.16 + 0.24 * st["lit"] * drive + 0.5 * st["wash"])
    rgb += (c["thread"] + (c["gold"] - c["thread"]) * st["wash"]) * strung[:, None]
    if st["turn"] < 3:  # side-on it's one line, and it shines
        line = np.abs(g.x - st["sway"]) < 0.10 + 0.25 * open_
        rgb += c["thread"] * (line * (np.abs(g.y) > 0.8) * way * (1 - open_) * 1.2)[:, None]

    # --- the rain ----------------------------------------------------------------------
    drops = st["drops"]
    if s.drop:
        drops.clear()  # washed clean
        for k in range(6):
            drops.append([-0.45 * k, 2, 0.30])
    last = drops[-1][0] if drops else 9.0
    back = ear.snap or ear.beat and ear.beats % 2 == 1
    if (back or ear.kick or ear.beat) and hold > 0.45 and last > 0.34:  # never so many that they run together
        drops.append([0.0, int(back), 0.17])
    if back:
        st["splash"] = 1.0
    st["splash"] *= np.exp(-beats / 0.45)
    del drops[:-16]
    table = np.zeros((2 * CELLS, 3), np.float32)
    tones = (c["smoke"], c["lavender"], c["gold"])
    for d in drops:
        d[0] += beats * (0.60 + 0.55 * min(max(d[0], 0), 2.2))  # slow along the thread, fast down the post
        behind = d[0] - st["steps"]
        bead = np.clip((d[2] - np.abs(behind)) * 12, 0, 1)
        tail = np.where(behind > 0, np.exp(-behind / 0.13), 0) * 0.45
        tone = tones[d[1]] + (c["gold"] - tones[d[1]]) * (0.85 * st["wash"] if d[1] else 0.35 * st["wash"])
        ray = tone * np.maximum(bead, tail)[:, None]
        table[:CELLS] += ray
        table[CELLS:] += ray
    st["drops"] = [d for d in drops if d[0] < 4.6]
    wet = table[st["cell"]]
    rgb *= (1 - np.minimum(wet.max(axis=1), 1) * st["front"])[:, None]
    rgb += np.minimum(wet, 1) * (st["front"] * alive * (0.75 + 0.35 * drive) * (0.35 + 0.65 * hold))[:, None]
    # The snare rings the knots, one corner to the next
    knot = g.corner & (g.x * side * (1 if ear.beats % 4 < 2 else -1) > 0)
    rgb += c["lavender"] * (knot * st["splash"] ** 1.5 * way * 0.6 * drive)[:, None]
    # The puddle where the drops meet, as wide as the bass is loud
    ripple = np.abs(g.x) - (0.18 + 0.62 * ear.rumble)
    puddle = (g.y < -0.8) & ((ripple < 0) & (ripple > -0.22) | (np.abs(g.x) < 0.10 + 0.10 * ear.thump))
    rgb += c["smoke"] * (puddle * way * (0.5 + 0.6 * ear.rumble))[:, None]

    # --- thunder, far off -------------------------------------------------------------------
    cloud = 0.5 + 0.5 * np.sin(2.2 * g.x + 1.7 * g.y + 0.8 * st["roll"] * 40)
    rgb += c["bruise"] * (st["back"] * cloud ** 2 * alive * hold * (0.05 + 0.40 * ear.thump * drive))[:, None]

    # --- the gold bead: the voice, always on top ---------------------------------------------
    st["aim"] = 2.85 - 1.9 * h.pitch if h.on else st["aim"]
    st["gold"] += (st["aim"] - st["gold"]) * (1 - np.exp(-beats / 0.35))
    gap = np.abs(st["steps"] - st["gold"])
    size = 0.20 + 0.22 * h.level
    bead = np.clip((size - gap) * 12, 0, 1)
    both = np.concatenate((bead * (1.0 if side < 0 else st["wash"]), bead * (1.0 if side > 0 else st["wash"])))
    glow = both[st["cell"]] * st["front"]
    rgb *= (1 - 0.95 * glow)[:, None]
    rgb *= 1 - 0.18 * h.shine * (1 - chorus)
    rgb += c["gold"] * (glow * alive * (0.30 + 0.95 * h.level))[:, None]
