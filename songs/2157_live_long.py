"""Live long and prosper. The front of the cube has exactly four upright lines, and they are the four fingers of a
science officer's hand: cool blue, two and two, giving nothing away. Each kick straightens the next finger to its full height, then it sinks,
the bass warms a gold root in the middle of the floor rail, and the tune raises an eyebrow: a short stroke on the top
rail that jumps up at its outer end with every note.

In a breakdown the hand closes to a narrow sliver in the middle and breathes. At the drop gold flashes at the root and
the hand parts in a perfect V: a black wedge with hard blue sides, every finger split from its neighbour by a dark
line, light running out from the root on every kick. Every eight beats the hand closes and parts again, calmly.
The second drop is answered by a second hand, in gold, hanging upside down from the top rail.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "1379275_Mr__Spock_Original_Mix", "artist": "", "bpm": 123.99, "seconds": 341}
SWATCHES = {"officer": "#1470ff", "deep": "#0a2cc8", "ice": "#a8e4ff", "gold": "#ffb21a"}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    face = (np.abs(z) > 1.15).astype(np.float32)  # the lights that face the crowd, and their twins behind
    line = np.digitize(x, (-1.15, 0, 1.15))  # the four uprights, left to right
    up = np.degrees(np.arctan2(np.abs(x), y + 1.9)).astype(np.float32)  # angle out from the root
    down = np.degrees(np.arctan2(np.abs(x), 1.9 - y)).astype(np.float32)
    return {
        "hero": Hero("lead", 320, 760), "score": Score(), "at": Place(cube),
        "x": x, "y": y, "face": face, "line": line, "up": up, "down": down,
        "tall": face * (np.abs(x) > 0.95), "far": np.hypot(x, y + 1.9).astype(np.float32),
        "top": face * (y > 0.9), "floor": face * (y < -0.9), "step": 0, "stroke": 9.0, "brow": 0.0,
        "high": np.full(4, -1.0), "part": 0.0, "flash": 0.0, "v": 0.0, "breath": 0.0,
    }


def hand(angle, part, split):
    """A hand seen as a sector: closed it is a sliver round the middle, parted it is everything outside a V."""
    inner, outer = 12.0 * part, 13.0 + 63.0 * part
    lit = np.clip((angle - inner) / 1.2 + 0.5, 0, 1) * np.clip((outer - angle) / 1.2 + 0.5, 0, 1)
    middle = inner + (outer - inner) * 0.40
    return lit * np.clip((np.abs(angle - middle) - split) / 0.8, 0, 1), angle < middle


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(stroke=9.0, brow=0.0, part=0.0, flash=0.0, v=0.0)
    alive = min(1.0, 3 * f.energy)
    st["stroke"] += beats
    if ear.beat:
        st["step"] += 1
        st["stroke"] = 0.0
    if s.drop:
        st["flash"] = 1.0
    st["flash"] *= np.exp(-beats / 1.6)
    st["breath"] += beats / 16
    st["brow"] += ((1.0 if h.on else 0.0) - st["brow"]) * (1 - np.exp(-f.dt / (0.03 if h.on else 0.22)))
    big = float(np.clip((s.storm - 0.6) / 0.2, 0, 1)) if s.togo > 90 or s.since < 20 else 0.0
    st["v"] += (big - st["v"]) * (1 - np.exp(-f.dt / (0.04 if big > st["v"] else 0.5)))
    v, y, stroke = st["v"], st["y"], st["stroke"]
    tense = float(np.clip(1 - s.togo / 8, 0, 1))  # the last two bars before a chorus

    # --- the four uprights, while the beat plays and the hand hasn't parted
    calm = 1 - s.drive
    still = s.drive * (1 - v) * (1 - 0.85 * tense) * alive
    if still > 0.01:
        # a finger straightens to its full height on its kick, then sinks until its turn comes round again
        now = (0, 2, 1, 3)[st["step"] % 4]
        mine = st["line"] == now
        st["high"] += (-0.75 + 0.5 * ear.rumble - st["high"]) * (1 - np.exp(-beats / 1.7))
        st["high"][now] = max(st["high"][now], min(1.5, -1.4 + 3.6 * stroke)) if stroke < 0.9 else st["high"][now]
        tall = st["tall"] * np.clip((st["high"][st["line"]] - y) * 14, 0, 1)
        rise = -1.4 + 3.6 * min(stroke, 1.5)
        shot = mine * np.clip((rise - y) * 8, 0, 1) * np.exp(-stroke / 0.9)
        rgb += c["officer"] * (tall * still * (0.42 + 0.14 * ear.rumble + 0.44 * shot))[:, None]
        rgb += c["ice"] * (tall * still * shot * np.clip(1.4 - np.abs(rise - y) * 1.6, 0, 1))[:, None]
        # the backbeat closes the top and the bottom of the hand
        rgb += c["deep"] * ((st["top"] + st["floor"]) * (np.abs(st["x"]) < 0.95) * still * (0.04 + 0.75 * ear.crack))[:, None]

    # --- the hand: a breathing sliver in a breakdown, a V in the drop
    turn = s.since % 8 if s.since < 900 else 0.0
    goal = 1.0
    if s.since > 6 and turn > 6.6:
        goal = 0.12  # closes...
    goal *= v
    goal = max(goal, calm * (0.10 + 0.13 * (0.5 - 0.5 * np.cos(2 * np.pi * st["breath"]))) * (1 - tense))
    st["part"] += (goal - st["part"]) * (1 - np.exp(-beats / (0.14 if goal > st["part"] else 0.22)))
    flex = st["part"] * (1 - 0.10 * np.exp(-stroke / 0.25))  # every kick gives the V a small push
    lit, first = hand(st["up"], flex, 1.0 + 1.6 * st["part"])
    show = max(v, calm * 0.8, 0.7 * tense) * alive
    odd = st["step"] % 2
    each = np.where(first, 1.0 if odd else 0.42, 0.42 if odd else 1.0) if v > 0.5 else 0.8
    run = np.clip(1.3 - np.abs(st["far"] - (0.5 + 3.4 * stroke)) * 2.6, 0, 1) * v
    skin = st["face"] * lit * show
    rgb += c["officer"] * (skin * each * (0.62 + 0.38 * ear.rumble))[:, None]
    rgb += c["ice"] * (skin * run * 0.9)[:, None]
    # the hard inside of the V
    rim = np.clip(1.4 - np.abs(st["up"] - 12 * flex - 1.5) / 1.6, 0, 1) * st["face"] * v
    rgb += c["ice"] * (rim * 0.8)[:, None]

    # --- the gold root: the bass, and the flash as the hand parts
    width = 0.12 + (0.42 - 0.22 * v) * ear.rumble * s.drive + 1.0 * st["flash"]
    root = st["floor"] * np.clip((width - np.abs(st["x"])) * 14, 0, 1)
    rgb += c["gold"] * (root * alive * (0.25 + 0.65 * ear.rumble * s.drive + st["flash"]))[:, None]
    if s.drops >= 2 and v > 0.05:  # another hand answers, upside down
        reach = 24 + 16 * np.sin(2 * np.pi * s.since / 16) + 26 * (s.scene % 2)
        other = np.clip(1.4 - np.abs(st["down"] - reach) / 3.0, 0, 1) + np.clip(1.4 - np.abs(st["down"] - reach - 13) / 3.0, 0, 1)
        rgb *= (1 - 0.8 * np.clip(other, 0, 1) * v)[:, None]
        rgb += c["gold"] * (other * v * (np.abs(st["x"]) > 0.05) * (0.55 + 0.45 * ear.thump))[:, None]
    rgb *= s.light

    # --- the eyebrow, last and brightest
    lift = st["brow"]
    side = 1 if st["step"] // 16 % 2 else -1
    along = st["x"] * side  # it sits over one eye, and over the other four bars later
    line = 1.0 + 0.31 * lift * np.clip((along - 0.05) / 0.25, 0, 1)
    brow = st["top"] * (np.abs(y - line) < 0.10) * np.clip((0.52 - np.abs(along - 0.42)) * 16, 0, 1)
    rgb *= (1 - 0.9 * brow)[:, None]
    rgb += (c["ice"] * (1 - lift) + c["gold"] * lift) * (brow * alive * s.hero_light * (0.30 + 0.9 * lift))[:, None]
