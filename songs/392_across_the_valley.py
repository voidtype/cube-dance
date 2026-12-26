"""Somebody shouts a name across a valley. The low corner at the front is a mouth in rose: it glows with her voice, and
each word leaves it as a hard-edged shell of light that crosses the front of the cube. The high corner opposite answers
late, paler, a little shorter each time, until it hardly gets out at all. Two dark indigo hillsides lean in from the sides.

Before a drop the calls shrink back and nobody replies. At the drop the answer comes first: bright cyan from the high
corner on the kick, rose from the low one on the snare, and where the two cross they turn white. Then they learn to
finish each other's words. They push a white seam to and fro between them, one starting what the other ends, and later
the name is thrown round all four front corners, every other throw in the other's colour.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Say My Name - Sub Focus Remix", "artist": "Morgan Seatree/Sub Focus", "bpm": 174.0, "seconds": 193}
SWATCHES = {"rose": "#ff1f62", "cyan": "#08dcff", "pale": "#7d8cff", "both": "#f4f0ff", "hill": "#2c18a8"}
LOW, HIGH = 1, 7            # front bottom left, front top right
ROUND = (7, 5, 1, 3)        # the four front corners in turn


def setup(cube):
    g = Place(cube)
    far = [g.gaps[:, i].astype(np.float32) for i in range(8)]
    hill = g.y - (-.35 + 1.25 * (np.abs(g.x) - .35))
    return {"hero": Hero("voice", 280, 1400), "score": Score(), "at": g, "far": far,
            "front": np.where(g.z > .7, 1.0, np.where(g.z > -.7, .55, 0)).astype(np.float32),
            "hill": ((hill < 0) & (g.z > .7)).astype(np.float32) * np.where((g.y * 5) % 1 < .45, 1, 0),
            "face": (g.z > .7).astype(np.float32), "lean": far[HIGH] - far[LOW],
            "shouts": [], "later": [], "tired": 0, "wait": 0.0, "flow": 0.0, "seam": 0.0, "seamv": 0.0, "count": 0, "last": 0.0,
            "turn": 0, "mouth": 0.0, "reply": 0.0, "half": False}


def shout(st, corner, ink, reach, wide=.42, speed=1.35, loud=1.0):
    """[how far it's got, corner, colour, reach, width, edges a beat, brightness]"""
    st["shouts"] = st["shouts"][-6:] + [[0.0, corner, ink, reach, wide, speed, loud]]


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["shouts"], st["later"], st["tired"] = [], [], 0
    p = float(a.beat)
    tick = p < st["last"] - .5
    offbeat = p >= .5 > st["last"]
    st["last"] = p
    st["count"] += tick
    if s.drop:
        st["count"], st["shouts"], st["later"], st["tired"] = 0, [], [], 0
    n, drive, storm = st["count"], s.drive, s.storm
    on = np.clip((storm - .62) / .2, 0, 1)
    duet = on > .5
    scene = (s.scene + (s.drops > 1)) % 3
    hush = float(np.clip((12 - s.togo) / 8, 0, 1)) if s.togo < 90 else 0.0     # nobody replies any more
    calm = drive < .45

    # --- who calls, and who answers
    st["wait"] -= beats
    if not duet:
        if h.note and st["wait"] <= 0:
            st["wait"] = 1.0 if calm else .75
            pace = .6 if calm else 1.1
            shout(st, LOW, 0, (1.9 if calm else 1.7) * (1 - .8 * hush), .3, pace, .85)
            st["mouth"] = 1.0
            if hush < .4:
                st["later"] = st["later"][-3:] + [[1.5, max(.45, 1.5 - .17 * st["tired"]), pace]]
                st["tired"] = (st["tired"] + 1) % 7
        if ear.snap and drive > .5 and hush < .4:                             # the drums rattle the far side
            shout(st, 3, 2, .8, .22, 1.6, .7)
            shout(st, 5, 2, .8, .22, 1.6, .7)
    elif scene == 0:
        if tick:
            first = n % 2 == 0
            shout(st, HIGH if first else LOW, 1 if first else 0, 2.1, .5, 1.45, 1.2)
            st["reply" if first else "mouth"] = 1.0
        elif offbeat and n % 4 == 3:
            shout(st, 3, 0, 1.2, .25, 1.6)
            shout(st, 5, 1, 1.2, .25, 1.6)
    elif scene == 2:
        if tick or offbeat and n % 4 > 1:
            st["turn"] += 1
            shout(st, ROUND[st["turn"] % 4], 1 - st["turn"] % 2, 1.6, .48, 1.7, 1.1)
    for echo in st["later"]:
        echo[0] -= beats
        if echo[0] <= 0:
            shout(st, HIGH, 2, echo[1], .22, echo[2], .75)
            st["reply"] = .7
    st["later"] = [e for e in st["later"] if e[0] > 0]

    # --- the shells
    near = np.zeros((3, g.n), np.float32)
    for one in st["shouts"]:
        one[0] += beats * one[5]
        r, corner, ink, reach, wide, _, loud = one
        behind = r - st["far"][corner]
        body = np.clip(behind * 40, 0, 1) * (behind < wide)
        fade = np.clip((reach + .35 - r) * 2.5, 0, 1) * loud
        near[ink] = np.maximum(near[ink], body * (.55 + .65 * (behind < .09)) * fade)
    st["shouts"] = [x for x in st["shouts"] if x[0] < x[3] + .35]

    # --- the bass hums between them, as rings standing out from both corners
    st["flow"] += beats * .5
    hum = ear.rumble * (.16 + .3 * on) * (1 - hush) * min(1, drive * 2)
    for corner, ink, way in ((LOW, 0, 1), (HIGH, 1 if on > .5 else 2, 1)):
        d = st["far"][corner]
        near[ink] = np.maximum(near[ink], ((d * 3.5 - way * st["flow"]) % 1 < .2) * (d < .95) * st["face"] * hum)

    # --- one word, begun by one and ended by the other: the seam they push to and fro
    if duet and scene == 1:
        goal = (.55 if n % 2 == 0 else -.55) + .5 * (h.level - .5) * (1 if n % 4 > 1 else -1)
        step = min(dt, .04)
        st["seamv"] += ((goal - st["seam"]) * 330 - st["seamv"] * 17) * step
        st["seam"] += st["seamv"] * step
        gap = st["lean"] - st["seam"]
        rows = (np.abs(gap) * 4 - 2 * p) % 1 < .5
        near[1] = np.maximum(near[1], (gap < 0) * rows * np.clip(1.1 + .55 * gap, 0, 1) * (.65 + .35 * ear.thump))
        near[0] = np.maximum(near[0], (gap > 0) * rows * np.clip(1.1 - .55 * gap, 0, 1) * (.65 + .35 * ear.crack))
        edge = np.clip((.1 - np.abs(gap)) * 30, 0, 1)
    else:
        edge = None
    near *= st["front"]
    if on < 1:
        rgb += c["hill"] * (st["hill"] * (.34 + .3 * ear.thump * drive) * (1 - on) * (1 - hush))[:, None]
    white = np.minimum(near[0], near[1])
    keep = 1 - np.minimum(1, 1.2 * white)
    rgb += c["rose"] * (near[0] * keep)[:, None] + c["cyan"] * (near[1] * keep)[:, None] + c["pale"] * near[2][:, None]
    rgb += c["both"] * (1.25 * white)[:, None]
    if edge is not None:
        rgb += c["both"] * (edge * st["front"])[:, None]
    rgb *= s.light

    # --- the two mouths, on top
    st["mouth"] *= np.exp(-beats / .7)
    st["reply"] *= np.exp(-beats / .7)
    size = .2 + .24 * h.level + .1 * st["mouth"]
    glow = np.clip((size - st["far"][LOW]) * 25, 0, 1) * (.35 + .75 * h.level + .3 * st["mouth"]) * s.hero_light
    rgb += c["rose"] * glow[:, None] + .25 * (glow * h.level)[:, None]
    size = .2 + .16 * st["reply"] + .2 * on * h.level
    glow = np.clip((size - st["far"][HIGH]) * 25, 0, 1) * (.12 + .8 * st["reply"] + .4 * on * h.level) * (1 - .9 * hush) * s.hero_light
    rgb += (c["cyan"] if on > .5 else c["pale"]) * glow[:, None]
