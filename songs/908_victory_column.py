"""Green code on a black screen. Streams of it run along the top edges, down the posts and out over the floor, a pale
character leading each one, and every kick makes them longer. The riff types: one character for each stab, along the top
rail and then the bottom one, behind a blinking cursor. When the bass goes it's bullet time: the rain hangs in the air
and only moves when the riff does. The drop bursts out of the middle of the doorway and bends the code as it passes.
After each eight bars the code changes: a downpour, two halves taking turns, bullets, and a scan that reads the room.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Love Parade", "artist": "MARK BLAIR", "bpm": 138, "seconds": 344}
SWATCHES = {"code": "#00e83a", "deep": "#00a028", "lead": "#b8ffc4", "type": "#4dff6a"}
CELLS = 20      # characters to an edge
LINE = 26       # characters in a line of typing


def mixed(*parts):
    """The same odd number from 0 to 1 for the same parts, each time."""
    total = sum(p * k for p, k in zip(parts, (12.9898, 78.233, 37.719)))
    return np.abs(np.sin(total) * 43758.5453) % 1.0


def setup(cube):
    at = Place(cube)
    p = cube.xyz / 1.3
    axis = np.abs(p).argmin(axis=1)
    u = np.abs(p[np.arange(cube.n), axis])
    # the way the rain goes: 4 is the middle of a top edge, 3 to 1 is down a post, 0 the middle of a bottom edge
    path = np.where(at.post | at.corner, 2 + p[:, 1], np.where(p[:, 1] > 0, 4 - u, u)).astype(np.float32)
    front = p[:, 2] > 0.7
    half = np.where(at.post | at.corner, p[:, 0] >= 0, p[np.arange(cube.n), axis] >= 0)
    stream = at.run * 2.0 + half
    cell = np.floor(path * CELLS)
    who = mixed(stream, 3.0)
    rail = front & ~at.post & ~at.corner
    column = np.clip(np.floor((p[:, 0] / 0.86 + 1) / 2 * LINE), 0, LINE - 1).astype(int)
    burst = np.sqrt(p[:, 0]**2 + p[:, 1]**2 + (1.0 - p[:, 2])**2)
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "cell": cell.astype(np.float32), "who": who.astype(np.float32),
            "size": (17 + 13 * mixed(stream, 9.0)).astype(np.float32), "pace": (0.7 + 0.6 * mixed(stream, 5.0)).astype(np.float32),
            "glyph": mixed(stream, cell).astype(np.float32), "bit": mixed(np.floor(path * CELLS * 4), stream + 2) > 0.22,
            "dim": np.where(front, 1.0, 0.5).astype(np.float32), "left": p[:, 0] < 0, "y": p[:, 1].astype(np.float32),
            "burst": burst.astype(np.float32), "column": column, "words": mixed(column, 4.0 + (p[:, 1] > 0)) > 0.12,
            "top": rail & (p[:, 1] > 0), "bottom": rail & (p[:, 1] < 0),
            "fallen": 0.0, "typed": 0, "rings": [], "thick": 0.2, "push": 0.0, "clock": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"], st["typed"] = [], 0
    alive, storm = min(1.0, 3 * f.energy), s.storm
    raging = storm > 0.55
    scene = (s.scene + 2 * max(0, s.drops - 1)) % 4 if raging else -1
    st["clock"] += beats

    # --- how fast it rains. With no drums it hangs, and the riff knocks it on
    if h.note:
        st["push"] = 1.0
    st["push"] *= np.exp(-beats / 0.22)
    hanging = 1 - min(1.0, s.drive / 0.4)
    rise = max(0.0, 1 - s.togo / 32) if s.togo < 32 else 0.0
    going = 5 + 6 * storm + 5 * ear.thump if hanging < 0.5 else 0.5 + (9 + 14 * rise) * st["push"]
    if scene == 1:
        going = 24 * ear.thump
    if s.since < 2 and s.drops:  # the burst holds everything still for a moment
        going *= 0.25
    st["fallen"] += beats * going
    goal = 1.0 if raging else 0.5 + 0.45 * rise if hanging > 0.5 else 0.4 + 0.4 * s.drive
    st["thick"] += (goal - st["thick"]) * (1 - np.exp(-beats / (0.5 if s.since < 2 else 3)))

    # --- the code
    behind = (st["cell"] + st["fallen"] * st["pace"] + 60 * st["who"]) % st["size"]  # characters since the leader went by
    tail = 6 + 6 * storm + (9 + 11 * storm) * ear.thump * s.drive + 7 * st["push"] * hanging
    if scene == 1:  # the two halves take turns
        tail = np.where(st["left"] == (ear.beats % 2 == 0), 12 + 18 * ear.thump, 5.0)
    there = st["who"] < st["thick"]
    shape = np.clip(1 - behind / tail, 0, 1) * there
    changing = (st["glyph"] * 7 + np.floor(st["clock"] * 2) * 0.37 * (st["glyph"] > 0.6)) % 1.0
    ink = shape * (0.45 + 0.55 * changing) * st["bit"]
    leader = there & (behind < 2.0)

    # --- bursts out of the doorway: a bright edge, and behind it the code is swept away
    if s.drop:
        st["rings"] = [[0.75, 1.0]]
    elif scene == 2 and ear.beat and ear.beats % 2 == 0:
        st["rings"].append([0.75, 0.7])
    elif raging and ear.beat and (ear.beats - s._began) % 32 == 0:
        st["rings"].append([0.75, 0.9])
    edge = np.zeros_like(ink)
    for ring in st["rings"]:
        ring[0] += beats * (0.55 + 0.35 * ring[1])
        gap = st["burst"] - ring[0]
        edge = np.maximum(edge, np.clip(1.3 - np.abs(gap) / 0.10, 0, 1) * ring[1])
        ink = ink * np.where((gap < -0.10) & (gap > -0.45), 0.25, 1.0)
    st["rings"] = [r for r in st["rings"] if r[0] < 3.2][-4:]

    # --- the scan: a bright line that reads the room from the floor to the roof and back
    if scene == 3:
        level = 1 - 2 * abs(((s.since / 8) % 2) - 1)
        near = np.clip(1.4 - np.abs(st["y"] - level) / 0.12, 0, 1)
        edge = np.maximum(edge, near * 0.85)
        ink = ink * (0.55 + 0.45 * (st["y"] < level))

    # in a drop there's code on every light: old characters that light up again with the kick
    ink = np.maximum(ink, storm * st["bit"] * changing * (0.10 + 0.42 * ear.thump) * (edge < 0.1)) if storm > 0.05 else ink
    glow = (0.80 + 0.35 * storm + 0.30 * ear.thump * s.drive) * alive * s.light * st["dim"]
    old = shape < 0.45
    rgb += c["deep"] * (ink * old * glow * 1.5)[:, None]
    rgb += c["code"] * (ink * ~old * glow * 1.25)[:, None]
    rgb += c["lead"] * (leader * glow * 0.9)[:, None]
    rgb += c["lead"] * (edge * st["bit"] * alive * s.light * st["dim"])[:, None]
    hats = (st["glyph"] + st["clock"] * 0.618) % 1.0 < 0.05 * ear.air
    rgb += c["type"] * (hats * glow * 0.8)[:, None]

    # --- the riff types. Two lines, then the screen clears and it starts again
    if h.note:
        st["typed"] = (st["typed"] + 1) % (2 * LINE + 1)
    if s.drop:
        st["typed"] = 0
    show = alive * s.hero_light * (1 - 0.55 * storm)
    for k, name in enumerate(("top", "bottom")):
        done = st["typed"] - k * LINE
        if done < 0:
            continue
        line, column = st[name], st["column"]
        rgb[line] *= 1 - 0.75 * show
        new = np.exp(-np.abs(done - 1 - column) / 1.5) * (0.4 + 0.6 * st["push"])
        rgb += c["type"] * (line * (column < done) * st["words"] * (0.6 + 0.6 * new) * show)[:, None]
        if done < LINE:
            blink = 1.0 if f.audio.beat < 0.5 else 0.15
            rgb += c["lead"] * (line * (column == done) * blink * show)[:, None]
