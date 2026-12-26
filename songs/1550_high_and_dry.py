"""An actor left up on the flying wire after everyone has gone home. He's one warm dot with a soft trail, swinging along
the front of the frame; hair-thin silver lines run from the roof to two counterweights that ride the front posts as he
moves. Pale blue house lights click off a row at a time behind him. Each sung syllable runs down the lines as a bead.
The chorus swings him wide and high up both posts, under a limelight; in the second his blue shadow swings against
him, and in the last he lets go and flies right round the front.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "High and Dry", "artist": "Radiohead", "bpm": 178.08, "seconds": 257}
SWATCHES = {"warm": "#ff9a3c", "silver": "#dfe8ff", "house": "#5a9cff", "dusk": "#1c3cff"}
ROWS = 8


def setup(cube):
    at = Place(cube)
    x, y, z = (cube.xyz / 1.3).T.astype(np.float32)
    # The way round the front: 0 at the bottom middle, 1 the right foot, 3 the right top corner, 4 the roof middle
    way = np.where(np.abs(x) > 0.86, 2 + y, np.where(y > 0, 4 - np.abs(x), np.abs(x))) * np.where(x < 0, -1, 1)
    front = np.flatnonzero(z > 0.8)
    # Seats: hard blocks along every edge that isn't the front, in rows from the front of the house to the back
    along = np.where(np.abs(y) < 0.86, y, np.where(np.abs(x) < 0.86, x, z))
    seat = (((along + 1) * 3.5) % 1.0 < 0.62) & (z < 0.8)
    row = np.clip(((1 - z) * 0.32 + (1 - y) * 0.18) * ROWS, 0, ROWS - 0.01).astype(int)
    return {"hero": Hero("voice", 220, 1300), "score": Score(fade=False), "front": front,
            "way": way[front].astype(np.float32), "fx": x[front], "fy": y[front],
            "seat": seat.astype(np.float32), "row": row, "post": np.abs(x[front]) > 0.86,
            "foot": ((y[front] < -0.8) & (np.abs(x[front]) < 0.86)),
            "swing": 0.0, "wide": 0.6, "loop": 0.0, "trail": np.zeros(len(front), np.float32),
            "ghost": np.zeros(len(front), np.float32), "beads": [], "wait": 0.0, "clock": 0.0,
            "click": np.zeros(ROWS), "lit": np.zeros(ROWS), "kick": 0.0, "snap": 0.0, "strum": 0.0}


def apart(way, spot):
    """How far each front light is from a spot, going the short way round the front."""
    d = np.abs(way - spot) % 8
    return np.minimum(d, 8 - d)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    storm, drive = s.storm, s.drive
    build = float(np.clip((8 - s.togo) / 7, 0, 1)) if s.since > 4 else 0.0
    if f.discontinuity:
        st["trail"][:] = 0
        st["ghost"][:] = 0
        st["beads"].clear()

    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.8)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.7)

    # He swings once every eight beats. The verse keeps him low, wider every other sixteen bars; the chorus throws him
    high = storm > 0.45 and s.drops > 0
    act = (s.drops - 1) % 3 if high else -1
    if act == 2 and s.scene % 2:
        act = 0
    if high:
        want = 2.45
    else:
        want = (0.75 + 0.85 * (s.opened // 64 % 2) * drive + 0.3 * h.held) * (1 - 0.7 * build)
    st["wide"] += (want - st["wide"]) * (1 - np.exp(-beats / (0.8 if high else 3.0)))
    st["swing"] = (st["swing"] + beats / 8) % 1.0
    if s.drop:
        st["swing"] = 0.0
    lean = float(np.sin(2 * np.pi * st["swing"]))
    spot = st["wide"] * lean
    if act == 2:  # let go of: all the way round, faster at the bottom
        st["loop"] = (st["loop"] + beats * (0.80 + 0.35 * np.cos(np.pi * st["loop"] / 4))) % 8
        spot = st["loop"]
        lean = float(np.sin(np.pi * spot / 4))
    else:
        st["loop"] = 0.0

    way, fy, fx, post = st["way"], st["fy"], st["fx"], st["post"]
    warm, silver, house, dusk = ink = np.zeros((4, len(way)), np.float32)
    calm = 0.62 + 0.38 * storm

    # The limelight leans after him: a broad pale patch of the frame round where he is
    gap = apart(way, spot)
    limelight = np.clip((0.75 + 0.45 * storm + 0.2 * st["snap"] - gap) * 6, 0, 1)
    house += limelight * (0.16 + 0.22 * storm) * (1 - build)

    # The lines and their two counterweights. The one on his side goes up as he comes, the other goes down
    for side in (-1.0, 1.0):
        level = 0.9 * side * lean * min(1.0, 0.45 + 0.25 * st["wide"])
        mine = post & (fx * side > 0)
        line = mine & (fy > level)
        silver += line * (0.24 + 0.22 * drive + 0.3 * st["snap"] * drive) * calm * (1 - 0.7 * build)
        block = np.clip((0.17 + 0.05 * st["kick"] - np.abs(fy - level)) * 20, 0, 1) * mine
        silver += block * (0.55 + 0.45 * st["kick"] * drive) * (1 - 0.6 * build)
    hook = np.clip((0.12 - np.abs(fx)) * 20, 0, 1) * (fy > 0.8)
    silver += hook * 0.9

    # Footlights: they jump under him with the bass drum
    boards = np.floor((fx + 1) * 5) % 2 == 0
    warm += st["foot"] * boards * (0.16 + (0.35 + 0.3 * storm) * st["kick"] * drive) * calm * (1 - 0.8 * build)
    if storm > 0.1:  # in the chorus the backbeat answers along the roof
        warm += (fy > 0.8) * (~post) * ~boards * st["snap"] * storm * 0.6

    # His blue shadow, swinging the other way
    if act == 1:
        st["ghost"] *= np.exp(-beats / 1.2)
        np.maximum(st["ghost"], np.clip((0.30 - apart(way, -spot)) * 12, 0, 1), out=st["ghost"])
        dusk += st["ghost"] * 0.9
    else:
        st["ghost"] *= np.exp(-beats / 0.5)

    # Syllables run from the roof along the lines and down the posts
    st["wait"] -= beats
    if h.note and st["wait"] < 0:
        st["wait"] = 0.7
        st["beads"] = st["beads"][-5:] + [0.0]
    st["beads"] = [b + beats * 0.85 for b in st["beads"] if b < 3.6]
    down = 4 - np.abs(way)
    for b in st["beads"]:
        silver += np.clip(1.5 - np.abs(down - b) / 0.10, 0, 1) * 0.9 * (1 - b / 4.2)

    # The actor himself, brighter as he's sung about
    voice = h.level * alive
    st["trail"] *= np.exp(-beats / (0.8 + 0.9 * storm))
    him = np.clip((0.20 + 0.10 * voice - gap) * 14, 0, 1)
    np.maximum(st["trail"], him, out=st["trail"])
    fade = st["trail"]
    others = 1 - 0.7 * np.minimum(fade * 1.4, 1)
    ink[1:] *= others
    warm *= others
    warm += fade * fade * (0.75 + 0.35 * voice) + him * 0.4
    silver += him * (0.35 + 0.65 * voice)
    colours = np.stack([c[k] for k in ("warm", "silver", "house", "dusk")])

    # The house behind: a row clicks off every four beats, and all come up again when the last has gone
    st["clock"] += beats / 4
    step = int(st["clock"]) % (ROWS + 1)
    target = (np.arange(ROWS) >= step).astype(float)
    if high:  # a full house: every other row stands on the backbeat
        turn = (np.arange(ROWS) + ear.beats // 2) % 2
        target = 0.35 + 0.65 * turn
    target = target * (1 - build)
    was = st["lit"].copy()
    st["lit"] += (target - st["lit"]) * (1 - np.exp(-beats / np.where(target < was, 0.12, 0.8)))
    st["click"] = np.where((target < 0.1) & (was > 0.6) & (st["click"] < 0.1), 1.0, st["click"] * np.exp(-beats / 0.5))
    shine = st["lit"] * (0.24 + 0.10 * ear.voice + 0.26 * storm) + 0.5 * st["click"] * (1 - build)
    rgb += (st["seat"] * shine[st["row"]].astype(np.float32))[:, None] * c["house"]
    rgb[st["front"]] += ink.T @ colours
    rgb *= alive
