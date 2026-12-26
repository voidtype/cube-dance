"""One draughtsman crossing enemy ground. The front of the cube is the edge of a draughts board, 28 squares round,
with a cream piece standing on every other one.

A black piece with a scarlet rim starts on the bottom row and jumps a piece on each beat (each bar when it's calm).
What it takes goes off in a white flash, and the squares it has used stay dead dark until the board is set again.
The sides of the cube are oxblood squares that swell with the growl and swap on the snare. The drop is the last row:
it's crowned. A toothed gold crown sits on the top edges, and two kings three squares wide, red round gold, leap
twice a beat, clear the whole board from both ends and then run backwards over it. Every other eight bars the
board itself breaks into jagged diagonals marching across.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "MAXIMUM KING", "artist": "JOYRYDE", "bpm": 120, "seconds": 169}
SWATCHES = {"cream": "#ffe2ac", "scarlet": "#ff0a08", "gold": "#ffa800", "oxblood": "#8a0410", "white": "#ffffff"}


def setup(cube):
    g = Place(cube)
    spot = np.clip(((np.stack((g.x, g.y, g.z), 1) + 1) * 4).astype(int), 0, 7)
    i, j, k = spot.T
    # Round the board from the bottom left: along the bottom, up the right, back along the top, down the left
    ring = np.where(j == 0, i, np.where(i == 7, 7 + j, np.where(j == 7, 21 - i, 28 - j)))
    ends = (spot == 0) | (spot == 7)
    off = np.abs((np.stack((g.x, g.y, g.z), 1) + 1) * 4 - spot - 0.5) * 2
    loc = np.where(ends.all(axis=1), 0.0, np.where(ends, 0.0, off).max(axis=1))
    flank = (k > 0) & (k < 7)                       # the four edges that run away from the crowd
    tooth = np.abs(np.where(np.abs(g.z) > 0.72, g.x, g.z) * 2.5 % 1.0 - 0.5) * 2
    crown = (g.y > 0.72) * np.where(g.y < 0.80, 1.0, np.clip((0.95 - (g.y - 0.77) * 2.6 - (1 - tooth)) * 12, 0, 1))
    return {
        "hero": Hero("bass"), "score": Score(), "at": g,
        "ring": ring, "loc": loc, "flank": flank, "deep": np.where(k == 7, 1.0, np.where(k == 0, 0.5, 0.0)),
        "odd": (i + j + k) % 2, "slant": i + j + k, "crown": crown, "gem": g.corner & (g.y > 0),
        "alive": np.ones(28, bool), "flash": np.zeros(28), "trail": np.zeros(28),
        "q": 0.0, "last": 0, "king": 0, "laid": 9.0, "hops": 0, "kick": 0.0, "snare": 0.0, "swap": 0, "stamp": 0,
        "slow": 0.0, "slam": 0.0,
    }


def lay(v):
    """Set the board again."""
    v["alive"][:] = True
    v["laid"], v["hops"], v["king"] = 0.0, 0, 0


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    g, h = v["at"], v["hero"]
    s = v["score"].follow(f, h)
    ear, ring = s.ear, v["ring"]
    beats = dt / s.span
    if f.discontinuity:
        lay(v)
        v["flash"][:], v["trail"][:] = 0.0, 0.0
        v.update(q=0.0, last=0, kick=0.0, snare=0.0, slow=0.0, slam=0.0)
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive * alive, s.storm * alive
    near = float(np.clip(1 - s.togo / 8, 0, 1))
    crowned = storm > 0.5
    v["q"] += beats
    if s.drop:
        v["q"], v["last"], v["slam"] = 0.0, 0, 1.0
        lay(v)
    elif ear.beat:
        v["q"] += np.clip(round(v["q"]) - v["q"], -0.3, 0.3)
    v["kick"] = 1.0 if ear.beat else v["kick"] * np.exp(-beats / 0.4)
    v["snare"] = 1.0 if ear.snap and v["snare"] < 0.4 else v["snare"] * np.exp(-beats / 0.5)
    if v["snare"] == 1.0:
        v["swap"] ^= 1
        v["stamp"] += 1
    v["slam"] *= np.exp(-beats / 1.0)
    v["flash"] *= np.exp(-beats / 0.45)
    v["trail"] *= np.exp(-beats / 0.75)
    v["laid"] += beats
    kick, snare = v["kick"], v["snare"]

    # --- the moves ------------------------------------------------------------------------------------
    rate = 2.0 if crowned else 1.0 if s.drive > 0.5 else 0.25
    turn = int(v["q"] * rate + 0.02)
    if turn != v["last"]:
        moved = turn > v["last"]
        v["last"] = turn
        if moved and near < 0.95:
            v["hops"] += 1
            over = [v["king"] + 1]                   # the square it jumps
            if crowned:
                over.append(28 - over[0])            # and the other king's, coming to meet it
                if v["hops"] > 7:                    # crowned, it can come back the way it went
                    over = [v["king"] - 1, 28 - v["king"]]
                v["king"] += 2 if v["hops"] <= 7 else -2
            else:
                v["king"] += 2
            for o in over:
                o %= 28
                v["flash"][o] = 1.0 if v["alive"][o] else 0.0
                v["alive"][o] = False
                v["trail"][[o, (o + 1) % 28]] = 1.0
            v["king"] %= 28
            if v["hops"] >= (14 if crowned else 13):
                lay(v)
    squares = np.arange(28)
    stands = v["alive"] & (squares % 2 == 1) & (v["laid"] * 14 > squares)

    # --- the sides: oxblood squares, swelling with the growl, swapping on the snare --------------------------
    size = 0.22 + 0.50 * h.level * drive
    check = v["flank"] & (v["odd"] == v["swap"]) & (v["loc"] < size)
    rgb += (c["oxblood"] + (c["scarlet"] - c["oxblood"]) * h.level * drive) * (
        check * alive * (0.35 + 0.75 * drive))[:, None]

    # --- the pieces ----------------------------------------------------------------------------------------------
    diagonals = crowned and s.scene % 2 == 1
    board = np.zeros((28, 3), np.float32)
    if diagonals:
        march = (v["slant"] - int(v["q"] * 2)) % 6
        cell = v["loc"] < 0.86
        rgb += c["scarlet"] * ((march < 2) * cell * storm * (0.55 + 0.5 * kick))[:, None]
        rgb += c["cream"] * ((march == 2) * cell * storm * 0.55)[:, None]
    else:
        board += c["cream"] * (stands * (0.42 + 0.35 * kick * drive + 0.12 * storm))[:, None]
    board += c["scarlet"] * (v["trail"] * (0.8 if crowned else 0.0) * (1 - v["trail"]) * 2.5)[:, None]
    board += c["gold"] * (np.square(v["trail"]) * (0.9 if crowned else 0.0))[:, None]
    piece = (v["loc"] < 0.74) * v["deep"]
    rgb += board[ring] * (piece * alive)[:, None]
    burst = v["flash"][ring] * v["deep"]
    rgb += c["white"] * (burst * (v["loc"] < 0.4 + 0.6 * burst) * alive)[:, None]

    # --- the snare stamps two corners of the board, one diagonal and then the other ----------------------------------
    if snare > 0.05 and drive > 0.3:
        pair = (0, 14) if v["stamp"] % 2 else (7, 21)
        rgb += c["scarlet"] * (((ring == pair[0]) | (ring == pair[1])) * (v["deep"] > 0) * snare * drive * 1.2)[:, None]

    # --- the crown -----------------------------------------------------------------------------------------------------
    worn = float(np.clip((storm - 0.55) * 3, 0, 1))  # not before it has been earned
    if worn > 0.01:
        rgb *= (1 - 0.85 * worn * (g.y > 0.72))[:, None]
        rgb += c["gold"] * (v["crown"] * worn * (0.45 + 0.75 * kick))[:, None]
        rgb += c["scarlet"] * (v["gem"] * worn * (0.15 + 1.0 * snare))[:, None]
        if v["slam"] > 0.05:                         # the second piece comes down on top of the first
            fall = np.abs(g.y - (1.0 - 2.0 * min(1.0, s.since * 1.5)))
            rgb += c["gold"] * ((fall < 0.16) * v["slam"] * worn * 1.4)[:, None]
    rgb *= s.light * (1 - 0.9 * near)

    # --- the king --------------------------------------------------------------------------------------------------------
    k = v["king"]
    if crowned:
        for at in (k, (28 - k) % 28 if not diagonals else (k + 14) % 28):
            far = np.abs((ring - at + 14) % 28 - 14)
            rgb[(far <= 1) & (v["deep"] == 1)] = 0
            body = (far == 0) * 1.0 * v["deep"]
            arms = (far == 1) * (v["loc"] < 0.9) * v["deep"]
            rgb += c["gold"] * (body * (1.0 + 0.4 * kick) * s.hero_light)[:, None]
            rgb += c["scarlet"] * (arms * (0.7 + 0.6 * h.level) * s.hero_light)[:, None]
    else:
        far = np.abs((ring - k + 14) % 28 - 14)
        here = (far == 0) & (v["deep"] > 0)
        rgb[here] = 0
        corner = k % 7 == 0
        rim = here * (v["loc"] > 0.42 if not corner else 1.0)
        rgb += c["scarlet"] * (rim * v["deep"] * (0.9 + 0.4 * kick) * alive * s.hero_light)[:, None]
        near_by = (far == 1) * (v["loc"] > 0.55) * (v["deep"] == 1)   # its rim is wider than one square
        rgb += c["scarlet"] * (near_by * (0.25 + 0.6 * h.level * drive) * alive * s.hero_light)[:, None]
