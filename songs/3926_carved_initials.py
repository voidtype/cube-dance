"""Two sets of initials in a young tree. Every beat the penknife nicks one more short, thick, slanted cream stroke into the
front face: first the plus sign low in the middle, then one lover's side and the other's in turn, climbing the two posts.
Then a season goes by, the bark closes over, and it starts again with the tree a little taller: spring green, summer
leaf, russet, then blue with snow on the top edge. All of that is dim, so the cuts stand out. The voice lights them.

At the first drop fifty summers have passed: the cuts go right round the frame, step along it on the beat, and noon
sunlight crosses behind them. The second drop is another picture: the tree is split down the middle, russet on the
left and snow blue on the right, and on every beat the knife slashes diagonally across another corner.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I Love You Always Forever", "artist": "Donna Lewis", "bpm": 103.76, "seconds": 240}
SWATCHES = {"spring": "#5fd68a", "summer": "#1f9a12", "autumn": "#e0480a", "russet": "#ff5a12", "winter": "#3a6fd0", "snow": "#eaf4ff",
            "frost": "#4c9cff", "cut": "#ffe9b8", "sun": "#ffb21e"}
YEAR = ("spring", "summer", "autumn", "winter")
SLOTS = (np.arange(12) + 0.5) / 3                                       # three strokes to a side, once round the frame
ORDER = np.argsort(np.abs(SLOTS - 2.5) + 0.001 * SLOTS)                 # from the middle of the bottom, up both posts
CORNERS = ((-1, 1), (1, -1), (1, 1), (-1, -1))


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    wide = np.abs(z) >= np.abs(x)
    side = np.where(wide, np.where(z > 0, x, -x), np.where(x > 0, -z, z))  # left to right on whichever face
    front = z > 0.68
    side = np.where(front, x, side)
    # once round a face: 0-1 along the top, 1-2 down the right, 2-3 back along the bottom, 3-4 up the left
    flat = np.abs(y) >= np.abs(side)
    lap = np.where(flat, np.where(y > 0, (side + 1) / 2, 2 + (1 - side) / 2), np.where(side > 0, 1 + (1 - y) / 2, 3 + (y + 1) / 2))
    slant = 0.06 * np.clip((np.where(flat, np.abs(y), np.abs(side)) - 0.85) / 0.15, -1, 1)  # a knife is held at an angle
    slash = [(x * sx - y * sy, front & (x * sx + y * sy > 1.22)) for sx, sy in CORNERS]
    roots = np.sqrt(x ** 2 + (y + 1) ** 2 + 0.5 * (z - 1) ** 2)
    return {"hero": Hero("voice", 300, 1100), "score": Score(fade=False), "x": x, "y": y, "z": z, "side": side,
            "front": front, "where": np.where(front, 1.0, 0.32).astype(np.float32), "roots": roots.astype(np.float32), "leaf": {}, "odd": 0,
            "around": at.around, "post": at.post | at.corner, "lane": at.lane.astype(np.float32),
            "lap": ((lap + slant) % 4).astype(np.float32), "slash": slash, "hatch": ((lap * 4 + slant * 8) % 1.0 < 0.46),
            "cut": np.zeros(12), "hot": np.zeros(12), "next": 0, "years": 0, "step": 0.0, "to": 0.0, "corner": 0, "swing": 9.0,
            "season": 0, "was": 3, "turned": 9.0, "rings": [], "breeze": 0.0, "wind": 0.0, "sun": 0.0, "fall": 0.0, "noon": 0.0}


def bark(st, k, c, body):
    """The colour of the tree in one season, and how much of it is lit."""
    x, y, z, w = st["x"], st["y"], st["z"], st["wind"]
    st["odd"] += 1
    if k in st["leaf"] and st["odd"] % 3:  # it moves slowly, so a third of the frames is plenty
        return c[YEAR[k]], st["leaf"][k]
    if k == 2:  # autumn comes down
        y = y + np.float32(st["fall"])
    w = np.float32(w)
    leaf = np.sin(3.1 * x + 1.7 * y + w) + np.sin(4.3 * y - 2.2 * z - 0.7 * w) + np.sin(3.7 * z + 2.6 * x + 1.3 * w)
    if k == 3:
        flake = (st["y"] * 1.2 + 0.6 * st["fall"] + st["lane"]) % 1.0 < 0.13
        st["leaf"][k] = np.where(flake & st["post"], 0.85, 0.30 * (leaf > 1.0 - body)).astype(np.float32)
    else:
        st["leaf"][k] = (np.clip((leaf - 1.0 + body) * 6, 0, 1) * 0.72).astype(np.float32)
    return c[YEAR[k]], st["leaf"][k]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y, where = s.ear, st["y"], st["where"]
    beats = f.dt / s.span
    alive = min(1.0, 0.12 + 3 * f.energy)
    storm, drive = s.storm, s.drive
    if f.discontinuity:
        st["rings"].clear()
        st["leaf"].clear()

    grand = s.drops > 0 and storm > 0.6
    song = f.track  # joined late, the first drop it hears is really the second
    late = bool(song and song.duration and (song.elapsed or 0) > 0.65 * song.duration)
    split = grand and (s.drops % 2 == 0 or late)

    # --- the years ---
    st["turned"] += beats
    st["swing"] += beats
    if s.drop:
        st["was"], st["season"], st["turned"] = st["season"], 1, 0.0
        st["cut"][:] = st["hot"][:] = 1.0
        st["next"], st["swing"], st["corner"] = 0, 0.0, 0
    elif ear.beat:
        if ear.beats % (8 if grand else 16) == 0:
            st["was"], st["season"], st["turned"] = st["season"], (st["season"] + 1) % 4, 0.0
            st["next"], st["years"] = 0, st["years"] + 1
            if not grand:
                st["cut"][:] = 0.0  # the bark closes over
        # --- one stroke of the knife for every beat ---
        room = 12 if grand else min(10, 6 + 2 * (st["years"] // 2))
        k = ORDER[st["next"] % room]
        st["cut"][k] = st["hot"][k] = 1.0
        st["next"] += 1
        st["to"] += 1 / 6 if grand else 0.0
        st["corner"], st["swing"] = (st["corner"] + 1) % 4, 0.0
    if not grand:
        st["to"] = round(st["to"] * 3) / 3
    st["step"] += (st["to"] - st["step"]) * (1 - np.exp(-beats / 0.10))

    # --- leaves, bark and weather ---
    if ear.snap and drive > 0.3:
        st["breeze"] = 1.0
    st["breeze"] *= np.exp(-beats / 0.5)
    st["wind"] += beats * (0.35 + 0.5 * drive + 2.6 * st["breeze"])
    st["fall"] = (st["fall"] + beats * 0.35) % 1000.0
    body = 0.10 * drive + 0.40 * ear.rumble * drive - 2.0 * storm * bool(s.drops)
    new = c[YEAR[st["season"]]]
    much = np.zeros_like(y) if grand else bark(st, st["season"], c, body)[1]  # in the big moments only the cuts
    tint = new * much[:, None]
    edge = (2.2 if s.since < 8 else 0.75) * st["turned"]
    if edge < 3.2:
        old = c[YEAR[st["was"]]]
        before = much if grand else bark(st, st["was"], c, body)[1]
        tint = np.where((st["roots"] < edge)[:, None], tint, old * before[:, None])
        rgb += new * ((np.abs(st["roots"] - edge) < 0.10) * where * 0.7 * alive)[:, None]
    rgb += tint * (where * alive * (0.36 + 0.20 * ear.thump * drive))[:, None]
    if st["season"] == 3:
        rgb += c["snow"] * ((y > 0.90) * where * 0.40 * alive * min(1.0, st["turned"] / 3))[:, None]

    # --- the bass drum puts on another ring ---
    if ear.beat and drive > 0.3:
        st["rings"] = st["rings"][-2:] + [0.0]
    st["rings"] = [r + beats for r in st["rings"] if r < 2.6]
    for r in st["rings"]:
        ring = np.abs(st["roots"] - 0.15 - 1.15 * r) < 0.085
        rgb += (new * 0.6 + c["cut"] * 0.4) * (ring * where * drive * alive * 0.7 * (1 - r / 2.8))[:, None]

    # --- noon, coming through from behind and swinging round ---
    st["sun"] += beats * (0.03125 + 0.03125 * storm)
    st["noon"] = (st["noon"] + beats) % 16
    if grand and not split:
        ray = (st["around"] * 6 + 0.35 * y + 2 * st["sun"]) % 1.0 < 0.10 + 0.08 * ear.thump
        rgb += c["sun"] * (ray * ~st["front"] * storm * 0.62 * alive)[:, None]

    if split:  # half the tree is autumn and half is snow, in slanted cuts of bark
        half = st["hatch"] * where * alive * (0.78 + 0.22 * ear.thump)
        rgb *= 0.0
        rgb += c["russet"] * (half * (st["x"] < -0.02))[:, None]
        rgb += c["frost"] * (half * (st["x"] > 0.02))[:, None]

    rgb *= 1 - 0.35 * h.shine
    if s.togo < 1 and s.since > 8:  # a cloud, for the last beat
        rgb *= 0.0

    # --- the letters: the knife cuts them, the voice lights them ---
    st["hot"] *= np.exp(-beats / 0.8)
    if h.note and st["next"]:
        k = ORDER[(st["next"] - 1) % 12]
        st["hot"][k] = max(st["hot"][k], 0.7)
    cloud = 0.25 if s.togo < 1 and s.since > 8 else 1.0
    if split:
        for k, (over, near) in enumerate(st["slash"]):
            age = (st["corner"] - k) % 4 + st["swing"]
            if age > 1.6:  # the last cut is still closing over as the next is made
                continue
            go = 1 - (1 - min(1.0, age / 0.7)) ** 3
            blade = near & ((over + 0.30 * go) / 0.46 % 1.0 < 0.46)
            rgb[near] *= 0.15
            rgb[blade] = c["cut"] * (alive * (1.0 if age < 1 else 1 - 0.7 * (age - 1)))
        return
    spot = (st["lap"] - st["step"]) % 4 * 3
    slot = np.minimum(spot.astype(np.int64), 11)
    young = 0.18 + 0.05 * min(1.0, st["years"] / 6)  # half a stroke: never longer than the wood between two
    young = 0.23 if grand else young
    lit = (np.abs(spot - slot - 0.5) < young) * st["cut"][slot]
    noon = np.float32(0.95 * np.sin(np.pi / 8 * st["noon"]))  # the sun crosses behind them every eight beats
    beam = np.where(np.abs(st["x"] - noon) < 0.62, 1.0, 0.40) if grand else 1.0
    power = (1.0 if grand else 0.50) + 0.50 * st["hot"].astype(np.float32)[slot] + 0.20 * h.level
    here = np.where(st["front"], 1.0, 0.40 * (slot % 2) if grand else 0.0)
    cuts = np.minimum(1.0, lit * power) * beam * here * alive * cloud
    rgb *= (1 - np.clip(1.6 * cuts, 0, 1))[:, None]
    warm = 0.40 * storm if grand else 0.0
    rgb += (c["cut"] + (c["sun"] - c["cut"]) * warm) * cuts[:, None]
