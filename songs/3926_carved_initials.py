"""Two sets of initials in a young tree. Every sung note nicks a pale cream stroke into the bark of the front face,
small and low down, with a plus sign between them. Then the years go by: each new season spreads up the trunk as
a ring from the roots, spring green, summer leaf, russet, then bare and blue with snow on the top edge, and the
letters stretch wider with the tree. The bass drum is a growth ring and the snare is a breeze in the leaves.

At the drop fifty summers have passed: the letters are as tall as the cube, soft at the edges, and noon sunlight
glows through the cuts and swings round the trunk behind them. The second time, every side of the tree is signed.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I Love You Always Forever", "artist": "Donna Lewis", "bpm": 103.76, "seconds": 240}
SWATCHES = {"spring": "#5fd68a", "summer": "#1f9a12", "autumn": "#e0480a", "winter": "#3a6fd0", "snow": "#eaf4ff",
            "cut": "#ffe9b8", "sun": "#ffb21e"}
YEAR = ("spring", "summer", "autumn", "winter")
# x, y, angle, half length, half width: as cut, and as grown
CUTS = (((-.84, -.42, 1.35, .17, .035), (-.85, .02, 1.53, .78, .10)),
        ((-.84, -.12, -.35, .15, .035), (-.48, .86, .05, .30, .10)),
        ((-.80, -.62, .30, .15, .035), (-.52, -.86, -.04, .26, .10)),
        ((.00, -.85, .06, .15, .040), (.00, -.85, .05, .17, .07)),
        ((.00, -.85, 1.60, .15, .040), (.00, -.85, 1.60, .30, .055)),
        ((.84, -.45, 1.80, .17, .035), (.85, .02, 1.61, .78, .10)),
        ((.82, -.12, .50, .15, .035), (.48, .86, -.05, .30, .10)),
        ((.82, -.64, -.40, .15, .035), (.52, -.86, .04, .26, .10)))


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    wide = np.abs(z) >= np.abs(x)
    side = np.where(wide, np.where(z > 0, x, -x), np.where(x > 0, -z, z))  # left to right on whichever face
    front = z > 0.68
    side = np.where(front, x, side)
    roots = np.sqrt(x ** 2 + (y + 1) ** 2 + 0.5 * (z - 1) ** 2)
    return {"hero": Hero("voice", 300, 1100), "score": Score(fade=False), "x": x, "y": y, "z": z, "side": side,
            "front": front, "where": np.where(front, 1.0, 0.32).astype(np.float32), "roots": roots,
            "around": at.around, "post": at.post | at.corner, "lane": at.lane,
            "cut": np.zeros(len(CUTS)), "hot": np.zeros(len(CUTS)), "next": 0, "age": 0.0,
            "season": 0, "was": 3, "turned": 9.0, "rings": [], "breeze": 0.0, "wind": 0.0, "sun": 0.0, "fall": 0.0, "noon": 0.0,
            "shape": np.zeros((len(CUTS), cube.n), np.float32), "rim": np.zeros((len(CUTS), cube.n), np.float32),
            "drawn": -1.0, "signed": False, "u": x}


def bark(st, k, c, body):
    """The colour of the tree in one season, and how much of it is lit."""
    x, y, z, w = st["x"], st["y"], st["z"], st["wind"]
    if k == 2:  # autumn comes down
        y = y + st["fall"]
    leaf = np.sin(3.1 * x + 1.7 * y + w) + np.sin(4.3 * y - 2.2 * z - 0.7 * w) + np.sin(3.7 * z + 2.6 * x + 1.3 * w)
    if k == 3:
        flake = (st["y"] * 1.2 + 0.6 * st["fall"] + st["lane"]) % 1.0 < 0.13
        return c["winter"], np.where(flake & st["post"], 0.85, 0.30 * (leaf > 1.0 - body))
    return c[YEAR[k]], np.clip((leaf - 1.0 + body) * 6, 0, 1) * 0.72


def draw(st, age, signed):
    """The strokes at one age of the tree. Kept until they have grown enough to see."""
    st["drawn"], st["signed"] = age, signed
    st["u"] = u = st["side"] if signed else st["x"]
    soft = 0.02 + 0.05 * age
    for k, (young, old) in enumerate(CUTS):
        a, b, turn, long, broad = (p + (q - p) * age for p, q in zip(young, old))
        co, si = np.cos(turn), np.sin(turn)
        dx, dy = u - a, st["y"] - b
        d = np.maximum(np.abs(dx * co + dy * si) - long, np.abs(dy * co - dx * si) - broad)
        st["shape"][k] = np.clip(0.5 - d / soft, 0, 1)
        st["rim"][k] = np.clip(1 - np.abs(d) / 0.16, 0, 1)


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

    # --- the years ---
    st["turned"] += beats
    if s.drop:
        st["was"], st["season"], st["turned"] = st["season"], 1, 0.0
        st["cut"][:] = st["hot"][:] = 1.0
    elif ear.beat and ear.beats % (8 if storm > 0.6 else 16) == 0:
        st["was"], st["season"], st["turned"] = st["season"], (st["season"] + 1) % 4, 0.0
    goal = 1.0 if storm > 0.6 else 0.62 if s.drops else 0.42
    pace = 0.6 if s.since < 8 else 10.0 if s.drops else 90.0
    st["age"] += (goal - st["age"]) * (1 - np.exp(-beats / pace))
    age = st["age"]

    # --- leaves, bark and weather ---
    if ear.snap and drive > 0.3:
        st["breeze"] = 1.0
    st["breeze"] *= np.exp(-beats / 0.5)
    st["wind"] += beats * (0.35 + 0.5 * drive + 2.6 * st["breeze"])
    st["fall"] = (st["fall"] + beats * 0.35) % 1000.0
    body = 0.35 * drive + 0.45 * ear.rumble * drive - 0.35 * storm
    new, much = bark(st, st["season"], c, body)
    tint = new * much[:, None]
    edge = (2.2 if s.since < 8 else 0.75) * st["turned"]
    if edge < 3.2:
        old, before = bark(st, st["was"], c, body)
        tint = np.where((st["roots"] < edge)[:, None], tint, old * before[:, None])
        rgb += new * ((np.abs(st["roots"] - edge) < 0.10) * where * alive)[:, None]
    rgb += tint * (where * alive * (0.72 + 0.28 * ear.thump * drive))[:, None]
    if st["season"] == 3:
        rgb += c["snow"] * ((y > 0.90) * where * 0.75 * alive * min(1.0, st["turned"] / 3))[:, None]

    # --- the bass drum puts on another ring ---
    if ear.beat and drive > 0.3:
        st["rings"] = st["rings"][-2:] + [0.0]
    st["rings"] = [r + beats for r in st["rings"] if r < 2.6]
    for r in st["rings"]:
        ring = np.abs(st["roots"] - 0.15 - 1.15 * r) < 0.085
        rgb += (new * 0.6 + c["cut"] * 0.4) * (ring * where * drive * alive * (1 - r / 2.8))[:, None]

    # --- noon, coming through from behind and swinging round ---
    st["sun"] += beats * (0.03125 + 0.03125 * storm)
    st["noon"] = (st["noon"] + beats) % 16
    if storm > 0.02:
        ray = (st["around"] * 6 + 0.35 * y + 2 * st["sun"]) % 1.0 < 0.15 + 0.10 * ear.thump
        rgb += c["sun"] * (ray * ~st["front"] * storm * 0.62 * alive)[:, None]

    rgb *= (1 - 0.40 * max(h.shine, 0.5 * storm)) * (0.8 + 0.2 * storm)
    if s.togo < 1 and s.since > 8:  # a cloud, for the last beat
        rgb *= 0.25

    # --- the letters: the voice cuts them, and lights them again ---
    st["hot"] *= np.exp(-beats / 1.3)
    if h.note:
        k = st["next"]
        st["cut"][k], st["hot"][k] = 1.0, 1.0
        st["next"] = (k + 1) % len(CUTS)
    signed = s.drops >= 2 and storm > 0.3
    if signed != st["signed"] or abs(age - st["drawn"]) > 0.004:
        draw(st, age, signed)
    noon = np.float32(0.95 * np.sin(np.pi / 8 * st["noon"]))  # the sun crosses behind them every eight beats
    beam = 1 - storm * 0.50 * (np.abs(st["u"] - noon) > 0.45)
    power = st["cut"] * ((0.50 + 0.12 * storm) + 0.70 * st["hot"] + 0.25 * h.level)
    lit = (st["shape"] * power[:, None].astype(np.float32)).max(axis=0) * beam
    halo = (st["rim"] * (0.4 + 0.6 * st["hot"])[:, None].astype(np.float32)).max(axis=0) if storm > 0.02 else np.zeros(len(y))
    here = where if signed else st["front"]
    lit, halo = lit * here, halo * here * storm * beam
    rgb *= (1 - np.clip(1.3 * lit, 0, 1))[:, None]
    rgb += c["sun"] * (halo * 0.55 * alive * (1 - np.clip(lit, 0, 1)))[:, None]
    rgb += (c["cut"] + (c["sun"] - c["cut"]) * (0.45 * storm)) * (lit * alive)[:, None]
