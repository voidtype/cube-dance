"""Restoration. The singer rolls fallen marble drums to the foot of a
column and hoists them into place. Apricot seams show the new stone.
The first drop seats the lintel and sends the weight down all four shafts.
In the break the roof hangs in pieces. The second drop rebuilds from both
ends towards a golden keystone, then the columns play in call and response."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Restoration (feat. BIM)", "artist": "High Contrast/BIM", "bpm": 173.0, "seconds": 273}
SWATCHES = {"marble": "#fff1cb", "clay": "#db490e", "apricot": "#ff8722", "jade": "#089e89"}
KNOBS = {"hoist": Knob(1, 0.52, 2), "mortar": Knob(1, 0.4, 1.8)}
PADS = {"raise": Pad("fire", "marble"), "crown": Pad("hold", "apricot")}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    vertical = np.flatnonzero(cube.posts)
    # Number pillars from the front. Each course is one sixth of the exposed post.
    which = (x > 0).astype(int) + 2 * (z < 0)
    beam = np.where(abs(x) < abs(z), x, z)
    far = (abs(x) < abs(z)) & (z < 0)
    return dict(
        score=Score(),
        hero=Hero("voice", 365, 1070),
        shafts=vertical,
        course=3 * (y[vertical] + 1),
        pillar=which[vertical],
        floor=np.flatnonzero(cube.rails & (y < 0)),
        roof=np.flatnonzero(cube.rails & (y > 0)),
        beam=beam,
        far=far,
        front=z > 0.98,
        slot=which,
        tops=np.flatnonzero(cube.corners & (y > 0)),
        feet=np.flatnonzero(cube.corners & (y < 0)),
        lace=cube.diagonals,
        outer=(abs(x) + abs(z) > 2.28),
        t=0.0,
        start=0,
        kick=9.0,
        clap=9.0,
        bass=0.0,
        crown=0.0,
        light=0.0,
        flights=[],
        stack=np.array([2, 1, 0, 0]),
        next=0,
        echo=np.zeros(4),
        last=0,
        rest=False,
    )


def stone(rgb, i, tone, strength):
    on = np.flatnonzero(strength > 0.01)
    rgb[i[on]] += tone * strength[on, None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(
            hero=Hero("voice", 365, 1070),
            t=0.0,
            start=0,
            kick=9.0,
            clap=9.0,
            bass=0.0,
            crown=0.0,
            light=0.0,
            flights=[],
            stack=np.array([2, 1, 0, 0]),
            next=0,
            echo=np.zeros(4),
            last=0,
            rest=False,
        )
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt / s.span
    v["t"] += b
    if s.drop:
        v.update(start=e.beats, crown=1.0, flights=[], rest=False)
        v["stack"][:] = 6
        v["echo"][:] = 1.0
    if s.calm > 6 and s.since > 18 and not v["rest"]:
        v.update(rest=True, flights=[])
        v["stack"][:] = [1, 2, 1, 0]
    if s.drive > 0.6:
        v["rest"] = False
    n = e.beats - v["start"]
    act = (s.scene + 2 * (s.drops >= 2)) % 4
    pair = (n // 8) % 2
    landing = min(1.0, max(0.0, (11 - s.since) / 3))
    go = max(s.drive, landing)
    choir = bool(s.drops and (s.storm > 0.56 or landing))
    crown = choir or f.pad["crown"].held
    v["crown"] += (float(crown) - v["crown"]) * (1 - np.exp(-b / 1.4))
    roof = float(v["crown"])
    v["kick"] = 0.0 if e.kick or s.drop else v["kick"] + b
    v["clap"] = 0.0 if e.snap or s.drop else v["clap"] + b
    v["bass"] += (e.rumble - v["bass"]) * (1 - np.exp(-b / 0.21))
    bass = float(v["bass"])
    v["echo"] *= np.exp(-b / 0.84)
    v["light"] *= np.exp(-b / 0.42)
    sing = h.note or f.pad["raise"].pressed
    if sing:
        # A short answer behind each long phrase, always led from the front.
        col = (0, 1, 0, 1, 1, 0, 1, 0)[v["next"] % 8] ^ pair
        v["next"] += 1
        v["echo"][col] = v["light"] = 1.0
        v["last"] = col
        if choir:
            v["echo"][3 - col] = 0.85
        target = int(v["stack"][col])
        if target == 6:
            target = 1 + round(4 * float(h.pitch))
        else:
            v["stack"][col] += 1
        v["flights"] = v["flights"][-3:] + [[col, target, 0.0]]
        if v["next"] % 3 == 0:
            v["stack"][3 - col] = min(6, v["stack"][3 - col] + 1)
    for drum in v["flights"]:
        drum[2] += b * f.knob["hoist"]
    v["flights"] = [a for a in v["flights"] if a[2] < 1.85]
    # Loose marble on the temple steps. Each kick rolls the front stones
    # apart and right around the sides. The bass lifts the foundations.
    i = v["floor"]
    x = v["beam"][i]
    roll = min(1.0, v["kick"] * 1.5)
    dist = abs(x) - (0.11 + 0.8 * roll * (2 - roll))
    broken = np.cos(10 * x + 0.8 * np.sin(v["t"] * 0.71) + 2.1 * bass) > 0.39
    stone(rgb, i, c["jade"], broken * (0.33 + 0.49 * go) * (~v["far"][i]))
    stone(rgb, i, c["apricot"], (abs(dist) < 0.18) * (1 - roll**3) * (0.45 + 0.62 * go))
    i = v["feet"]
    face = v["front"][i]
    base = v["lace"][i]
    stone(rgb, i, c["clay"], base * (face | (landing > 0.55)) * (0.34 + 0.59 * bass))
    stone(rgb, i, c["apricot"], face * (~base) * (v["slot"][i] == pair) * e.thump * (0.28 + 0.29 * go))

    # Block joints stay open. The bass squeezes the joints and the
    # snare sends a line of gilding down from the cornice.
    i = v["shafts"]
    j, y = v["pillar"], v["course"]
    front = j < 2
    load = min(6.0, s.since * 3.1)
    if s.since < 2.1:
        d = abs(y - (6 - load)) if s.drops == 1 else abs(abs(y - 3) - load / 2)
    else:
        d = abs(y - (6 - 7.4 * v["clap"]))
    response = j % 2 == pair
    pos = y if act < 2 else 6 - y
    drum = np.floor(pos).astype(int)
    joint = pos - drum
    shown = (y < v["stack"][j]) | crown
    fade = np.where(front, 1.0, np.where(response, 0.16 + 0.32 * go, 0.07 + 0.45 * landing))
    if choir and s.since > 8:
        if act == 0:
            shown &= (drum + n // 2 + j) % 4 != 0
        elif act == 1:
            shown &= (abs(y - 3) < 1.35 + 1.7 * bass) | response
        elif act == 2:
            shown &= ((drum + j + n // 2) % 2 == 0) | v["outer"][i]
        else:
            shown &= (y < 3 + 2.8 * np.sin(v["t"] * 0.83 + j * 2.2)) | response
    old = (drum + 2 * j) % 3 != 1
    width = 0.34 + 0.15 * bass
    blocks = shown & (joint > 0.1) & (joint < 0.1 + width)
    accent = v["echo"][j]
    bright = (0.33 + 0.20 * go + 0.16 * landing + 0.26 * accent) * fade
    stone(rgb, i, c["marble"], blocks * old * bright)
    stone(rgb, i, c["apricot"], blocks * ~old * bright * 1.28)
    stone(rgb, i, c["clay"], (joint > 1 - 0.095 * f.knob["mortar"]) * shown * (0.4 + 0.49 * bass) * fade)
    stone(rgb, i, c["apricot"], (d < 0.62) * fade * (0.57 + 0.46 * go))
    # The lintel is missing until the drop. Later, the highest note
    # strikes its keystone and two gold replies travel outwards.
    i = v["roof"]
    x = v["beam"][i]
    centre = abs(x)
    facing = v["front"][i]
    gate = facing | ((~v["far"][i]) & (n // 16 % 2 == 1) & (v["slot"][i] % 2 == pair))
    run = abs(centre - (1 - min(1.0, 1.8 * v["clap"])))
    if s.drops >= 2:
        run = abs(centre - min(1.0, 1.8 * v["clap"]))
    seat = min(1.0, s.since * 1.7)
    piece = ((x * 3.5 + 0.5) % 1 < 0.63) | (s.since < 1.2)
    laid = centre > 1 - seat if s.drops >= 2 else x < 2 * seat - 1
    stone(rgb, i, c["apricot"], gate * piece * laid * roof * (0.65 + 0.36 * landing))
    stone(rgb, i, c["marble"], (run < 0.18) * (~v["far"][i]) * max(0.0, 1 - v["clap"]) * (0.36 + 0.24 * go))
    stone(rgb, i, c["jade"], (centre < 0.17 + 0.25 * h.level) * facing * (0.54 + 0.46 * roof))
    i = v["tops"]
    cap = v["lace"][i]
    stone(rgb, i, c["apricot"], cap * roof * (0.58 + 0.32 * bass) * (v["front"][i] | (landing > 0.1)))
    stone(rgb, i, c["marble"], (~cap) * (v["slot"][i] == pair) * e.crack * (0.24 + 0.24 * go))
    rgb *= s.light * (0.23 + 0.77 * min(1.0, max(0.0, s.togo / 10))) * (1 - 0.23 * h.shine)

    # Notes roll, pivot, rise and settle with a short bounce. During the
    # chorus a note re-lights its own course in the completed building.
    for col, target, age in v["flights"]:
        if age < 0.43:
            i = v["floor"]
            x = v["beam"][i]
            gap = x - (2 * col - 1) * age / 0.43
            stone(rgb, i, c["marble"], (abs(gap) < 0.29) * v["front"][i] * 0.9 * s.hero_light)
        else:
            a = min(1.0, (age - 0.43) / 0.87)
            up = (target + 0.5) * a * (2 - a) + 0.48 * np.sin(3.14 * a)
            i = v["shafts"]
            stone(
                rgb,
                i,
                c["marble"],
                (j == col) * (abs(y - up) < 0.54) * min(1.0, (1.85 - age) * 2.2) * s.hero_light,
            )
    i = v["shafts"]
    voice = (j == v["last"]) * (abs(y - 1 - 4 * h.pitch) < 0.6)
    stone(rgb, i, c["marble"], voice * max(v["light"], 0.83 * h.level) * s.hero_light)
    # When a stone lands under a snare hit, keep the marble visible
    # without adding the full brightness of both hits on the same rod.
    np.minimum(rgb, 0.86 + 0.1 * landing, out=rgb)
    rgb *= min(1.0, 0.2 + 3 * f.energy)
