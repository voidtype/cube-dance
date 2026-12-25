"""A belfry rung by hand, the English way. Four ideas:
1. THE EIGHT: a bell hangs in every corner. Each note of the riff rings the next one in a "plain hunt", the
   change-ringing pattern in which the order is never the same twice in a row, and its gold rim flies out along the frame.
2. THE TENOR: one bell bigger than the cube hangs from the top. You only see where the frame cuts it: a bronze piece
   with two hard gold lips, sliding along the floor and up the posts as it swings, and a pale clapper that lags behind
   and strikes at the end of each swing.
3. THE ROPES: the posts are bell ropes with a striped red and cream sally, the woolly grip, yanked down on the beat.
4. UP: in a breakdown the tenor barely sways, green with age. A build swings it higher. The first drops swing it
   side to side and then as a pair in opposition. Later drops ring it full circle: balanced mouth up, then right over.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shake the Bells", "artist": "Wolfgang Gartner", "bpm": 125, "seconds": 261}
SWATCHES = {"gold": "#FFA814", "bronze": "#C22F04", "verdigris": "#0FA585", "sally": "#F00A1E", "cream": "#FFE2A8"}
KNOBS = {"swing": Knob(1.0, 0.4, 1.4), "rims": Knob(1.0, 0.0, 1.5)}
PADS = {"toll": Pad("fire", "gold")}


def hunt():
    """Sixteen rows of plain hunt on eight bells: neighbours swap, then the inner neighbours do."""
    row, rows = list(range(8)), []
    for i in range(16):
        rows += row
        for j in range(i % 2, 7, 2):
            row[j], row[j + 1] = row[j + 1], row[j]
    return rows


def setup(cube):
    c = np.asarray(cube.corner_xyz)
    turn = np.arctan2(c[:, 2], c[:, 0])
    round_ = sorted(range(8), key=lambda i: (c[i, 1] < 0, turn[i]))  # treble at the top, round and down
    posts = [i for i in round_ if c[i, 1] > 0]
    xyz = np.array(cube.xyz)
    flat = xyz[:, [0, 2]]
    side = np.stack([np.linalg.norm(flat - c[i][[0, 2]], axis=1) for i in posts])
    polar = {(a, v): (np.arctan2(xyz[:, a], v - xyz[:, 1]).astype(np.float32),
                      np.maximum(np.hypot(xyz[:, a], v - xyz[:, 1]), 0.4).astype(np.float32)) for a in (0, 2) for v in (0.0, 1.3)}
    return {"polar": polar, "hero": Hero("lead", 340, 1300), "score": Score(), "at": Place(cube), "xyz": xyz, "c": c,
            "order": [round_[i] for i in hunt()], "posts": posts, "side": side.argmin(axis=0),
            "is_post": np.array(cube.posts) | (side.min(axis=0) < 0.12), "far": np.linalg.norm(xyz[None] - c[:, None], axis=2),
            "ring": np.zeros(8), "place": 0, "rims": [], "pull": np.zeros(4), "beats": 0.0, "last": 0, "amp": 0.3,
            "big": 0.0, "ropes": 0.0, "old": 0.0, "slam": 0.0, "hush": 0.0}


def tenor(f, rgb, g, angle, clap, across, pivot, mask, power, old, wide=0.36):
    """The great bell, seen where the frame cuts it. Angles from hanging straight down."""
    c = f.colour
    here, reach = g["polar"][across, pivot]
    angle, clap, power = float(angle), float(clap), float(power)
    off = np.abs((here - angle + np.pi) % (2 * np.pi) - np.pi)
    body = (off < wide) * mask
    lip = np.clip(1.5 - np.abs(off - wide) * reach / (0.10 + 0.06 * g["slam"]), 0, 1) * mask
    swing = np.abs((here - clap + np.pi) % (2 * np.pi) - np.pi) * reach
    metal = c["bronze"] * (1 - old) + c["verdigris"] * 0.7 * old
    rgb += metal * (body * power * (0.6 - 0.35 * old))[:, None]
    rgb += (c["gold"] * (1 - old) + c["verdigris"] * old) * (lip * power * 1.1)[:, None]
    rgb += c["cream"] * (np.clip(1.6 - swing / 0.10, 0, 1) * mask * power)[:, None]


def render(f, rgb):
    g, c, dt = f.state, f.colour, f.dt
    h, at = g["hero"], g["at"]
    s = g["score"].follow(f, h)
    ear, step = s.ear, dt / s.span
    if f.discontinuity:
        g["rims"].clear()
        g["ring"][:] = g["pull"][:] = 0
    alive = min(1.0, 4 * f.energy)

    def ease(name, to, up, down=None):  # times in beats
        g[name] += (to - g[name]) * (1 - np.exp(-step / (up if to > g[name] else down or up)))

    # The swing runs on a clock of its own that leans towards the beat
    g["beats"] += step + ((f.audio.beat - g["beats"] + 0.5) % 1 - 0.5) * min(1.0, 3 * step)
    if s.drop:  # a drop is one enormous stroke, so the bell is at the end of its swing
        g["beats"], g["slam"] = 0.0, 1.0
        g["rims"].clear()
    p = g["beats"]
    storm, scene = s.storm > 0.5, int(s.scene) % 4
    calm = s.drive < 0.5 and not storm
    over = storm and scene != 3 and (s.drops >= 3 or s.drops == 2 and scene == 2)  # full circle
    build = float(np.clip(1 - s.togo / 32, 0, 1)) if s.togo < 90 else ear.lift
    ease("old", float(calm) * (1 - build), 3, 0.5)
    ease("amp", (0.28 + 0.8 * build if calm else 1.0) * f.knob["swing"], 2, 2)
    ease("big", 1.0 if calm or storm and scene != 1 else 0.0, 1.0, 0.7)
    ease("ropes", 1.0 if not calm and (not storm or scene == 1) else 0.0, 0.7)
    g["slam"] *= np.exp(-step / 1.2)
    g["ring"] *= np.exp(-step / 0.55)
    g["pull"] *= np.exp(-step / 0.5)

    # --- the tenor -----------------------------------------------------------------
    turn = np.cos(np.pi * p / 2)  # over and back in four beats
    late = np.cos(np.pi * (p - 0.35) / 2)
    across = 2 if scene == 2 and storm else 0
    pivot, everywhere = (0.0 if over else 1.3), np.ones(at.n, bool)
    if over:  # up to the balance, a wait, and round
        angle, clap = np.pi * np.sin(np.pi / 2 * turn), np.pi * np.sin(np.pi / 2 * late)
    else:
        angle, clap = g["amp"] * turn, (g["amp"] + 0.3 * (not calm)) * late
    if g["big"] > 0.02:
        power = g["big"] * alive * (0.8 if calm else 1.0)
        if storm and scene == 3:  # a pair, one on each side, always against each other
            tenor(f, rgb, g, angle, clap, 0, pivot, at.z > 0.75, power, 0.0, 0.42)
            tenor(f, rgb, g, -angle, -clap, 0, pivot, at.z < -0.75, power, 0.0, 0.42)
        else:
            tenor(f, rgb, g, angle, clap, across, pivot, everywhere, power, g["old"], (0.55 if over else 0.36) + 0.3 * g["slam"])
    stroke = int(np.floor(p / 2))
    toll = f.pad["toll"].pressed
    if stroke != g["last"] or toll or s.drop:
        g["last"] = stroke
        if alive > 0.3 and (g["big"] > 0.5 and (storm or build > 0.3) or toll or s.drop):
            spot = np.zeros(3)
            spot[across], spot[1] = 1.3 * np.sign(turn), 1.3 if over else -0.2
            g["rims"].append([0.0, np.linalg.norm(g["xyz"] - spot, axis=1), 1.0 if s.drop or toll else 0.5])

    # --- the ropes -----------------------------------------------------------------
    if ear.beat and s.drive > 0.4:
        g["pull"][(0, 2, 1, 3)[ear.beats % 4]] = 1.0
        if storm:  # two ringers at once, on opposite ropes
            g["pull"][(2, 0, 3, 1)[ear.beats % 4]] = 1.0
    if g["ropes"] > 0.02:
        pull = g["pull"][g["side"]]
        lie = at.y - (0.35 - 1.05 * pull)
        grip = (np.abs(lie) < (0.45 if storm else 0.27)) * g["is_post"]
        stripe = (lie * 5.5) % 1.0 < 0.5
        lit = grip * (0.10 + 1.0 * pull) * g["ropes"] * alive
        rgb += c["sally"] * (lit * stripe)[:, None] + c["cream"] * (lit * ~stripe * 0.75)[:, None]
        rope = g["is_post"] * (lie > 0.27) * pull * g["ropes"] * alive
        rgb += c["bronze"] * (rope * (0.9 if storm else 0.45))[:, None]

    # The ringers hold their breath for the last beat and a half
    if not s.drop and s.togo < 1.5:
        g["hush"] = min(1.0, g["hush"] + step * 8)
    else:
        g["hush"] = max(0.0, g["hush"] - step * (30 if s.since < 1 else 2))
    rgb *= s.light * (1 - g["hush"])
    ring_light = s.hero_light * (1 - g["hush"])

    # --- the eight and their rims, on top --------------------------------------------
    if h.note:
        bell = g["order"][g["place"] % len(g["order"])]
        g["place"] += 1
        g["ring"][bell] = 1.0
        if not storm or scene == 1 or g["place"] % 4 == 0:  # with the tenor swinging, one in four sends a rim
            g["rims"].append([0.0, g["far"][bell], 0.5 if calm else 0.85])
    g["rims"] = [r for r in g["rims"][-3:] if r[0] < 1.9]
    ringing = g["ring"].max()
    if ringing > 0.02:
        rgb *= 1 - 0.45 * min(1.0, ringing) * h.level
        for i in np.flatnonzero(g["ring"] > 0.02):
            v = g["ring"][i]
            hum = g["far"][i] < 0.30 + 0.22 * v
            rgb += (c["gold"] * v + c["cream"] * 0.7 * v**4) * (hum * ring_light)[:, None]
    for r in g["rims"]:
        r[0] += step
        edge = np.clip(1.6 - np.abs(r[1] - 2.0 * r[0] - 0.4) / (0.05 + 0.07 * r[2]), 0, 1)
        rgb += c["gold"] * (edge * r[2] * np.exp(-r[0] / 1.1) * f.knob["rims"] * ring_light)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
