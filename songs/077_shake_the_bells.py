"""A belfry rung by hand, the English way. Five ideas:
1. THE EIGHT: a bell hangs in every corner, and one spark waits in the next bell to ring. Each note of the riff strikes
   that bell and sends the spark racing down the frame to the next in a "plain hunt", the change-ringing pattern in
   which the order is never the same twice in a row. A rim of light flies out from the bell.
2. THE TENOR: one bell bigger than the cube. You only see where the frame cuts it: a bronze piece with two hard gold
   lips, and a pale clapper that lags behind. A drop strikes it so hard that it glows gold, then cools back to bronze.
3. THE ROPES: the posts are bell ropes with a striped red and cream sally, the woolly grip, yanked down on the beat.
4. FIRING: what ringers call it when bells go off together. Four corners that never touch, then the other four,
   while two opposite posts stand lit from end to end and change over every bar.
5. UP: a breakdown is green with age: at first only the spark, the struck bell and the tenor's outline. Then the metal
   fills in and swings higher. Every drop lands on another shape: one bell to the side, a pair leaning apart, one
   mouth up and going right over, and last two crossed bells, gold where one passes through the other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shake the Bells", "artist": "Wolfgang Gartner", "bpm": 125, "seconds": 261}
SWATCHES = {"gold": "#FFA814", "bronze": "#C22F04", "verdigris": "#0FA585", "sally": "#F00A1E", "cream": "#FFE2A8"}
KNOBS = {"swing": Knob(1.0, 0.4, 1.4), "rims": Knob(1.0, 0.0, 1.5)}
PADS = {"toll": Pad("fire", "gold")}
SCENES = {1: ("swing", "ropes", "across", "pair"), 2: ("pair", "ropes", "across", "over"),
          3: ("over", "fire", "cross", "ropes"), 4: ("cross", "pulls", "fire", "cross")}  # eight bars each, by drop
TENORS = ("swing", "across", "pair", "over", "cross")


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
    even = np.prod(np.sign(c), axis=1) > 0  # four corners, no two on the same edge
    far = np.linalg.norm(xyz[None] - c[:, None], axis=2).astype(np.float32)
    return {"fours": (far[even].min(axis=0), far[~even].min(axis=0)), "fire": np.zeros(2), "strike": 0.0, "fill": 1.0,
            "kind": "swing", "from": round_[0], "dash": 1.0, "xyz32": xyz.astype(np.float32), "polar": polar, "hero": Hero("lead", 340, 1300), "score": Score(), "at": Place(cube), "xyz": xyz, "c": c,
            "order": [round_[i] for i in hunt()], "posts": posts, "side": side.argmin(axis=0),
            "is_post": np.array(cube.posts) | (side.min(axis=0) < 0.12), "far": far,
            "ring": np.zeros(8), "place": 0, "rims": [], "pull": np.zeros(4), "beats": 0.0, "last": 0, "amp": 0.3,
            "big": 0.0, "ropes": 0.0, "old": 0.0, "slam": 0.0, "hush": 0.0,
            "toll": 0.0, "toll_at": np.zeros(len(xyz), bool), "stand": np.zeros(2)}


def tenor(f, rgb, g, angle, clap, across, pivot, mask, power, old, wide=0.36, heat=0.0, cold="bronze"):
    """The great bell, seen where the frame cuts it. Angles from hanging straight down. Gives back where its metal is."""
    c = f.colour
    here, reach = g["polar"][across, pivot]
    angle, clap, power = float(angle), float(clap), float(power)
    off = np.abs((here - angle + np.pi) % (2 * np.pi) - np.pi)
    body = (off < wide) * mask
    lip = np.clip(2.2 - 1.4 * np.abs(off - wide) * reach / (0.10 + 0.05 * g["slam"]), 0, 1) * mask
    swing = np.abs((here - clap + np.pi) % (2 * np.pi) - np.pi) * reach
    metal = (c[cold] * (1 - heat) + c["gold"] * heat) * (1 - old) + c["verdigris"] * 0.7 * old
    rgb += metal * (body * power * g["fill"] * ((0.6 if cold == "bronze" else 0.95) + 0.4 * heat - 0.35 * old))[:, None]
    edge = (c["gold"] * (1 - heat) + c["cream"] * heat) * (1 - old) + c["verdigris"] * old
    rgb += edge * (lip * power * (0.45 + 0.65 * g["fill"]))[:, None]
    rgb += c["cream"] * (np.clip(2.2 - 1.4 * swing / 0.10, 0, 1) * mask * power * (0.5 + 0.5 * g["fill"]))[:, None]
    return body


def along(g, a, b, u):
    """A point on the way from corner a to corner b along the frame: up or down last, like a rope."""
    here, there = g["c"][a].copy(), g["c"][b]
    axes = [k for k in (0, 2, 1) if here[k] != there[k]]
    left = u * len(axes)
    for k in axes:
        here[k] += (there[k] - here[k]) * min(1.0, max(0.0, left))
        left -= 1
    return here


def render(f, rgb):
    g, c, dt = f.state, f.colour, f.dt
    h, at = g["hero"], g["at"]
    s = g["score"].follow(f, h)
    ear, step = s.ear, dt / s.span
    if f.discontinuity:
        g["rims"].clear()
        g["ring"][:] = g["pull"][:] = g["fire"][:] = 0
        g["dash"] = 1.0
    alive = min(1.0, 4 * f.energy)

    def ease(name, to, up, down=None):  # times in beats
        g[name] += (to - g[name]) * (1 - np.exp(-step / (up if to > g[name] else down or up)))

    # The swing runs on a clock of its own that leans towards the beat
    g["beats"] += step + ((f.audio.beat - g["beats"] + 0.5) % 1 - 0.5) * min(1.0, 3 * step)
    if s.drop:  # a drop is one enormous stroke, so the bell is at the end of its swing
        g["beats"], g["slam"] = 0.0, 1.0
        g["rims"].clear()
    p = g["beats"]
    storm = s.storm > 0.5
    mode = SCENES[min(max(s.drops, 1), 4)][int(s.scene) % 4] if storm else ""
    calm = s.drive < 0.5 and not storm
    build = float(np.clip(1 - s.togo / 32, 0, 1)) if s.togo < 90 else ear.lift
    ease("old", float(calm) * (1 - build), 3, 0.5)
    ease("amp", (0.28 + 0.8 * build if calm else 1.0) * f.knob["swing"], 2, 2)
    if calm or mode in TENORS:
        g["kind"] = mode or "swing"
    kind = g["kind"]
    ease("big", 1.0 if calm or mode in TENORS else 0.0, 0.5, 0.4)
    ease("ropes", 1.0 if not calm and (not storm or mode in ("ropes", "pulls")) else 0.0, 0.5)
    # In a breakdown the bell is an outline for seven bars, then its metal fills in, sooner if a drop is coming
    ease("fill", float(np.clip(max((s.calm - 28) / 16, 1.6 * build - 0.3), 0, 1)) if calm else 1.0, 2, 0.3)
    if s.drop:
        g["big"], g["fill"], g["old"], g["amp"] = 1.0, 1.0, 0.0, f.knob["swing"]
    g["slam"] *= np.exp(-step / 1.2)
    g["ring"] *= np.exp(-step / 0.55)
    g["pull"] *= np.exp(-step / 0.5)
    g["fire"] *= np.exp(-step / 0.9)
    g["strike"] *= np.exp(-step / 0.6)

    # --- the tenor -----------------------------------------------------------------
    turn = np.cos(np.pi * p / 2)  # over and back in four beats
    late = np.cos(np.pi * (p - 0.35) / 2)
    over = kind in ("over", "cross")  # full circle
    across = 2 if kind == "across" else 0
    pivot, everywhere = (0.0 if over else 1.3), np.ones(at.n, bool)
    if over:  # up to the balance, a wait, and round
        angle, clap = np.pi * np.sin(np.pi / 2 * turn), np.pi * np.sin(np.pi / 2 * late)
    else:
        angle, clap = g["amp"] * turn, (g["amp"] + 0.3 * (not calm)) * late
    if g["big"] > 0.02:
        power = g["big"] * alive * (0.8 if calm else 1.0)
        heat = max(min(1.0, 2.2 * g["slam"]), 0.0 if calm else 0.5 * g["strike"])
        swell = (0.55 if over else 0.32) * min(1.0, 1.5 * g["slam"])  # the later drops open widest
        if kind == "pair":  # one on each side, always against each other
            tenor(f, rgb, g, angle, clap, 0, pivot, at.z > 0.75, power, 0.0, 0.42 + swell, heat)
            tenor(f, rgb, g, -angle, -clap, 0, pivot, at.z < -0.75, power, 0.0, 0.42 + swell, heat)
        elif kind == "cross":  # a bronze bell and a red one at right angles: one hangs while the other is balanced
            turn2, late2 = np.sin(np.pi * p / 2), np.sin(np.pi * (p - 0.35) / 2)
            one = tenor(f, rgb, g, angle, clap, 0, 0.0, everywhere, power, 0.0, 0.40 + swell, heat)
            two = tenor(f, rgb, g, np.pi * np.sin(np.pi / 2 * turn2), np.pi * np.sin(np.pi / 2 * late2), 2, 0.0,
                        everywhere, power, 0.0, 0.40 + swell, 0.35 * heat, "sally")
            both = one * two > 0
            rgb[both] = (c["gold"] * 0.6 + c["cream"] * 0.4) * power
        else:
            tenor(f, rgb, g, angle, clap, across, pivot, everywhere, power, g["old"], (0.46 if over else 0.36) + swell, heat)
    stroke = int(np.floor(p / 2))
    toll = f.pad["toll"].pressed
    if stroke != g["last"] or toll or s.drop:
        g["last"], g["strike"] = stroke, 1.0
        if alive > 0.3 and (g["big"] > 0.5 and (storm or build > 0.3) or toll or s.drop):
            spot = np.zeros(3)
            spot[across], spot[1] = 1.3 * np.sign(turn), 1.3 if over else -0.2
            g["rims"].append([0.0, np.linalg.norm(g["xyz"] - spot, axis=1), 1.0 if s.drop or toll else 0.5])

    if toll:  # the pad: a whole side of the frame rings gold at once, whatever else is on
        g["toll"], g["toll_at"] = 1.0, g["xyz"][:, across] * (1 if turn >= 0 else -1) > 1.0
    g["toll"] *= np.exp(-step / 1.0)

    # Two opposite ropes held taut for a bar, then the other two: a firing hangs on them, and a build climbs them
    taut = 1.0 if mode == "fire" else 0.0 if storm else float(np.clip(3 * build - 0.8, 0, 1)) if calm else 0.5 + 0.5 * build
    for i in (0, 1):
        g["stand"][i] += ((taut if int(p // 4) % 2 == i else 0.0) - g["stand"][i]) * (1 - np.exp(-step / 0.25))
        if g["stand"][i] > 0.03:
            post = g["is_post"] & (g["side"] % 2 == i)
            top = 1.4 if storm else -1.3 + 2.7 * (0.45 + 0.55 * build)
            v = float(g["stand"][i]) * alive
            rgb += c["bronze"] * (post * (at.y < top) * v * 0.9)[:, None]
            rgb += c["gold"] * (post * (np.abs(at.y - top) < 0.12) * v)[:, None]

    # --- the ropes -----------------------------------------------------------------
    if ear.beat and s.drive > 0.4:
        g["pull"][(0, 2, 1, 3)[ear.beats % 4]] = 1.0
        g["fire"][ear.beats % 2] = 1.0
        if storm and mode != "pulls":  # two ringers at once, on opposite ropes
            g["pull"][(2, 0, 3, 1)[ear.beats % 4]] = 1.0
    if g["ropes"] > 0.02:
        pull = g["pull"][g["side"]]
        lie = at.y - (0.35 - 1.05 * pull)
        grip = (np.abs(lie) < (0.45 if storm else 0.27)) * g["is_post"]
        stripe = (lie * 5.5) % 1.0 < 0.5
        lit = grip * ((0.2 if storm else 0.10) + 1.0 * pull) * g["ropes"] * alive
        rgb += c["sally"] * (lit * stripe)[:, None] + c["cream"] * (lit * ~stripe * 0.75)[:, None]
        rope = g["is_post"] * (lie > 0.27) * pull * g["ropes"] * alive
        rgb += c["bronze"] * (rope * (0.9 if storm else 0.45))[:, None]

        if mode == "pulls":  # by now each rope rings the bell at its top
            for i, corner in enumerate(g["posts"]):
                v = g["pull"][i]
                if v > 0.12:
                    d = g["far"][corner] - (0.3 + 1.0 * v)
                    solid, rim = d < 0, np.abs(d) < 0.07
                    rgb += c["gold"] * (solid * v * alive)[:, None] + c["cream"] * (rim * v * alive)[:, None]

    # --- firing: four corners, then the other four --------------------------------------
    if mode == "fire":
        for d, v, metal in zip(g["fours"], g["fire"], ("gold", "sally")):
            if v > 0.15:
                size = 0.35 + 0.75 * v
                rgb += c[metal] * ((d < size) * min(1.0, 1.3 * v) * alive)[:, None]
                rgb += c["cream"] * ((np.abs(d - size) < 0.06) * v * alive)[:, None]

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
        g["from"], g["dash"] = bell, 0.0  # and the spark is off to the next one
        if not storm and not calm or mode in ("ropes", "pulls") or g["place"] % 4 == 0:  # with the tenor swinging, one in four sends a rim
            g["rims"].append([0.0, g["far"][bell], 0.5 if calm else 0.85])
    g["rims"] = [r for r in g["rims"][-3:] if r[0] < 1.9]
    ringing = g["ring"].max()
    metal = c["gold"] * (1 - g["old"]) + c["verdigris"] * g["old"]
    glow, white = np.zeros(at.n, np.float32), np.zeros(at.n, np.float32)
    if ringing > 0.02:
        rgb *= 1 - (0.2 if s.since < 2 else 0.45) * min(1.0, ringing) * h.level
        for i in np.flatnonzero(g["ring"] > 0.04):
            v = float(g["ring"][i])
            hum = g["far"][i] < 0.30 + 0.22 * v
            glow[hum] += v
            white[hum] += 0.8 * v**3
    for r in g["rims"]:
        r[0] += step
        edge = np.clip(2.2 - 1.4 * np.abs(r[1] - 2.0 * r[0] - 0.4) / (0.05 + 0.07 * r[2]), 0, 1)
        glow += edge * float(r[2] * np.exp(-r[0] / 1.1) * f.knob["rims"])
    # The spark: it runs with a tail, then waits in the bell that rings next
    g["dash"] = min(1.0, g["dash"] + step / 0.6)
    goal = g["order"][g["place"] % len(g["order"])]
    tail = (0.0,) if g["dash"] >= 1 else (0.0, 0.07, 0.14, 0.21, 0.28)
    lit = np.zeros(at.n, np.float32)
    shine = max(alive, 0.25) * (1.0 if g["dash"] < 1 else 0.55)
    for i, lag in enumerate(tail):
        gap = g["xyz32"] - along(g, g["from"], goal, max(0.0, g["dash"] - lag)).astype(np.float32)
        near = np.einsum("ij,ij->i", gap, gap) < (0.17 - 0.015 * i) ** 2
        np.maximum(lit, near * (1 - 0.17 * i), out=lit)
    rgb += metal * (glow * ring_light)[:, None] + c["cream"] * ((white + lit * shine) * ring_light)[:, None]
    if g["toll"] > 0.03:
        v = float(g["toll"])
        rgb *= (1 - v * g["toll_at"])[:, None]
        rgb += (c["gold"] * (1 - v**3) + c["cream"] * v**3) * (g["toll_at"] * v)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
