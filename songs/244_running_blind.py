"""Two runners carry torches through pitch black, and the dark is a thing that hunts them.

Four ideas. FOOTFALLS: a runner is a hot point with a small hard pool of torchlight, moving in strides,
leaving prints that go cold behind it. THE TRIP: in the blackout one torch falls down a post, hits the
floor on the drop, and its fire bursts out over the frame with the dark right behind, eating it.
THE FRONT: from then on the dark has a hard violet lip. The bass growl makes it lunge, and the survivor
runs ahead in a shrinking wedge of firelight, striped by the shadows of legs. THE SEARCH: in the breakdown
the fallen torch is an ember breathing in one corner while a thin cold beam looks for it.
From the second drop both are up and run opposite ways, and where their two beams cross the frame goes white.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Running Blind - Vici Remix", "artist": "Noisia, Vici", "bpm": 171.91, "seconds": 262}
SWATCHES = {"torch": "#ff9a1f", "blood": "#ff2408", "flare": "#62ffd0", "lip": "#7a1cff", "white": "#fff0d8"}
KNOBS = {"stride": Knob(1.0, 0.3, 2.0), "growl": Knob(1.0, 0.0, 1.6)}
PADS = {"trip": Pad("fire", "blood"), "lights out": Pad("hold", "lip")}
TAU = 2 * np.pi
# A run that visits every corner and comes home, each leg one edge
LAP = (0, 1, 3, 2, 6, 7, 5, 4)
FALLEN = 4  # where the torch lies


def setup(cube):
    corner = np.asarray(cube.corner_xyz, np.float32)
    xyz = np.asarray(cube.xyz, np.float32)
    down = int(FALLEN if corner[FALLEN][1] < 0 else FALLEN ^ 2)
    return {"hero": Hero("bass", 60, 300), "score": Score(), "at": Place(cube), "xyz": xyz, "cols": tuple(np.ascontiguousarray(v) for v in xyz.T), "lap": corner[list(LAP)],
            "corner": corner, "down": corner[down], "from_down": np.linalg.norm(xyz - corner[down], axis=1),
            "from_up": np.linalg.norm(xyz + corner[down], axis=1),
            "run": 0.0, "push": 0.0, "lunge": 0.0, "prints": [], "turn": 0.0, "look": 0.0, "burst": 99.0,
            "legs": 0.0, "side": 0, "flick": cube.rng.random(64)}


def on_lap(s, u):
    i = int(np.floor(u))
    a, b = s["lap"][i % 8], s["lap"][(i + 1) % 8]
    return a + (b - a) * (u - i)


def gap(s, p):
    x, y, z = s["cols"]
    return np.sqrt((x - float(p[0])) ** 2 + (y - float(p[1])) ** 2 + (z - float(p[2])) ** 2)


def add(rgb, amount, colour):
    """Most lights are off, so only touch the lit ones."""
    lit = np.flatnonzero(amount > 0.004)
    rgb[lit] += amount[lit, None] * colour


def pool(d, r):
    """Torchlight: hard at the rim, hot in the middle."""
    return inside(d - r, 0.03) * np.clip(1.05 - 0.75 * d / r, 0.0, 1)


def beam(s, p, to, spread):
    """How far each light is outside a cone from p towards to."""
    d = to - p
    d = d / (np.linalg.norm(d) + 1e-6)
    x, y, z = (col - float(o) for col, o in zip(s["cols"], p))
    along = x * float(d[0]) + y * float(d[1]) + z * float(d[2])
    off = np.sqrt(np.maximum(x * x + y * y + z * z - along**2, 0))
    return np.where(along > 0, off - spread * along - 0.04, 9.0)


def render(f, rgb):
    s, c, g, h = f.state, f.colour, f.state["at"], f.state["hero"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, f.dt / sc.span
    if f.discontinuity:
        s["prints"].clear()
        s["burst"] = 99.0
    way = 0 if f.freeze else -1 if f.reverse else 1
    growl = min(1.3, h.level * f.knob["growl"])
    storm = sc.storm if sc.drops else 0.0

    # Strides: a shove on every beat, then a glide
    s["push"] = 1.0 if ear.beat else s["push"] * np.exp(-beats / 0.3)
    pace = (0.13 + 0.55 * s["push"]) * (0.35 + 0.65 * sc.drive) * f.knob["stride"]
    s["run"] = (s["run"] + way * beats * pace) % 8
    if h.note:
        s["lunge"] = 1.0
    s["lunge"] *= np.exp(-beats / 0.45)
    s["legs"] += way * beats * (0.25 + 0.9 * s["push"])
    s["turn"] = (s["turn"] + way * beats * (0.05 + 0.13 * s["push"]) * f.knob["stride"]) % 1.0
    s["look"] += way * beats * (0.06 + 0.12 * ear.lift)
    if sc.drop or f.pad["trip"].pressed:
        s["burst"] = 0.0
        s["prints"].clear()
    else:
        s["burst"] += beats
    flick = 0.82 + 0.18 * s["flick"][int(f.t * 9) % 64]
    first = on_lap(s, s["run"])
    second = on_lap(s, s["run"] - 1.35)

    calm = float(np.clip(sc.calm / 6, 0, 1)) if sc.opened >= 8 or sc.drops else 0.0
    quiet = 1 - storm

    # --- Before the trip: two torches and the prints they leave --------------------------------
    if quiet > 0.02 and calm < 0.98:
        if ear.beat:
            s["side"] ^= 1
            s["prints"] = s["prints"][-9:] + [[(first, second)[s["side"]].copy(), 0.0, s["side"]]]
        for p in s["prints"]:
            p[1] += beats
        v = quiet * (1 - calm)
        for spot, age, who in s["prints"]:
            if age < 9:
                add(rgb, v * 0.55 * (1 - age / 9) ** 1.5 * inside(gap(s, spot) - 0.13, 0.02), c[("lip", "blood")[who]])
        size = 0.42 + 0.30 * growl + 0.12 * s["push"]
        for p, name in ((first, "flare"), (second, "torch")):
            d = gap(s, p)
            add(rgb, v * 0.8 * flick * pool(d, size), c[name])
            add(rgb, v * inside(d - 0.11, 0.03), c["white"])
        # The dark closes behind them with every growl, seen only by its lip
        back = on_lap(s, s["run"] - 2.6 + 0.5 * s["lunge"])
        ahead = second - back
        ahead = ahead / (np.linalg.norm(ahead) + 1e-6)
        if sc.opened > 32 or sc.drops:
            add(rgb, v * (0.25 + 0.75 * s["lunge"]) * skin((s["xyz"] - back) @ ahead, 0.06), c["lip"])

    # --- The search -----------------------------------------------------------------------------
    if quiet * calm > 0.02:
        v = quiet * calm
        breath = 0.5 + 0.5 * np.sin(f.t / sc.span * TAU / 8)
        add(rgb, v * (0.35 + 0.4 * breath) * pool(s["from_down"], 0.35 + 0.25 * breath + 0.35 * growl), c["blood"])
        seeker = -s["down"] + 0  # the far corner, up high
        a = s["look"] * TAU
        miss = 1.5 * (1 - 0.8 * ear.lift)
        to = s["down"] + np.array([np.sin(a) * miss, 0.9 + 0.9 * np.sin(0.61 * a), np.cos(1.37 * a) * miss], np.float32)
        d = beam(s, seeker, to, 0.17)
        add(rgb, v * 0.75 * inside(d, 0.03), c["flare"])
        add(rgb, v * inside(gap(s, seeker) - 0.16, 0.03), c["white"])

    # --- The chase ------------------------------------------------------------------------------
    if storm > 0.02:
        v = storm * float(np.clip((s["burst"] - 2.8) * 2, 0, 1))
        scene = int(sc.scene) % 3
        both = sc.drops >= 2
        if both and scene != 1:
            # Opposite ways round, one high, one low. Each beam alone is dim: together they blaze.
            a = s["turn"] * TAU
            p1 = np.array([1.3 * np.cos(a), 1.25, 1.3 * np.sin(a)], np.float32)
            p2 = np.array([1.3 * np.cos(-a + 1), -1.25, 1.3 * np.sin(-a + 1)], np.float32)
            wide = 0.28 + 0.22 * growl + 0.08 * s["push"]
            t1, t2 = (p2, p1) if scene == 0 else (-p1, -p2)
            d1, d2 = beam(s, p1, t1, wide), beam(s, p2, t2, wide)
            add(rgb, v * 0.55 * flick * inside(d1), c["flare"])
            add(rgb, v * 0.75 * flick * inside(d2), c["torch"])
            add(rgb, v * (0.5 + 0.5 * s["lunge"]) * inside(np.maximum(d1, d2)), c["white"])
            add(rgb, v * (0.3 + 0.7 * s["lunge"]) * skin(np.minimum(d1, d2) - 0.12, 0.05), c["lip"])
        elif scene != 1:
            # Round the cube: firelight only between the runner and the front behind
            lead = s["turn"]
            behind = (lead - g.around) % 1.0
            length = 0.40 - 0.20 * s["lunge"] if scene == 0 else 0.24 - 0.10 * s["lunge"]
            lit = behind < length
            other = np.zeros_like(lit)
            if scene == 2:  # two halves of the frame, two wedges, half a lap apart
                behind = np.where(g.y > 0, behind, (behind + 0.5) % 1.0)
                lit = behind < length
                other = g.y < 0
            fan = np.arctan2(g.y * 1.3 - 0.2, behind * 6 + 0.15)
            legs = np.sin(fan * 7 + s["legs"] * TAU) > -0.25
            fade = np.clip(1 - 0.75 * behind / length, 0, 1)
            fire = lit * legs * flick * (0.5 + 0.5 * growl)
            hue = np.where(other[:, None], c["flare"], c["torch"]) * fade[:, None] + c["blood"] * (1 - fade[:, None])
            rgb += (v * fire)[:, None] * hue
            add(rgb, v * (behind < 0.022), c["white"])
            add(rgb, v * (0.45 + 0.55 * s["lunge"]) * (np.abs(behind - length) < 0.016), c["lip"])
        else:
            # The floor goes: the dark rises, tilted, and the runner is pinned under the roof
            a = s["turn"] * TAU
            tilt = 0.55 * (g.x * np.cos(a) + g.z * np.sin(a))
            level = 0.05 + 0.75 * s["lunge"] - 0.25 * growl
            over = g.y - tilt - level
            if both:
                over = np.abs(g.y - tilt) - 0.15 - 0.55 * s["lunge"]  # now it opens from the middle
            stripe = np.sin((g.x * np.sin(a) - g.z * np.cos(a)) * 9 + s["legs"] * TAU) > 0.0
            add(rgb, v * 0.85 * flick * (over > 0) * stripe, c["blood"])
            add(rgb, v * skin(over, 0.09), c["lip"])
            p = np.array([-1.3 * np.cos(a), 1.3, -1.3 * np.sin(a)], np.float32)
            d = gap(s, p)
            add(rgb, v * pool(d, 0.75 + 0.35 * growl), c["torch"])
            add(rgb, v * inside(d - 0.2, 0.03), c["white"])
        if not both:  # the fallen torch gutters in its corner
            add(rgb, v * (0.3 + 0.7 * s["push"]) * pool(s["from_down"], 0.38), c["torch"])

    rgb *= sc.light

    # --- The trip: fire out of the fallen torch, with the dark a stride behind ------------------
    b = s["burst"]
    if b < 5:
        fire = 0.9 + 4.6 * (1 - np.exp(-b / 1.3))
        dark = 5.2 * np.clip((b - 0.6) / 3.4, 0, 1) ** 1.4 - 0.1
        # Later on both torches go down, one on the floor and one under the roof, and the fires meet
        d = np.minimum(s["from_down"], s["from_up"]) if sc.drops >= 2 else s["from_down"]
        hot = np.clip((d - dark) / max(fire - dark, 0.1), 0, 1)[:, None]
        shell = (d < fire) & (d > dark)
        ribs = np.sin(d * 11 - b * 5) > -0.2
        rgb += (shell * ribs * 0.9)[:, None] * (c["blood"] * (1 - hot) + c["torch"] * hot)
        add(rgb, skin(d - fire, 0.12) * (b < 3), c["white"])
        add(rgb, skin(d - dark, 0.11), c["lip"])
    # The fall itself, alone in the blackout
    if sc.togo < 2 and sc.calm > 8:
        p = s["down"].copy()
        p[1] = -p[1] + 2 * p[1] * (1 - sc.togo / 2) ** 2
        d = gap(s, p)
        add(rgb, 0.8 * inside(d - 0.22, 0.03), c["torch"])
        add(rgb, inside(d - 0.1, 0.02), c["white"])
    if f.pad["lights out"].held:
        rgb *= inside(gap(s, first) - 0.4, 0.03)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
