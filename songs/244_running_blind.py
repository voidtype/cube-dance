"""Two runners carry torches through pitch black, and the dark is a thing that hunts them.

Four ideas. FOOTFALLS: a runner is a hot point with a small hard pool of torchlight, moving in strides,
leaving prints that go cold behind it. THE TRIP: in the blackout one torch falls down a post, hits the
floor on the drop, and its fire bursts out over the frame with the dark right behind, eating it.
THE FRONT: from then on the dark has a hard violet lip. The bass growl makes it lunge, and the survivor
runs ahead in a shrinking wedge of firelight, striped by the shadows of legs. THE SEARCH: in the breakdown
the fallen torch is an ember breathing in one corner while a thin cold beam looks for it.
From the second drop both are up and run opposite ways, and where their two beams cross the frame goes white.
Each drop is its own accident: one torch blazes up the three edges of its corner; then two torches, orange
and mint, burn towards each other and go white where they meet; then the runners collide in one white sheet
through two posts that splits and is thrown apart. Late on the dark is a solid, a tumbling violet block
hunting a pack of runners. Every bass note is a stamp: a hard ring of sparks running away along the truss.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, inside, skin, turned

API = 1
CROWD_TURN = 1  # its best side faces the crowd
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
    pts = corner[list(LAP)]
    edges = []
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):  # each leg of the lap: its lights, and how far along they are
        u = np.clip((xyz - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        near = np.flatnonzero(np.linalg.norm(xyz - a - u[:, None] * (b - a), axis=1) < 0.3)
        edges.append((near, u[near]))
    posts = [np.flatnonzero((np.abs(xyz[:, 0] - x) < 0.3) & (np.abs(xyz[:, 2] - z) < 0.3))
             for x in corner[:, 0][[corner[:, 0].argmin(), corner[:, 0].argmax()]]
             for z in corner[:, 2][[corner[:, 2].argmin(), corner[:, 2].argmax()]]]
    return {"edges": edges, "posts": posts, "hero": Hero("bass", 60, 300), "score": Score(), "at": Place(cube), "xyz": xyz, "cols": tuple(np.ascontiguousarray(v) for v in xyz.T), "lap": corner[list(LAP)],
            "corner": corner, "down": corner[down], "from_down": np.linalg.norm(xyz - corner[down], axis=1),
            "from_up": np.linalg.norm(xyz + corner[down], axis=1),
            "run": 0.0, "push": 0.0, "lunge": 0.0, "prints": [], "turn": 0.0, "look": 0.0, "burst": 99.0,
            "legs": 0.0, "side": 0, "stamps": [], "stamped": 9.0, "pack": 0.0, "tumble": 0.0,
            "split": (xyz @ np.array([corner[down][0], 0, -corner[down][2]], np.float32)) / 1.84, "flick": cube.rng.random(64)}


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


def on_ring(turn, y):
    """A point on the square frame at this way round."""
    a = turn * TAU
    p = np.array([np.cos(a), 0, np.sin(a)], np.float32)
    p *= 1.25 / np.abs(p).max()
    p[1] = y
    return p


def accident(drops):
    """Which way the runners go down: 0 one torch, 1 both torches, 2 head on."""
    return 0 if drops <= 1 else 1 + drops % 2


def render(f, rgb):
    s, c, g, h = f.state, f.colour, f.state["at"], f.state["hero"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, f.dt / sc.span
    if f.discontinuity:
        s["prints"].clear()
        s["stamps"].clear()
        s["burst"] = 99.0
    way = 0 if f.freeze else -1 if f.reverse else 1
    growl = min(1.3, h.level * f.knob["growl"])
    storm = sc.storm if sc.drops else 0.0

    # Strides: a shove on every beat, then a glide
    s["push"] = 1.0 if ear.beat else s["push"] * np.exp(-beats / 0.3)
    pace = (0.13 + 0.55 * s["push"]) * (0.35 + 0.65 * sc.drive) * f.knob["stride"]
    s["run"] = (s["run"] + way * beats * pace) % 8
    s["pack"] = (s["pack"] + way * beats * pace * 1.6) % 8  # its own counter, so a wrap never makes them jump
    if h.note:
        s["lunge"] = 1.0
    s["lunge"] *= np.exp(-beats / 0.45)
    s["legs"] += way * beats * (0.25 + 0.9 * s["push"])
    s["turn"] = (s["turn"] + way * beats * (0.05 + 0.13 * s["push"]) * f.knob["stride"]) % 1.0
    s["tumble"] = (s["tumble"] + way * beats * (0.05 + 0.13 * s["push"]) * f.knob["stride"] * 1.7) % 1.0
    s["look"] += way * beats * (0.06 + 0.12 * ear.lift)
    if sc.drop or f.pad["trip"].pressed:
        s["burst"] = 0.0
        s["prints"].clear()
        s["stamps"].clear()
    else:
        s["burst"] += beats
    flick = 0.82 + 0.18 * s["flick"][int(f.t * 9) % 64]
    first = on_lap(s, s["run"])
    second = on_lap(s, s["run"] - 1.35)

    calm = float(np.clip(sc.calm / 6, 0, 1)) if sc.opened >= 8 or sc.drops else 0.0
    quiet = 1 - storm

    # --- Before the trip: two torches and the prints they leave --------------------------------
    if quiet > 0.02 and calm < 0.98:
        alone = sc.drops >= 3 or not sc.drops and sc.opened < 32  # one sets out, and only one comes home
        if ear.beat:
            s["side"] = 0 if alone else s["side"] ^ 1
            s["prints"] = s["prints"][-9:] + [[(first, second)[s["side"]].copy(), 0.0, s["side"]]]
        for p in s["prints"]:
            p[1] += beats
        v = quiet * (1 - calm)
        for spot, age, who in s["prints"]:
            if age < 9:
                add(rgb, v * 0.55 * (1 - age / 9) ** 1.5 * inside(gap(s, spot) - 0.13, 0.02), c[("lip", "blood")[who]])
        size = 0.42 + 0.30 * growl + 0.12 * s["push"]
        for p, name in ((first, "flare"), (second, "torch"))[:1 if alone else 2]:
            d = gap(s, p)
            add(rgb, v * 0.8 * flick * pool(d, size), c[name])
            add(rgb, v * inside(d - 0.11, 0.03), c["white"])
        # The leg being run burns solid from its corner up to the runner, a line that draws itself
        for u, name in ((s["run"], "flare"), (s["run"] - 1.35, "torch"))[:1 if alone else 2]:
            lights, along = s["edges"][int(np.floor(u)) % 8]
            rgb[lights[along < u % 1.0]] += v * 0.5 * c[name]
        # The dark closes behind them with every growl, seen only by its lip
        back = on_lap(s, s["run"] - 2.6 + 0.5 * s["lunge"])
        ahead = second - back
        ahead = ahead / (np.linalg.norm(ahead) + 1e-6)
        if sc.opened > 32 or sc.drops:
            add(rgb, v * (0.25 + 0.75 * s["lunge"]) * skin((s["xyz"] - back) @ ahead, 0.06), c["lip"])

    # --- The search -----------------------------------------------------------------------------
    if quiet * calm > 0.02:
        v = quiet * calm
        s["breath"] = (s.get("breath", 0.0) + beats / 8) % 1.0
        breath = 0.5 + 0.5 * np.sin(s["breath"] * TAU)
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
        v = storm * float(np.clip((s["burst"] - 2.6) * 2, 0, 1))
        act = int(sc.scene)
        both = sc.drops >= 2
        late = sc.drops >= 3
        hunted = act % 3 == 0 if late else not both and act % 6 == 3
        scene = (0, 2, 1)[act % 3] if late else act % 3
        stamp = s["lap"][0]
        runner = None
        if hunted:
            # The dark is a solid now, tumbling after them. A torch inside it burns white
            a = s["turn"] * TAU
            heart = np.array([0.95 * np.cos(a), 0.55 * np.sin(1.5 * a), 0.95 * np.sin(a)], np.float32)
            block = box(turned(s["xyz"], s["tumble"] * TAU, 0.5, 0.35 + a, heart), 0.95, 0.75, 0.95) - 0.12 * s["lunge"]
            bars = np.sin((g.x + g.y + g.z) * 8 - s["legs"] * TAU) > 0.1
            add(rgb, v * (0.25 + 0.6 * s["lunge"]) * bars * (block < 0), c["blood"])
            add(rgb, v * skin(block, 0.11), c["lip"])
            pack = 5 if late else 2
            for k in range(pack):  # every other one is running the wrong way
                p = on_lap(s, (s["pack"] * (1 if k % 2 == 0 else -1) + k * 8 / pack) % 8)
                d = gap(s, p)
                torch = pool(d, 0.52 + 0.3 * growl + 0.1 * s["push"])
                add(rgb, v * flick * torch, c[("torch", "flare")[k % 2]])
                add(rgb, v * np.maximum(torch > 0.02, 0) * (block < 0), c["white"])
                add(rgb, v * inside(d - 0.15, 0.03), c["white"])
                if k == s["side"]:
                    stamp = p
                if k == 0 and not both:
                    runner = p
        elif both and scene != 1:
            # Opposite ways round, one high, one low. Each beam alone is dim: together they blaze.
            a = s["turn"] * TAU
            p1 = np.array([1.3 * np.cos(a), 1.25, 1.3 * np.sin(a)], np.float32)
            p2 = np.array([1.3 * np.cos(-a + 1), -1.25, 1.3 * np.sin(-a + 1)], np.float32)
            stamp = (p1, p2)[s["side"]]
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
            runner = None if both else on_ring(lead, 0)
            behind = (lead - g.around) % 1.0
            length = 0.46 - 0.18 * s["lunge"] if scene == 0 else 0.27 - 0.10 * s["lunge"]
            stamp = on_ring(lead + 0.5 * (scene == 2 and s["side"]), (1.25, -1.25)[s["side"]])
            lit = behind < length
            other = np.zeros_like(lit)
            if scene == 2:  # two halves of the frame, two wedges, half a lap apart
                behind = np.where(g.y > 0, behind, (behind + 0.5) % 1.0)
                lit = behind < length
                other = g.y < 0
                if act % 6 == 5:  # next time round the lower one turns and they cross twice a lap
                    behind = np.where(g.y > 0, behind, (lead + g.around) % 1.0)
                    lit = behind < length
                    stamp = on_ring((lead, -lead)[s["side"]], (1.25, -1.25)[s["side"]])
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
            up = -1 if act % 6 == 4 and not both else 1  # next time round it's the roof that comes down
            over = up * g.y - tilt - level
            if both:
                over = np.abs(g.y - tilt) - 0.15 - 0.55 * s["lunge"]  # now it opens from the middle
            stripe = np.sin((g.x * np.sin(a) - g.z * np.cos(a)) * 9 + s["legs"] * TAU) > 0.0
            add(rgb, v * 0.85 * flick * (over > 0) * stripe, c["blood"])
            add(rgb, v * skin(over, 0.09), c["lip"])
            p = np.array([-1.3 * np.cos(a), 1.3 * up, -1.3 * np.sin(a)], np.float32)
            stamp = p
            runner = None if both else p
            d = gap(s, p)
            add(rgb, v * pool(d, 0.75 + 0.35 * growl), c["torch"])
            add(rgb, v * inside(d - 0.2, 0.03), c["white"])
        if runner is not None:  # whoever is running sets the nearest post alight; the dark holds the one across
            here = 2 * int(runner[0] > 0) + int(runner[2] > 0)
            for post, light in ((3 - here, (0.5 + 0.4 * s["lunge"]) * c["lip"]), (here, 0.9 * c["white"])):
                rgb[s["posts"][post]] = rgb[s["posts"][post]] * (1 - v) + v * light
        # Every growl is a stamp of the foot: hard sparks run away from it along the truss
        s["stamped"] += beats
        if h.note and s["stamped"] > 0.4:
            s["stamped"] = 0.0
            s["side"] ^= 1
            s["stamps"] = s["stamps"][-2:] + [[np.array(stamp), 0.0]]
        for ring in s["stamps"]:
            ring[1] += beats
            if ring[1] < 1.8:
                far = 0.25 + 2.3 * (1 - np.exp(-ring[1] / 1.0))
                add(rgb, v * (1 - ring[1] / 1.8) ** 0.7 * skin(gap(s, ring[0]) - far, 0.12), c["white" if both else "flare"])
        if not both:  # the fallen torch gutters in its corner
            add(rgb, v * (0.3 + 0.7 * s["push"]) * pool(s["from_down"], 0.38), c["torch"])

    rgb *= sc.light

    # --- The trip: fire out of the fallen torch, with the dark a stride behind ------------------
    b = s["burst"]
    if b < 4.5:
        how = accident(sc.drops)
        leap = float(np.clip((b - 0.8) / 1.1, 0, 1))  # one beat of solid light, then it runs
        dark = float(np.clip((b - 1.0) / 3.0, 0, 1)) ** 1.2
        if how == 2:
            # Head on: a sheet through two posts, torn in half and thrown to the other two
            d = np.abs(s["split"])
            fire, dark = 0.85 + 1.2 * leap, 2.1 * dark - 0.1
            shell = (d < fire) & (d > dark)
            if b > 0.95:
                shell &= np.sin(g.y * 10 + np.sign(s["split"]) * b * 6) > -0.3
            mint = shell & (s["split"] > 0)
            rgb[shell] += c["torch"]
            rgb[mint] = c["flare"]
            rgb[shell & (d < 0.16) & (b < 1.6)] = c["white"]
        else:
            low, high = s["from_down"], s["from_up"]
            fire = 2.5 + 1.2 * leap if how else 2.62 + 2.0 * leap
            if how:  # the far torch starts smaller, so the first beat is lopsided, then they meet
                high = high + 0.55 - 0.3 * leap
            d = np.minimum(low, high) if how else low
            dark = (3.9 if how else 4.8) * dark - 0.1
            shell = (d < fire) & (d > dark)
            if b > 0.95:
                shell &= np.sin(d * 11 - b * 5) > -0.3
            hot = np.clip((d - dark) / max(fire - dark, 0.1) * 1.6 + 0.25, 0, 1)[:, None]
            rgb += shell[:, None] * (c["blood"] * (1 - hot) + c["torch"] * hot)
            if how:
                rgb[shell & (high < low)] = c["flare"]
                rgb[shell & (np.maximum(low, high) < fire)] = c["white"]
            else:
                rgb[shell & (d < 0.75) & (b < 1.6)] = c["white"]
        if b < 3:
            add(rgb, skin(d - fire, 0.14), c["white"])
        add(rgb, skin(d - dark, 0.11), c["lip"])
    # The fall itself, alone in the blackout
    late = 2.0 if sc.calm > 8 else 1.0
    if sc.togo < late and sc.since > 19:
        go = (1 - sc.togo / late) ** 2
        p = s["down"].copy()
        how = accident(sc.drops + 1)
        if how == 2:  # two torches about to meet at the top of one post
            p = np.array([-p[0], 1.3, -p[2]], np.float32)
            falls = [p * np.array([1, 1, 2 * go - 1]), p * np.array([2 * go - 1, 1, 1])]
        else:
            p[1] *= 2 * go - 1
            falls = [p, -p][:1 + how]
        for k, p in enumerate(falls):
            d = gap(s, p)
            add(rgb, 0.8 * inside(d - 0.22, 0.03), c[("torch", "flare")[k]])
            add(rgb, inside(d - 0.1, 0.02), c["white"])
    if f.pad["lights out"].held:
        # Nothing left but one torch, still running, in a hard violet ring
        d = gap(s, first)
        rgb[:] = 0
        add(rgb, inside(d - 0.55, 0.03), c["torch"])
        add(rgb, inside(d - 0.2, 0.03), c["white"])
        add(rgb, skin(d - 0.8, 0.08), c["lip"])
    np.clip(rgb, 0, 1, out=rgb)
