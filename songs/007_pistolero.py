"""A duel at dusk. Two gunslingers stand on opposite posts, one rust red, one cold teal, and never leave them.

The guitar is the gunfire: every note is a shot from one of them, a muzzle flash and a tracer
racing the rails to the other, low notes along the floor, high ones over the rooftops, middle ones
glancing up an empty post. They take turns, so a fast run is crossfire.
The intro is the stare: two dim figures, a glint of spurs, one pace per beat. In a breakdown the sun
sinks down an empty post, a pocket watch ticks round the top square, and the two shadows creep along
the floor until they touch. Then black. At the drop both draw at once: the bullets meet at the two
empty posts, which burst from floor to sky. The fight goes through a six-shooter that empties a
chamber a beat and spins to reload, ricochets, and a line in the dust pushed to and fro.
From the second drop the town is burning too.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pistolero", "artist": "Juno Reactor", "bpm": 140.98, "seconds": 377}
SWATCHES = {"rust": "#ff2a08", "teal": "#08c4b4", "sun": "#ff9a14", "bone": "#fff0d2", "dusk": "#5a1488"}
KNOBS = {"gunfire": Knob(1.0, 0.2, 1.5), "dust": Knob(1.0, 0, 1.5)}
PADS = {"draw": Pad("fire", "bone"), "shoot": Pad("fire", "sun")}

# Corners: red stands on 0 (feet) and 2 (hat), teal on 5 and 7. 1-3 and 4-6 are the empty posts.
FEET, HAT = (0, 5), (2, 7)
WAYS = {  # by height, then shooter, then which way round
    0: (((0, 1, 5), (0, 4, 5)), ((5, 4, 0), (5, 1, 0))),
    1: (((0, 1, 3, 7), (0, 4, 6, 7)), ((5, 4, 6, 2), (5, 1, 3, 2))),
    2: (((2, 3, 7), (2, 6, 7)), ((7, 6, 2), (7, 3, 2))),
}


def _path(cube, stops):
    legs = [cube.route(a, b) for a, b in zip(stops, stops[1:])]
    idx, along = np.concatenate([i for i, _ in legs]), np.concatenate([p + n for n, (_, p) in enumerate(legs)])
    idx, first = np.unique(idx, return_index=True)  # each light once, so plain indexing adds up
    return idx, along[first].astype(np.float32)


def setup(cube):
    at = Place(cube)
    for name in ("x", "y", "z", "up", "around", "gaps", "lane", "grain"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    post = {c: at.post & (at.gaps[:, [c, c + 2]].min(axis=1) < 0.56) for c in (0, 1, 4, 5)}
    for c in post:  # include the corner pieces' own uprights
        cx, _, cz = np.sign(cube.corner_xyz[c])
        post[c] = post[c] | ((np.abs(at.x - cx) < 0.13) & (np.abs(at.z - cz) < 0.13))
    # A standing figure: boots, a gap, a gun belt, a coat, a gap, and a hat brim along the top
    up = at.up
    shape = 0.9 * (up < 0.09) + 0.35 * ((up > 0.13) & (up < 0.40)) + 1.0 * ((up > 0.43) & (up < 0.50))
    shape = shape + 0.55 * ((up > 0.53) & (up < 0.84))
    body = [(post[FEET[i]] * shape + 0.9 * (at.gaps[:, HAT[i]] < 0.17) * (up > 0.93)).astype(np.float32)
            for i in (0, 1)]
    who = [np.flatnonzero(part) for part in body]
    empty = np.flatnonzero(post[1] | post[4])
    # Flashes round each corner, near enough to matter
    def blaze(size):
        near = [np.flatnonzero(at.gaps[:, c] < 3.5 * size) for c in range(8)]
        return [(idx, np.exp(-at.gaps[idx, c] / size)) for c, idx in enumerate(near)]
    return {
        "who": who, "shape": [part[idx] for part, idx in zip(body, who)], "town": empty,
        # Between shots only the hat brim, the gun belt and the boots catch the light
        "kit": [idx[(up[idx] < 0.09) | (up[idx] > 0.93) | (np.abs(up[idx] - 0.465) < 0.035)] for idx in who],
        "spark": blaze(0.08), "muzzle": blaze(0.10), "spur": blaze(0.07), "red": at.x + at.z < 0,
        "floor": np.flatnonzero(at.up < 0.07), "roof": np.flatnonzero(at.up > 0.93),
        "shell": np.flatnonzero(up > 0.93),
        "hero": Hero("lead", 290, 1400), "score": Score(), "at": at,
        "post": post, "prints": np.flatnonzero((up < 0.07) & ~at.post),
        "side": ((at.x + at.z) / 2).astype(np.float32),
        "paths": {(h, w, r): _path(cube, WAYS[h][w][r]) for h in WAYS for w in (0, 1) for r in (0, 1)},
        "shadow": [_path(cube, (0, 4)), _path(cube, (5, 4))],
        "rail": ~at.post & ~cube.corners, "rim": up > 0.93, "crowd": 9.0, "hush": 1.0,
        "shots": [], "stray": [], "turn": 0, "aim": np.zeros(2), "hit": np.zeros(2), "step": 0,
        "stomp": np.zeros(2), "draw": 9.0, "line": 0.0, "shade": 0.0, "sun": 0.0, "tick": 0, "ticked": 9.0,
        "was": 0.0, "spin": 0.0, "duck": 0.0, "gap": 9.0,
    }


def tracer(rgb, path, gone, tint, bone, power, tail=0.55):
    """A white-hot bullet with a short, hard streak behind it. The rest of the rail stays dark."""
    idx, along = path
    behind = gone - along
    seen = np.flatnonzero((behind > 0) & (behind < tail))
    idx, behind = idx[seen], behind[seen]
    streak = (1 - 0.6 * behind / tail) * power
    head = (behind < 0.13) * (1.2 * power)
    rgb[idx] += np.outer(streak, tint) + np.outer(head, bone)


def paint(rgb, idx, amount, tint):
    """Add one colour to some of the lights."""
    rgb[idx] += np.outer(amount, tint)


def render(f, rgb):
    v, c, at, k = f.state, f.colour, f.state["at"], f.knob
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    b = dt / s.span
    if f.discontinuity:
        v["shots"].clear(), v["stray"].clear()
        v.update(draw=9.0, line=0.0, shade=0.0, sun=0.0, duck=0.0)
    alive = min(1.0, 3 * f.energy)
    who = (c["rust"], c["teal"])
    calm, storm, burning = 1 - s.drive, s.storm, s.drops >= 2
    fade = lambda beats: np.exp(-b / beats)
    ease = lambda now, to, beats: now + (to - now) * (1 - np.exp(-b / beats))
    v["aim"] *= fade(0.9); v["hit"] *= fade(0.45); v["stomp"] *= fade(0.4)
    v["draw"] += b; v["ticked"] += b; v["gap"] += b
    phase = f.audio.beat
    if phase < v["was"] - 0.5 and alive > 0.3:  # the beat is counted even when no drum plays it
        v["tick"] += 1
        v["ticked"] = 0.0
    v["was"] = phase
    if s.drop or f.pad["draw"].pressed:
        v["draw"], v["line"] = 0.0, 0.0
        v["shots"].clear(), v["stray"].clear()
    if ear.beat and s.drive > 0.4:
        v["step"] += 1
        v["stomp"][v["step"] % 2] = 1.0
    order = (2, 3, 0, 1) if burning else (0, 1, 2, 3)
    scene = order[s.scene % 4]

    # --- the two of them, always there --------------------------------------------------
    for i in (0, 1):
        glow = 0.75 * v["aim"][i] ** 1.5
        glow *= 1 - 0.85 * min(1.0, v["hit"][i])  # a hit staggers him: he goes dark
        paint(rgb, v["who"][i], v["shape"][i] * (glow * alive), who[i])
        paint(rgb, v["kit"][i], np.full(len(v["kit"][i]), 0.45 * alive), who[i])
        idx, near = v["spur"][FEET[i]]
        paint(rgb, idx, near * (0.7 * v["stomp"][i] * s.drive), c["bone"])

    # --- the stare: pacing it out, away from the middle of the floor --------------------
    bare = s.drive * (1 - storm)
    if bare > 0.02:
        pace = (v["step"] % 8 + 0.5) / 8
        idx = v["floor"]
        mark = np.exp(-np.square((np.abs(v["side"][idx]) - pace) / 0.07)) * (bare * (0.25 + 0.85 * v["stomp"].max()))
        for i in (0, 1):
            paint(rgb, idx, mark * (v["red"][idx] == (i == 0)), who[i])
        if s.opened >= 32 or s.drops:  # the shutters bang on the backbeat
            shut = v["rim"] & v["rail"] & (np.abs(np.where(v["step"] // 2 % 2, at.x, at.z)) > 0.9)
            rgb += c["dusk"] * (shut * bare * v["stomp"][0] * 0.9)[:, None]

    # --- dusk: the sun goes down, the shadows reach for each other, the watch ticks -----
    late = float(np.clip(s.calm / 40, 0, 0.8)) if s.togo > 32 else float(np.clip(1 - (s.togo - 2) / 34, 0, 1))
    v["shade"] = ease(v["shade"], late * (s.calm > 2), 2.5)
    v["sun"] = ease(v["sun"], calm * alive * (s.calm > 2), 3.0 if s.calm > 2 else 0.8)
    if v["sun"] > 0.02:
        sun, shade = v["sun"], v["shade"]
        level = 1.0 - 1.9 * shade
        far = np.sqrt(np.square(at.x + 1) + np.square(at.z - 1) + np.square(at.y - level))
        disc = (far < 0.6)
        rgb += (c["sun"] * (1 - 0.5 * shade) + c["rust"] * 0.5 * shade) * (disc * 0.7 * sun)[:, None]
        for i in (0, 1):
            idx, along = v["shadow"][i]
            reach = 0.08 + 0.94 * shade
            lit = np.clip((reach - along) * 14, 0, 1) * (0.35 + 0.35 * along / reach)
            tip = np.exp(-np.square((along - reach) / 0.05))
            paint(rgb, idx, lit * sun, c["dusk"])
            paint(rgb, idx, tip * (0.9 * sun), who[i])
        hand = 0.5 - np.abs((at.around[v["roof"]] - v["tick"] / 16) % 1.0 - 0.5)
        paint(rgb, v["roof"], (hand < 0.022) * (sun * (0.15 + 0.6 * np.exp(-v["ticked"] / 0.3))), c["bone"])

    # --- the fight ----------------------------------------------------------------------
    v["spin"] = ease(v["spin"], (ear.beats - s._began) if v["step"] else 0, 0.10)
    if storm > 0.05 and v["draw"] > 1.2:
        n = (ear.beats - s._began) % 8
        if scene in (0, 3):  # the line in the dust: each side's ground, and who is winning it
            edge = v["side"] - 0.6 * v["line"]
            for i, way in ((0, -1), (1, 1)):  # stripes of boot prints marching at the enemy
                idx = v["prints"][edge[v["prints"]] * way > 0]
                foot = (v["side"][idx] * 5 + way * (v["step"] % 10) * 0.5) % 1.0 < 0.22
                paint(rgb, idx, foot * (storm * k["dust"] * (0.3 + 0.4 * ear.thump)), who[i])
            idx = np.flatnonzero(np.abs(edge) < 0.045)  # a thin sheet standing across the cube
            paint(rgb, idx, np.full(len(idx), storm * (0.6 + 0.4 * ear.thump)), c["sun"])
        if scene == 1 or scene == 3 and burning:  # the six-shooter: a chamber a beat, then reload
            loose = n >= 6
            turn = f.t / s.span * 0.75 if loose else v["spin"] / 6
            shell = v["shell"]
            slot = (at.around[shell] + turn % 1.0) * 6 % 6
            lit = np.abs(slot % 1 - 0.5) < 0.24
            left = lit & (slot >= (0 if loose else n + 1))
            now = lit & (slot.astype(int) == n) if not loose else np.zeros(len(shell), bool)
            paint(rgb, shell, left * (storm * (0.6 if loose else 0.5)), c["sun"])
            paint(rgb, shell, now * (storm * 0.8 * np.exp(-1.8 * phase)), c["bone"])
        if (ear.snap or ear.beat and scene == 2) and v["gap"] > 0.4:  # a ricochet: corner to corner
            v["gap"], stop = 0.0, [FEET[v["step"] % 2]]
            for turn in f.cube.rng.permutation([4, 2, 1, 4]):
                stop.append(stop[-1] ^ int(turn))
            v["stray"] = v["stray"][-2:] + [[0.0, _path(f.cube, stop), stop, v["step"] % 2]]
    if burning and storm > 0.05:  # the town has caught fire behind them
        lick = 0.10 + 0.16 * ear.rumble + 0.28 * ear.thump
        idx, now = v["town"], f.t % 1000
        flame = np.clip((lick + 0.10 * np.sin(7 * now + 40 * at.lane[idx]) - at.up[idx]) * 9, 0, 1)
        flame *= (0.55 + 0.45 * np.sin(11 * now - 24 * at.up[idx] + 30 * at.grain[idx])) * storm * 0.9
        paint(rgb, idx, flame * (1 - at.up[idx]), c["rust"])
        paint(rgb, idx, flame * at.up[idx] * 2, c["sun"])
    for one in v["stray"]:
        one[0] += b * 3.2
        power = 0.75 * np.clip(6 - one[0], 0, 1)
        tracer(rgb, one[1], one[0], c["sun"], c["bone"], power, 0.3)
        for n, corner in enumerate(one[2][1:], 1):  # it sparks where it glances off
            if one[0] > n:
                idx, near = v["spark"][corner]
                paint(rgb, idx, near * (0.9 * np.exp(-(one[0] - n) / 0.7)), c["sun"])
    v["stray"] = [one for one in v["stray"] if one[0] < 6]
    v["line"] *= fade(12)

    # --- the draw: two bullets that meet at the empty posts --------------------------------
    d = v["draw"]
    v["duck"] = ease(v["duck"], h.shine, 0.3)
    # Hands hover over the holsters: a held breath before a chorus, even with the drums still going
    v["hush"] = ease(v["hush"], 0.10 if s.togo < 2.5 and s.since > 20 else 1.0, 0.35 if s.togo < 3 else 0.08)
    rgb *= (1 - (0.45 + 0.2 * calm) * v["duck"]) * s.light * v["hush"]
    if d < 7:
        rgb *= float(np.clip((d - 0.8) / 1.5, 0.06, 1))
        fly = d / 0.5  # half a beat to the empty posts
        for i in (0, 1):
            flare = np.exp(-d / 0.5)
            paint(rgb, v["who"][i], v["shape"][i] * flare, who[i] * 1.2)
            for corner in (FEET[i], HAT[i]):
                paint(rgb, v["muzzle"][corner][0], v["muzzle"][corner][1] * flare, c["bone"])
            if fly < 1.0:
                for high in (0, 2):
                    for way in (0, 1):
                        idx, along = v["paths"][high, i, way]
                        near = along <= 1.0
                        tracer(rgb, (idx[near], along[near]), fly, who[i], c["bone"], 1.2, 0.45)
        if fly >= 1.0:
            e = d - 0.5
            burst = np.exp(-e / 1.3)
            idx = v["town"]
            split = np.abs(at.up[idx] - 0.5) - 0.42 * min(1.0, e / 0.35)  # a crack opens floor to sky
            paint(rgb, idx, (split < 0) * burst, c["sun"])
            paint(rgb, idx, (np.abs(split) < 0.07) * burst, c["bone"])
            # shrapnel flies back along the rails, red one way and teal the other
            gap = np.minimum(np.hypot(at.x + 1, at.z - 1), np.hypot(at.x - 1, at.z + 1)) / 2
            idx = np.flatnonzero(np.abs(gap - 0.5 * e) < (0.05 if burning else 0.08))
            for i in (0, 1):
                paint(rgb, idx, (v["red"][idx] == (i == 0)) * (1.3 * np.exp(-e / 3)), who[i])
            if burning:  # and once the town is alight, a second wave of it chases the first
                idx = np.flatnonzero(np.abs(gap - 0.5 * (e - 1)) < 0.05)
                paint(rgb, idx, np.full(len(idx), 1.1 * np.exp(-e / 3)), c["sun"])

    # --- the guitar: every note is a shot --------------------------------------------------
    v["crowd"] += b
    if h.note and v["crowd"] > 0.22 or f.pad["shoot"].pressed:
        me, v["crowd"] = v["turn"] % 2, 0.0
        height = 0 if h.pitch < 0.30 else 1 if h.pitch < 0.55 else 2
        v["shots"] = v["shots"][-3:] + [[0.0, me, height, v["turn"] // 2 % 2, False]]
        v["aim"][me] = 1.0
        v["line"] = float(np.clip(v["line"] + (0.22 if me == 0 else -0.22), -1, 1))
        v["turn"] += 1
    loud = k["gunfire"] * s.hero_light * alive * (0.25 + 0.75 * v["hush"])
    for shot in v["shots"]:
        shot[0] += b
        age, me, height, way, landed = shot
        idx, along = path = v["paths"][height, me, way]
        length = 3 if height == 1 else 2
        gone = age * (2.8 if storm > 0.4 else 2.0)
        muzzle = (FEET if height < 2 else HAT)[me]
        near, flash = v["muzzle"][muzzle]
        paint(rgb, near, flash * (loud * f.size * np.exp(-age / 0.45)), c["bone"] * 1.1 + who[me] * 0.4)
        tracer(rgb, path, gone, who[me] * 1.15, c["bone"], loud * np.clip((length + 1.6 - gone) / 1.2, 0, 1), 0.42)
        if gone > length and not landed:
            shot[4] = True
            v["hit"][1 - me] = 1.0
    v["shots"] = [x for x in v["shots"] if x[0] < 2.2]
    for i in (0, 1):  # a held note keeps the gun up
        held = h.level * h.on * (v["turn"] % 2 != i)
        if held:
            paint(rgb, v["who"][i], v["shape"][i] * (held * 0.7 * loud), who[i] + c["bone"] * 0.2)
    f.light("draw", c["bone"], 0.2 + 0.8 * v["shade"])
