"""The cube is a room, and it falls onto its side. There is always a floor: a shallow pool of rust-red
light with a hard surface. When gravity turns ninety degrees the pool swings over, slops past level and
settles on what used to be a wall, and every loose thing in the room drops along the edges to join it.

The bass is the hero: each growl stands an acid-yellow girder up from whatever is the floor now, as tall
as the sound is open, and it topples back when the note lets go. So the same riff is drawn upright, then
lying on its side, then hanging. The kick bounces a bright hoop off the floor, on a true falling curve.
Intro: half a pale horizon, then one floor edge and one weight bouncing on one post.
Breakdown: no gravity. Two slabs of blue and rust roll through each other and burn pale where they cross.
Before a drop the floor drains away. Drop: a slumped block of acid slams onto the new floor and sinks into it,
throwing a white ring to the far wall. In the chorus a big blue crate falls from wall to wall as the room rolls.
Second drop: gravity splits, half the room lands on the ceiling, and a second crate goes round the other
way, so the two pass through each other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "06. Black Sun Empire - Sideways (feat. Illy Emcee) (Optiv & BTK Remix)", "artist": "",
        "bpm": 174, "seconds": 324}
SWATCHES = {"rust": "#ff2a08", "acid": "#d9ff1a", "chalk": "#e4ecff", "steel": "#2b55d8"}
KNOBS = {"girders": Knob(1.0, 0, 1.4), "pool": Knob(1.0, 0.3, 2.0)}
PADS = {"tip": Pad("fire", "acid"), "float": Pad("hold", "steel")}
DOTS = 8
X, Y, Z = np.eye(3)
# Which way is down next: a room rolling over one side, then end over end
ROLL = ([-Y, X, Y, -X], [-Y, Z, Y, -Z])


def setup(cube):
    at = Place(cube)
    u = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    rails = []  # for each axis, which of its four edges a light is on, or 4 for none
    for axis in range(3):
        p, q = (j for j in range(3) if j != axis)
        on = (np.abs(u[:, p]) > 0.68) & (np.abs(u[:, q]) > 0.68)
        # numbered so that 0, 1, 2, 3 goes round, and 0 and 2 are opposite
        a, b = u[:, p] > 0, u[:, q] > 0
        rails.append(np.where(on, np.where(a, np.where(b, 2, 1), np.where(b, 3, 0)), 4))
    rng = cube.rng
    corner = np.sign(cube.corner_xyz[np.arange(DOTS) % 8]) * 0.93
    return {"hero": Hero("bass", 60, 420), "score": Score(), "u": u, "cols": u.T.copy(), "rails": rails,
            "was": -Y, "down": -Y, "tip": 9.0, "roll": 0, "step": 0, "count": 0,
            "tall": np.zeros(5, np.float32), "drop_speed": np.zeros(5), "rail": 0, "shake": 0.0,
            "boom": 9.0, "crate": np.array([-0.85, -0.85, 0.6]), "twin": np.array([0.85, -0.85, 0.6]),
            "fell": 0.0, "exact": cube.xyz.T.astype(np.float32), "landed": True,
            "hop": 9.0, "spin": 0.0, "teeter": 0.0, "crash": 0.0, "crack": 0.0,
            "dot": corner.copy(), "speed": np.zeros((DOTS, 3)), "drag": 0.7 + 0.6 * rng.random(DOTS),
            "drift": rng.integers(0, 3, DOTS), "way": rng.choice([-1, 1], DOTS)}


def add(rgb, colour, much):
    """Most lights are off, so only touch the ones that aren't."""
    lit = np.flatnonzero(much > 0.004)
    rgb[lit] += colour * much[lit, None].astype(np.float32)


def tip_over(s, roll=None):
    """Gravity turns ninety degrees, about one side of the room or the other."""
    path = ROLL[s["roll"] if roll is None else roll]
    here = [i for i, d in enumerate(path) if np.dot(d, s["down"]) > 0.9]
    if roll is not None and here:
        s["roll"] = roll
    if not here:
        path = ROLL[s["roll"]]
        here = [i for i, d in enumerate(path) if np.dot(d, s["down"]) > 0.9] or [3]
    s["was"], s["down"], s["tip"] = s["down"], path[(here[0] + 1) % 4], 0.0


def render(f, rgb):
    s, c, u = f.state, f.colour, f.state["u"]
    h, ear = s["hero"], s["score"].ear
    if f.discontinuity:
        s["tall"][:], s["speed"][:], s["tip"], s["hop"], s["crash"] = 0, 0, 9.0, 9.0, 0.0
        s["boom"], s["landed"], s["fell"] = 9.0, True, 0.0
    sc = s["score"].follow(f, h)
    beats = 0.0 if f.freeze else f.dt / sc.span
    alive = min(1.0, 4 * f.energy)
    split = sc.drops >= 2 and sc.storm > 0.5 and (sc.drive > 0.4 or sc.since < 4)
    act = 3 if sc.drops else min(3, sc.opened // 32)
    adrift = sc.calm > 6 and alive > 0.1 or f.pad["float"].held

    # --- when the room goes over
    if ear.beat and sc.drive > 0.4:
        s["count"] += 1
        s["hop"] = 0.0
    storming = sc.storm > 0.6
    every = (4, 8, 4, 2)[sc.scene % 4] if storming else 16
    due = ear.beat and sc.drive > 0.4 and sc.since > 3 and (ear.beats - sc._began) % every == 0
    if sc.drop or due or f.pad["tip"].pressed:
        tip_over(s, sc.scene // 2 % 2 if storming else None)
        s["landed"] = False
        if sc.drop or f.pad["tip"].pressed:
            s["tip"], s["boom"] = 0.9, 0.0  # it's over already: the first thing you see is the landing
            s["crash"] = 1.0
            s["speed"] += -4.0 * s["down"]  # everything jumps, then falls
    s["tip"] += beats
    s["boom"] += beats
    if not s["landed"] and s["tip"] >= 0.9:
        s["landed"] = True
        s["crash"] = max(s["crash"], 0.45 * sc.storm)
    s["hop"] += beats
    s["crash"] *= np.exp(-beats / 2.5)
    s["crack"] = 1.0 if ear.snap else s["crack"] * np.exp(-beats / 0.35)

    # The way down right now: it swings like a fall, faster and faster, then slops about
    q = s["tip"] / 0.9
    turn = q * q if q < 1 else 1 + 0.30 * np.exp(-(q - 1) / 1.1) * np.sin((q - 1) * 3.6)
    ang = turn * np.pi / 2
    lean = s["was"] * np.cos(ang) + s["down"] * np.sin(ang)
    front = u[:, 2] if s["roll"] == 0 else u[:, 0]  # the half that falls the other way
    flip = np.where(front > 0, -1.0, 1.0).astype(np.float32) if split else 1.0
    deep = (u @ lean.astype(np.float32)) * flip / float(np.abs(lean).sum())  # 1 on the floor, -1 at the top
    axis = int(np.abs(s["down"]).argmax())
    rise = 1 - (u @ s["down"].astype(np.float32)) * flip  # height above the floor it's falling to, 0 to 2

    grounded = 0.0 if adrift else 1.0
    s["shake"] += (grounded - s["shake"]) * (1 - np.exp(-beats / 1.5))
    held = 1.0 if sc.since < 2 else s["shake"]

    # --- the pool
    level = (0.13 + 0.03 * act / 3 + 0.11 * sc.storm + 0.16 * s["crash"]) * f.knob["pool"]
    drain = np.clip(sc.togo / 8, 0, 1) if sc.since > 8 else 1.0  # the floor runs out before a drop
    level *= drain * (0.75 if split else 1.0)
    wet = deep > 1 - level
    line = np.clip(1.5 - np.abs(deep - (1 - level)) / 0.03, 0, 1)  # its surface, a hard line
    if act == 0 and not storming:  # at first there's only one edge of floor
        side = u[:, (axis + 1) % 3] > 0.7
        wet, line = wet & side, line * side
    elif not storming:  # between the choruses it lies along two sides
        side = u[:, (axis + 1) % 3] * u[:, (axis + 2) % 3] < 0.45
        side &= u[:, (axis + 1) % 3] < 0.7
        wet, line = wet & side, line * side
    beat_glow = np.exp(-s["hop"] / 0.5)
    body = (0.24 + 0.12 * sc.storm + 0.38 * beat_glow * sc.drive + 0.5 * s["crash"]) * (1 - 0.55 * h.shine * sc.storm)
    add(rgb, c["rust"], wet * body * held * alive)
    add(rgb, c["rust"], line * 0.6 * held * alive)

    # --- the kick: a hoop thrown up off the floor. It climbs, slows and falls back in a beat or so
    if s["hop"] < 1.1 and sc.drive > 0.3:
        fly = s["hop"] / 1.1
        top = (0.55 + 0.25 * act / 3) * 4 * fly * (1 - fly)
        hoop = np.abs(rise - 0.08 - top) < 0.055
        rail = s["rails"][axis]
        if act == 0:
            hoop = hoop & (rail == 0)
        elif act == 1:
            hoop = hoop & (rail % 2 == s["count"] % 2) & (rail < 4)
        add(rgb, c["chalk"], hoop * (0.95 - 0.45 * sc.storm) * held * sc.drive)

    # --- the snare: the ceiling cracks, two corners of it at a time
    if s["crack"] > 0.03 and act >= 2:
        pair = s["rails"][axis] % 2 == s["count"] // 2 % 2
        add(rgb, c["steel"], (rise > 1.72) * pair * (s["rails"][axis] < 4) * s["crack"] * sc.drive * 1.1)

    # --- the crate: a solid that slides from wall to wall, turning over as it goes. Its twin
    # goes round the other way, and where one is in the other, or in the pool, it burns pale
    crate = s["crate"]
    if beats > 0 and not adrift:
        s["fell"] = 0.0 if s["tip"] <= beats else s["fell"] + 6.0 * min(beats, 0.5)
        there = s["down"] * 0.85
        for j in range(3):
            goal = there[j] if j == axis else (np.sign(crate[j]) or 1.0) * (0.6 if j == 2 - 2 * s["roll"] else 0.85)
            pace = s["fell"] * min(beats, 0.5) if j == axis else beats * 1.5
            crate[j] += np.clip(goal - crate[j], -pace, pace)
        goal = crate.copy()
        goal[0 if s["roll"] == 0 else 2] *= -1
        s["twin"] += np.clip(goal - s["twin"], -7 * beats, 7 * beats)
    show = sc.storm * held * alive
    if show > 0.3 and s["boom"] > 2:
        turn_axis = s["roll"]  # rolling about z, or about x
        ex, ey, ez = s["exact"]
        side, end = (ex, ez) if turn_axis == 0 else (ez, ex)
        solids = []
        for spot, way in ((crate, 1), (s["twin"], -1)):
            over = way * s["tip"] * np.pi / 2 if s["tip"] < 1 else 0.0  # a quarter turn on the way
            co, si = float(np.cos(over)), float(np.sin(over))
            i, j = side - float(spot[2 * turn_axis]), ey - float(spot[1])
            solids.append((np.abs(co * i + si * j) < 0.40) & (np.abs(co * j - si * i) < 0.40)
                          & (np.abs(end - float(spot[2 - 2 * turn_axis])) < 0.75))
            if not split:
                break
        both = solids[0] & (solids[1] if split else wet)
        either = solids[0] | solids[1] if split else solids[0]
        rgb[either] = 0
        add(rgb, c["steel"], (either & ~both) * (0.95 * show))
        add(rgb, c["chalk"], both * (0.75 * show))

    # --- loose weights. From a corner, any fall is along an edge
    dot, speed = s["dot"], s["speed"]
    if beats > 0:
        if adrift:
            for i in range(DOTS):  # each floats along its own edge and picks another at the corner
                a = s["drift"][i]
                goal = np.sign(dot[i]) * 0.93
                goal[a] = dot[i, a]
                dot[i] += (goal - dot[i]) * min(1.0, beats * 0.8)
                dot[i, a] += s["way"][i] * beats * 0.16 * s["drag"][i]
                if abs(dot[i, a]) > 0.93:
                    dot[i, a] = np.sign(dot[i, a]) * 0.93
                    s["drift"][i] = (a + 1 + i % 2) % 3
                    s["way"][i] = -np.sign(dot[i, s["drift"][i]])
            speed[:] = 0
        else:
            sign = np.where(dot[:, 2 if s["roll"] == 0 else 0] > 0, -1.0, 1.0) if split else np.ones(DOTS)
            for _ in range(2):
                step = min(beats, 0.5) / 2
                speed += (s["down"] * (5.0 * s["drag"] * sign)[:, None]) * step
                dot += speed * step
                hit = np.abs(dot) > 0.93
                np.clip(dot, -0.93, 0.93, out=dot)
                speed[hit] *= -0.38
            speed[:, [j for j in range(3) if j != axis]] *= np.exp(-beats * 3)
            for j in range(3):  # and slide back to the nearest edge
                if j != axis:
                    dot[:, j] += (np.where(dot[:, j] >= 0, 0.93, -0.93) - dot[:, j]) * min(1.0, beats * 4)
    many = 1 if act == 0 else 3 if act == 1 else DOTS
    near, (px, py, pz) = np.zeros(len(u), bool), s["cols"]
    for i in range(many):
        by = np.flatnonzero(np.abs(px - np.float32(dot[i, 0])) < 0.15)
        by = by[np.abs(py[by] - dot[i, 1]) < 0.15]
        near[by[np.abs(pz[by] - dot[i, 2]) < 0.15]] = True
    add(rgb, c["chalk"], near * alive * (0.8 - 0.25 * sc.storm))

    # --- no gravity: a thin horizon rolls, and leans further the nearer the fall
    if held < 0.98:
        s["spin"] += beats * (0.045 + 0.06 * ear.lift)
        roll = s["spin"] + 0.5 * np.sin(s["spin"] * 1.7)
        n = np.array([np.sin(roll), np.cos(roll), 0.45 * np.sin(0.6 * roll)], np.float32)
        far = u @ (n / np.linalg.norm(n))
        free = (1 - held) * alive
        sheet = np.abs(far) < 0.05 + 0.08 * h.level
        if sc.drops == 0:  # at first, half a line and nothing else
            add(rgb, c["chalk"], (sheet & (u[:, 0] > -0.2)) * (0.9 * free))
        else:
            tilt = -1.3 * roll
            n = np.array([np.cos(tilt), 0.6 * np.sin(0.7 * tilt), np.sin(tilt)], np.float32)
            other = u @ (n / np.linalg.norm(n))
            one = (far < 0) & (far > -0.30 - 0.30 * ear.lift)
            two = np.abs(other) < 0.13 + 0.12 * h.level
            add(rgb, c["steel"], (one & ~two) * (0.6 * free))
            add(rgb, c["rust"], (two & ~one) * (0.6 * free))
            add(rgb, c["chalk"], (one & two) * free)
    rgb *= sc.light * (0.0 if sc.togo < 1 and sc.since > 19 else 1.0)

    # --- the drop: a slumped block of acid, already down. It sinks away as a ring flies to the far wall
    if s["boom"] < 3:
        rgb *= min(1.0, s["boom"] / 2) ** 2  # nothing else is lit at the moment it lands
        slump = u[:, (axis + 1) % 3] * (0.28 if split else -0.28)
        top = 0.54 * (1 - (max(0.0, s["boom"] - 0.5) / 2.5) ** 1.5)
        block = rise + slump < top
        rgb[block] = c["acid"] * min(1.0, 1.15 - 0.2 * s["boom"])
        ring = np.abs(rise + slump - 0.66 - 0.95 * s["boom"]) < 0.07
        rgb[ring] = c["chalk"]

    # --- the hero: girders of bass, standing on whatever is the floor
    tall, fall = s["tall"], s["drop_speed"]
    if h.note:
        s["rail"] = (s["rail"] + 1) % 4
    ready = act >= 1 or storming
    grow = (1.05 + 0.9 * h.pitch) * (0.35 + 0.65 * h.level) if h.on and ready and sc.drive > 0.3 else 0.0
    up = [s["rail"], (s["rail"] + 2) % 4] if storming else [s["rail"]]
    for i in range(4):
        if i in up and grow > tall[i]:
            tall[i] += (grow - tall[i]) * (1 - np.exp(-beats / 0.10))
            fall[i] = 0.0
        else:
            fall[i] += beats * 3.0
            tall[i] = max(0.0, tall[i] - fall[i] * beats)
    reach = tall[s["rails"][axis]]
    girder = (rise < reach) & (reach > 0.05)
    tip = girder & (rise > reach - 0.16)
    # Trusswork: solid slugs with hard gaps, closer together as the sound opens
    slug = ((rise - reach) * (2.2 + 2.0 * h.pitch)) % 1.0 < 0.82
    fresh = np.zeros(5, np.float32)
    fresh[up] = 1.0
    bright = (0.6 + 0.6 * fresh[s["rails"][axis]]) * np.clip(q * 1.5 - 0.5, 0, 1)
    hush = 0.0 if sc.togo < 1 and sc.since > 19 else 1.0
    glow = hush * girder * slug * bright * sc.hero_light * f.knob["girders"] * alive
    rgb *= (1 - girder * np.minimum(1, bright))[:, None]
    add(rgb, c["acid"], glow)
    add(rgb, c["chalk"], hush * tip * bright * 0.7 * sc.hero_light * f.knob["girders"])
    f.light("tip", c["acid"], 0.3 + 0.7 * h.level)
