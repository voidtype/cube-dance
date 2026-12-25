"""A paparazzi-proof chrome car. You never see the car, only what slides over its panels as it turns.

The frame is treated as the skin of a curved chrome body. One cyan and one magenta strip light stand in
a black showroom, and their real mirror reflections stretch along a panel and whip round its shoulder.
The bassline is the engine: every growl shoves the turntable. The voice is the star outside: each
syllable a photographer in one corner fires a white flash, and the chrome throws it straight back along
two edges, cyan one way and magenta the other, so nobody gets the picture.

The intro is a pair of headlights circling an empty floor, then the trim is drawn upwards from the sills: one
thin line low down, then to the waist, then to the roof. Through every build two opposite door pillars stand lit, one
cyan and one magenta, and each bar the pair steps a quarter turn round and is drawn up afresh. In a breakdown the engine is off: a hairline horizon
breaks into glints that slip round the body and only the flashbulbs work. Every drop opens the car another way:
gullwing doors parting to opposite corners, the bonnet, scissor doors swinging down from the roof, and last two
sheets of light that cross and burn white where they cut each other. Behind them it turns, takes a tunnel of
lamps, drifts on two wheels, and swings a long body through the frame. Late in the song a second car turns
the other way and the two flare white where they overlap, and the wheels spin, five spokes against three, with their tyre treads rolling along the sides between them.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU, box, skin, turned

API = 1
SONG = {"title": "You Gonna Want Me - (Hey Today! Remix)", "artist": "Tiga", "bpm": 127, "seconds": 360}
SWATCHES = {"cyan": "#00d5ff", "magenta": "#ff0090", "flash": "#f4f6ff"}
KNOBS = {"panels": Knob(1.0, 0.0, 1.4), "flashbulbs": Knob(1.0, 0.0, 1.4), "torque": Knob(1.0, 0.2, 2.0)}
PADS = {"flash": Pad("fire", "flash"), "doors": Pad("fire", "magenta")}


# What each chorus drives through, eight bars at a time: turntable, tunnel, drift, long body, two cars, wheels
ROUTES = ((0, 1, 2, 3), (2, 3, 1, 0), (5, 4, 1, 3), (4, 5, 3, 0))


def setup(cube):
    at = Place(cube)
    out = cube.xyz / np.linalg.norm(cube.xyz, axis=1, keepdims=True)
    # How far round the square floor, 0-4, at an even pace along each side
    side = np.where(np.abs(at.x) > np.abs(at.z), np.where(at.x > 0, 0, 2), np.where(at.z > 0, 1, 3))
    along = np.choose(side, (at.z, -at.x, -at.z, at.x))
    return {
        "voice": Hero("voice", 300, 1000), "engine": Hero("bass"), "score": Score(), "at": at,
        "xyz": cube.xyz.astype(np.float32), "out": out.astype(np.float32),
        "lap": (side + 0.5 + along / 2) % 4, "floor": at.y < -0.86,
        "pillar": np.where((np.abs(at.x) > 0.86) & (np.abs(at.z) > 0.86), (at.x > 0) * 1 + (at.z > 0) * 2, -1),
        "wheel": (np.arctan2(at.y, at.z) / TAU).astype(np.float32),
        "hinge": np.arctan2(np.abs(at.x), at.y + 1.05).astype(np.float32),
        "ways": [[cube.route(c, c ^ d) for d in (4, 2, 1)] for c in range(8)],
        "yaw": 0.1, "goal": 0.1, "beats": 0.0, "kick": 0.0, "flashes": [], "shot": 0, "door": 99.0,
        "opening": 0,
    }


def mirror(s, yaw, pitch=0.0, roll=0.0):
    """Where in the showroom each light's bit of chrome is looking: turns round, and height -1 to 1."""
    p = turned(s["out"], yaw, pitch, roll)
    n = p * np.abs(p) * np.array([1.0, 1.5, 0.75], np.float32)  # long flanks, tight shoulders
    n /= np.sqrt(np.square(n).sum(axis=1, keepdims=True)) + 1e-6
    r = 2 * (n * p).sum(axis=1, keepdims=True) * n - p
    turn = np.arctan2(r[:, 2], r[:, 0]) / TAU - yaw / TAU
    return turn, r[:, 1]


def strip(turn, where, half):
    """A strip light with hard sides standing in the showroom."""
    gap = np.abs((turn - where + 0.5) % 1.0 - 0.5)
    return np.clip((half - gap) / 0.012 + 0.5, 0, 1)


def render(f, rgb):
    s, c, at, k = f.state, f.colour, f.state["at"], f.knob
    if f.discontinuity:
        s["flashes"].clear()
        s["door"] = 99.0
    score = s["score"].follow(f, s["voice"])
    ear, engine, voice = score.ear, s["engine"], s["voice"]
    engine.hear(f.audio, ear, f.dt, score.span)
    step = f.dt / score.span
    alive, drive, storm = min(1.0, 3 * f.energy), score.drive, score.storm
    s["beats"] += step
    if ear.beat:
        s["beats"] += 0.5 * (round(s["beats"]) - s["beats"])
    s["kick"] = 1.0 if ear.beat else s["kick"] * np.exp(-step / 0.35)
    # The engine shoves the turntable. It coasts in a breakdown.
    s["goal"] += step * (0.10 + 0.35 * engine.level * drive * k["torque"])
    if engine.note and drive > 0.4:
        s["goal"] += 0.32 * k["torque"]
    s["yaw"] += (s["goal"] - s["yaw"]) * (1 - np.exp(-step / 0.14))
    yaw, beats = s["yaw"], s["beats"]

    s["door"] += step
    if score.drop or f.pad["doors"].pressed:
        s["door"], s["opening"] = 0.0, max(0, score.drops - 1) % 4

    cyan, pink, white = np.zeros((3, at.n), np.float32)
    calm = min(1.0, score.calm / 4) * (1 - drive)
    # --- headlights: two lamps and a tail on the floor, going round
    lamps = alive * (1 - storm) * (1 - calm)
    if lamps > 0.02:
        behind = (beats / 4 - s["lap"]) % 4
        lamp = (behind < 0.18) | ((behind > 0.42) & (behind < 0.60))
        white += s["floor"] * lamp * lamps * (0.45 + 0.55 * s["kick"])
        tail = (behind > 0.9) & (behind < 1.7)
        pink += s["floor"] * tail * lamps * 0.55 * (1 - (behind - 0.9) / 0.9)
    # --- the panels
    scene = ROUTES[max(0, score.drops - 1) % 4][score.scene % 4]
    pace = 0.35 * yaw / TAU  # the engine carries the reflections on from panel to panel
    if storm > 0.35:
        glow = alive * k["panels"] * (0.62 + 0.38 * engine.level)
        if scene == 0:      # on the turntable
            turn, high = mirror(s, yaw)
            cyan += glow * strip(turn, 0.12 + pace, 0.085)
            pink += glow * strip(turn, 0.62 + pace, 0.085)
            white += 0.9 * glow * strip(turn, 0.225 + pace, 0.014)
        elif scene == 1:    # through a tunnel, lamps bending over the roof
            bend = at.z + 0.45 * np.square(at.x) - 0.3 * at.y
            lamp = (bend / 1.5 + beats / 2) % 1.0
            ring = (lamp < 0.16) * glow
            cyan += ring * (at.x > 0)
            pink += ring * (at.x <= 0)
            white += 0.9 * glow * ((lamp > 0.16) & (lamp < 0.195))
        elif scene == 2:    # drifting on two wheels
            turn, high = mirror(s, 1.3 * yaw, 0.35 * np.sin(beats * TAU / 16), 0.75)
            cyan += glow * (strip(turn, 0.1 - pace, 0.05) + strip(turn, 0.27 - pace, 0.022))
            pink += glow * (strip(turn, 0.6 - pace, 0.05) + strip(turn, 0.77 - pace, 0.022))
        elif scene == 4:    # two cars turning against each other, white where one is inside the other
            tip = 0.4 * np.sin(beats * TAU / 16)
            one = box(turned(s["xyz"], 0.6 * yaw, 0.0, tip), 2.4, 0.7, 0.62)
            two = box(turned(s["xyz"], 0.8 - 0.6 * yaw, 0.0, 0.5 - tip), 2.4, 0.7, 0.62)
            cyan += glow * (one < 0) * (two >= 0)
            pink += glow * (two < 0) * (one >= 0)
            white += glow * (np.maximum(one, two) < 0)
        elif scene == 5:    # the wheels, five spokes against three, and a glint along the axle
            spin = 1.3 * yaw / TAU
            cyan += glow * (at.x > 0.86) * ((5 * (s["wheel"] - spin)) % 1.0 < 0.42)
            pink += glow * (at.x < -0.86) * ((3 * (s["wheel"] + spin)) % 1.0 < 0.36)
            # The tyres seen edge on: hard blocks of tread rolling along the other two sides
            tread, side = (np.abs(at.x) <= 0.86) & (np.abs(at.z) > 0.86), np.sign(at.z)
            rolls = (at.x * side * np.sign(at.y) / 0.86 - 2 * spin) % 1.0 < 0.5
            cyan += glow * tread * (at.z > 0) * rolls
            pink += glow * tread * (at.z < 0) * rolls
            glint = 0.8 * np.sin(beats * TAU / 8)
            white += glow * s["floor"] * (at.z > 0.8) * (np.abs(at.x - glint) < 0.1)
        else:               # a long body swings through the frame, lit where it's cut
            p = turned(s["xyz"], 0.7 * yaw, 0.0, 0.35 * np.sin(beats * TAU / 16))
            d = box(p, 2.4, 0.62, 0.62)
            body = glow * np.maximum(skin(d, 0.10), (d < 0) * (((p[:, 0] * 1.6 - beats) % 1.0) < 0.45))
            cyan += body * (p[:, 0] > 0)
            pink += body * (p[:, 0] <= 0)
            white += 0.8 * glow * skin(d, 0.03)
    elif drive > 0.3:       # the reveal: a line of trim, then a panel, then its other flank
        act = score.opened // 32
        turn, high = mirror(s, yaw)
        glow = alive * k["panels"] * (0.45 + 0.55 * engine.level) * min(1.0, 0.4 + score.opened / 24)
        if not score.drops:  # drawn up from the sills
            glow = glow * (at.y < (-0.86, -0.86, 0.0, 2.0)[min(act, 3)])
        if act >= 1:
            cyan += glow * strip(turn, 0.12 + pace, 0.022 if act < 3 else 0.035)
        if act >= 2:
            pink += glow * strip(turn, 0.62 + pace, 0.022 if act < 3 else 0.035)
        # Two opposite pillars, solid from the sill up. Each bar they step on a corner and draw themselves again.
        bar, top = int(beats // 4), 0.0 if not act and not score.drops else 1.4
        drawn = at.y < -1.3 + (top + 1.3) * min(1.0, 0.15 + (beats % 4) / 0.8)
        solid = alive * k["panels"] * (0.65 + 0.35 * engine.level)
        ring = (0, 1, 3, 2)
        for part, other, corner in ((cyan, pink, ring[bar % 4]), (pink, cyan, ring[(bar + 2) % 4])):
            post = (s["pillar"] == corner) & drawn
            part[post], other[post] = solid, 0.0
    if calm > 0.02:         # engine off: the horizon tips round the body
        turn, high = mirror(s, 0.6 * yaw, 0.7 * np.sin(beats * TAU / 32), beats * TAU / 64)
        line = np.clip((0.035 - np.abs(high)) / 0.015, 0, 1) * alive * calm * 0.75
        half = np.sin(TAU * turn) > 0
        cyan += line * half
        pink += line * ~half
    # --- the doors: nothing but two hard sheets of light, and the car behind them
    if s["door"] < 4:
        way, far_open = s["opening"], (s["door"] / 4) ** 0.6
        rim = 0.04 + 0.16 * np.exp(-2 * s["door"])  # white-hot on the first beat, then a thin edge
        if way == 0:        # gullwings: one leaf takes the front, the other the back
            far, edge = np.abs(at.x), 1.15 * far_open
            shown = far < edge
            door = (far >= edge) & (far < edge + 0.8 - 0.4 * far_open)
            right, left = door & (at.x > 0) & (at.z > -0.3), door & (at.x <= 0) & (at.z < 0.3)
            seam = (np.abs(far - edge) < rim) & (far < 0.8)
        elif way == 1:      # the bonnet lifts off the floor pan
            far, edge = np.abs(at.y), 1.15 * far_open
            shown = far < edge
            door = (far >= edge) & (far < edge + 0.7 - 0.36 * far_open)
            right, left = door & (at.y > 0), door & (at.y <= 0)
            seam = (np.abs(far - edge) < rim) & (far < 0.8)
        elif way == 2:      # scissor doors, hinged at the sills, coming down from the roof
            edge = 1.7 * far_open
            shown = s["hinge"] < edge
            door = (s["hinge"] >= edge) & (s["hinge"] < edge + 0.62)
            right, left = door & (at.x > 0), door & (at.x <= 0)
            seam = np.abs(s["hinge"] - edge) < rim
        else:               # two sheets cross the car, white where they cut each other
            go = np.clip((s["door"] - 1) / 2, 0, 1)
            go = go * go * (3 - 2 * go)
            across, down = 1.9 * go - 0.95, 0.95 - 1.9 * go
            right, left = np.abs(at.x - across) < 0.32, np.abs(at.y - down) < 0.32
            seam = right & left
            shown = (at.x < across - 0.32) & (at.y > down + 0.32)
        for part in (cyan, pink, white):
            part *= shown
        cyan += right & ~seam
        pink += left & ~seam
        white += seam
    rgb += np.minimum(cyan, 1)[:, None] * c["cyan"]
    rgb += np.minimum(pink, 1)[:, None] * c["magenta"]
    rgb += np.minimum(white, 1)[:, None] * c["flash"]
    rgb *= score.light * (1 - 0.55 * voice.shine * (s["door"] > 4))

    # --- the photographers, and the chrome throwing it back
    if voice.note or f.pad["flash"].pressed:
        s["shot"] = (s["shot"] + (3, 6, 5)[int(voice.pitch * 2.99)]) % 8
        s["flashes"] = s["flashes"][-3:] + [[s["shot"], 0.0]]
    bulbs = k["flashbulbs"] * score.hero_light
    for shot in s["flashes"]:
        corner, age = shot
        pop = np.exp(-age / 0.22) * bulbs
        if pop > 0.02:
            near = at.gaps[:, corner] < 0.19
            rgb[near] *= 1 - min(1.0, pop)
            rgb[near] += c["flash"] * pop
        ways = s["ways"][corner]
        for i, name in ((corner % 3, "cyan"), ((corner + 1) % 3, "magenta")):
            pixels, far = ways[i]
            head = 0.12 + 1.1 * age
            lit = pixels[(far < head) & (far > head - 0.28)]
            rgb[lit] = np.maximum(rgb[lit], (0.7 * c[name] + 0.3 * c["flash"]) * bulbs)
        shot[1] += step
    s["flashes"] = [shot for shot in s["flashes"] if shot[1] < 1.3]
