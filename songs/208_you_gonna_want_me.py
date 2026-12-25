"""A paparazzi-proof chrome car. You never see the car, only what slides over its panels as it turns.

The frame is treated as the skin of a curved chrome body. One cyan and one magenta strip light stand in
a black showroom, and their real mirror reflections stretch along a panel and whip round its shoulder.
The bassline is the engine: every growl shoves the turntable. The voice is the star outside: each
syllable a photographer in one corner fires a white flash, and the chrome throws it straight back along
two edges, cyan one way and magenta the other, so nobody gets the picture.

The intro is a pair of headlights circling an empty floor, then one thin line of trim, then the panels.
In a breakdown the engine is off: a hairline horizon breaks into glints that slip round the body and only the flashbulbs
work. The drop opens the gullwing doors, two hard sheets of light parting from the middle with the car
behind them. Then it turns, takes a tunnel of lamps, drifts on two wheels, and a long body swings right
through the frame. The second drop lifts the bonnet instead, and starts with the drift.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU, box, skin, turned

API = 1
SONG = {"title": "You Gonna Want Me - (Hey Today! Remix)", "artist": "Tiga", "bpm": 127, "seconds": 360}
SWATCHES = {"cyan": "#00d5ff", "magenta": "#ff0090", "flash": "#f4f6ff"}
KNOBS = {"panels": Knob(1.0, 0.0, 1.4), "flashbulbs": Knob(1.0, 0.0, 1.4), "torque": Knob(1.0, 0.2, 2.0)}
PADS = {"flash": Pad("fire", "flash"), "doors": Pad("fire", "magenta")}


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
        "ways": [[cube.route(c, c ^ d) for d in (4, 2, 1)] for c in range(8)],
        "yaw": 0.1, "goal": 0.1, "beats": 0.0, "kick": 0.0, "flashes": [], "shot": 0, "door": 99.0,
        "bonnet": False,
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
        s["door"], s["bonnet"] = 0.0, score.drops % 2 == 0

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
    scene = (score.scene + (2 if score.drops and score.drops % 2 == 0 else 0)) % 4
    if storm > 0.35:
        glow = alive * k["panels"] * (0.62 + 0.38 * engine.level)
        if scene == 0:      # on the turntable
            turn, high = mirror(s, yaw)
            cyan += glow * strip(turn, 0.12, 0.07)
            pink += glow * strip(turn, 0.62, 0.07)
            white += 0.8 * glow * strip(turn, 0.21, 0.012)
        elif scene == 1:    # through a tunnel, lamps bending over the roof
            bend = at.z + 0.45 * np.square(at.x) - 0.3 * at.y
            lamp = (bend / 1.5 + beats / 2) % 1.0
            ring = (lamp < 0.16) * glow
            cyan += ring * (at.x > 0)
            pink += ring * (at.x <= 0)
            white += 0.9 * glow * ((lamp > 0.16) & (lamp < 0.195))
        elif scene == 2:    # drifting on two wheels
            turn, high = mirror(s, 1.3 * yaw, 0.35 * np.sin(beats * TAU / 16), 0.75)
            cyan += glow * (strip(turn, 0.1, 0.05) + strip(turn, 0.27, 0.022))
            pink += glow * (strip(turn, 0.6, 0.05) + strip(turn, 0.77, 0.022))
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
        glow = alive * k["panels"] * (0.5 + 0.5 * engine.level) * min(1.0, 0.4 + score.opened / 24)
        if act >= 1:
            cyan += glow * strip(turn, 0.12, 0.018 if act < 2 else 0.05)
        if act >= 2:
            pink += glow * strip(turn, 0.62, 0.018 if act < 3 else 0.05)
    if calm > 0.02:         # engine off: the horizon tips round the body
        turn, high = mirror(s, 0.6 * yaw, 0.7 * np.sin(beats * TAU / 32), beats * TAU / 64)
        line = np.clip((0.035 - np.abs(high)) / 0.015, 0, 1) * alive * calm * 0.75
        half = np.sin(TAU * turn) > 0
        cyan += line * half
        pink += line * ~half
    # --- the doors: nothing but two sheets parting, and the car behind them
    if s["door"] < 4:
        far = np.abs(at.y if s["bonnet"] else at.x)
        side = (at.y if s["bonnet"] else at.x) > 0
        edge = 1.15 * (s["door"] / 4) ** 0.6
        shown = far < edge
        for part in (cyan, pink, white):
            part *= shown
        door = (far >= edge) & (far < edge + 0.34)
        cyan += door * side
        pink += door * ~side
        white += (np.abs(far - edge) < 0.035) * (far < 0.8) * 1.0  # not a whole white side as it leaves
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
