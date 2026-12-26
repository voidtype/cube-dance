"""The big street decoration comes down. A five-pointed star of old gold bulbs hangs across the front on two
wires, fizzing blue at one tip, and drops a few inches with every spark. The drop snaps the last wire:
the star cartwheels point over point through the frame, a fifth of a turn on every kick, and its
bulbs burn hotter as the bass growls. Each eight bars it finds another way to fall: rolling from side to
side, stamping bigger and bigger stars out of the middle, or two stars grinding against each other like
gears. When the beat goes it sticks in the floor on one point, crooked, still blinking.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Starcrash", "artist": "Feed Me", "bpm": 128.0, "seconds": 383}
SWATCHES = {"gold": "#ffb428", "amber": "#ff6a00", "ember": "#a01c00", "bulb": "#fff0c0", "arc": "#5aa8ff"}
FIFTH = 2 * np.pi / 5
INNER = 0.42        # how deep the notches between the points go


def hard(d, soft=0.05):
    """1 where d is below zero, with a hard side."""
    return np.clip(0.5 - d / soft, 0, 1)


def star(x, y, cx, cy, turn):
    """How big a star, centred here and turned this far, would have to be to reach each light."""
    dx, dy, turn = x - float(cx), y - float(cy), float(turn)
    r = np.sqrt(dx * dx + dy * dy)
    a = np.abs((np.arctan2(dx, dy) - turn + FIFTH / 2) % FIFTH - FIFTH / 2)          # 0 on a point
    # The straight side from the point (1, 0) to the notch
    nx, ny = INNER * np.sin(FIFTH / 2), 1 - INNER * np.cos(FIFTH / 2)
    return r * (np.cos(a) + np.sin(a) * float(ny / nx))


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    # The front is the picture. The side walls show the same star, seen end on, further down.
    front = z > 0.7
    u = np.where(front | (z < -0.7), x, z * np.sign(x)).astype(np.float32)
    weight = np.where(front, 1.0, np.where(z < -0.7, 0.25, 0.42)).astype(np.float32)
    bulbs = np.zeros(cube.n, np.float32)                       # round bulbs along every strip, a hand apart
    number = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        k = np.arange(part.stop - part.start)
        bulbs[part] = np.clip(1.3 - np.abs(k % 9 - 4) / 3.2, 0.50, 1)
        number[part] = k // 9 + 7 * i
    wires = np.where(front & (np.abs(x) > 0.7), np.abs(np.abs(x) - 0.86), 9.0).astype(np.float32)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "x": x, "y": y, "z": z, "u": u, "weight": weight, "bulbs": bulbs,
            "odd": (number % 3).astype(int), "dice": cube.rng.random(number.max() + 1).astype(np.float32)[number],
            "grain": g.grain, "wires": wires, "front": front, "middle": star(u, y, 0.0, 0.0, 0.0),
            "turn": 0.0, "goal": 0.0, "cy": 0.45, "cx": 0.0, "hang": 0.45, "fizz": 0.0, "growl": 0.0, "kick": 0.0, "snap": 0.0,
            "beat": 0, "rings": [], "dir": 1.0, "size": 1.3, "blink": 0, "stuck": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, u, y, z = s.ear, st["u"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["rings"].clear()
        st.update(beat=0, hang=0.45, cx=0.0, cy=0.45, stuck=0.0)
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    full = float(np.clip((max(s.storm, s.drive if s.drops or s.opened > 96 else 0.0) - 0.3) / 0.4, 0, 1))
    scene = (s.scene + max(0, s.drops - 1)) % 4
    if s.drop:
        st.update(beat=0, dir=1.0, stuck=0.0, size=1.6)
        st["rings"] = [0.35]
    if ear.kick or ear.beat:
        st["kick"] = 1.0
    if ear.snap:
        st["snap"] = 1.0
    if ear.beat:
        st["beat"] += 1
        st["blink"] += 1
        if full > 0.4:
            step = FIFTH / 2 if scene != 2 else FIFTH / 4
            st["goal"] += st["dir"] * step
            if scene == 1 and st["beat"] % 8 == 0:
                st["dir"] = -st["dir"]
            if scene == 2 or st["beat"] % 4 == 1:
                st["rings"] = st["rings"][-2:] + [0.35]
    st["kick"] *= np.exp(-beats / 0.45)
    st["snap"] *= np.exp(-beats / 0.40)
    ease("growl", h.level, 0.08, 0.35)
    ease("stuck", float(s.drops > 0 and full < 0.3), 1.0, 0.2)

    # --- where it is -----------------------------------------------------------------------
    quiet = full < 0.4
    if quiet:
        if ear.snap or ear.kick:                                # a spark, and it slips a few inches
            st["fizz"] = 1.0
            st["hang"] -= 0.05
            st["goal"] += 0.09 * st["dir"]
            st["dir"] = -st["dir"]
        if st["hang"] < -0.55:                                  # hauled back up on its wires
            st["hang"] = 0.45
        swing = 0.10 * np.sin(f.t / s.span * np.pi / 4)
        st["goal"] = np.round(st["goal"] / FIFTH) * FIFTH + np.clip(st["goal"] - np.round(st["goal"] / FIFTH) * FIFTH, -0.2, 0.2)
        to_x, to_y, size = 0.0, st["hang"], 1.18
        if st["stuck"] > 0.3:                                   # on the floor, standing on one point
            to_y, swing, size = -0.42, 0.32 + 0.03 * np.sin(f.t / s.span * np.pi / 2), 1.35
        ease("cx", to_x, 1.5)
        ease("cy", to_y, 0.5)
    else:
        swing, st["hang"] = 0.0, 0.45
        phase = ear.beats * np.pi / 8
        to_x = 0.62 * np.sin(phase) if scene == 1 else 0.0
        to_y = -0.22 if scene == 1 else 0.0
        size = 1.38 + 0.16 * st["growl"] - 0.10 * (scene == 1)
        ease("cx", to_x, 0.7)
        ease("cy", to_y, 0.5)
    st["fizz"] *= np.exp(-beats / 0.6)
    ease("size", size, 0.2, 0.4)
    st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-beats / 0.22))
    turn = st["turn"] + swing
    if s.togo < 6:                                              # the last wire's going: it shrinks to a few bulbs
        st["size"] = min(st["size"], 0.92 + 0.07 * s.togo)

    # --- the star ------------------------------------------------------------------------------
    far = star(u, y, st["cx"], st["cy"], turn)
    size = float(st["size"])
    body = hard(far - size)
    rim = hard(np.abs(far - size + 0.09) - 0.10)
    # Bulbs blink in threes, the pattern moving on with every beat
    lamp = np.where(st["odd"] == st["blink"] % 3, 1.0, 0.62) if full > 0.3 else np.where(st["dice"] > 0.12 + 0.35 * (1 - st["fizz"]) * (st["blink"] % 2), 0.9, 0.12)
    bulbs = st["bulbs"] * lamp
    heat = float(0.42 + 0.45 * st["growl"] * full + 0.35 * st["kick"] * full) * float(1 + 0.7 * np.exp(-s.since / 8))
    level = st["weight"] * alive
    rgb += c["amber"] * (body * bulbs * level * heat * (0.8 + 0.4 * full))[:, None]
    rgb += c["gold"] * (rim * bulbs * level * (0.45 + 0.60 * full))[:, None]
    rgb += c["bulb"] * (body * np.maximum(st["bulbs"] - 0.75, 0) * 3 * level * st["growl"] * (0.25 + 0.45 * full))[:, None]

    if full > 0.02 and scene == 3:                               # a second star, meshed with the first and turning against it
        other = star(u, y, 0.0, 0.0, FIFTH / 2 - turn)
        two = hard(np.abs(other - 1.18) - 0.13) * (1 - 0.85 * body)
        rgb += c["ember"] * (two * level * full * (0.9 + 0.5 * st["snap"]))[:, None]
    # Stars stamped out of the middle, growing until they've left the cube
    keep = []
    for ring in st["rings"]:
        ring += beats * (0.62 if scene == 2 else 0.42)
        if ring < 2.6:
            keep.append(ring)
            stamp = hard(np.abs(st["middle"] - ring) - 0.12) * min(1.0, (2.6 - ring) / 0.8) * (1 - 0.9 * body)
            rgb += c["gold"] * (stamp * level * full * 0.75)[:, None]
    st["rings"] = keep
    # Whatever it isn't covering stays warm from it
    rgb += c["ember"] * ((1 - body) * st["front"] * full * alive * 0.26 * st["snap"])[:, None]

    # --- the wires and the sparks -------------------------------------------------------------------
    if quiet and st["stuck"] < 0.5:
        hung = hard(st["wires"] - 0.14) * (y > st["cy"] + 0.25) * (1 - body)
        rgb += c["arc"] * (hung * alive * (0.16 + 0.55 * st["fizz"]))[:, None]
    tip_a = turn + FIFTH                                           # the bad bulb, at the end of one point
    tx, ty = st["cx"] + size * 0.95 * np.sin(tip_a), st["cy"] + size * 0.95 * np.cos(tip_a)
    gap = np.sqrt(np.square(u - np.clip(tx, -0.95, 0.95)) + np.square(y - np.clip(ty, -0.95, 0.95)))
    spit = max(st["fizz"] * (1 - full), st["snap"] * full, 0.25 * (1 - full))
    speck = np.where(np.sin(st["grain"] * 400 + f.t / s.span * 11) > 0.1, 1.0, 0.15)
    spray = np.clip(1 - gap / (0.22 + 0.45 * spit), 0, 1) * speck
    rgb *= s.light
    rgb += c["arc"] * (spray * spit * alive * st["weight"] * 1.5 * s.hero_light)[:, None]
