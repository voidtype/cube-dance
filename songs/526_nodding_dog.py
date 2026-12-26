"""A nodding dog on a dashboard. One heavy caramel head hangs on a spring from the back of the frame and dips with every
kick, always agreeing, while teal road lines slip away under it. When somebody speaks, a pink tongue drops out below the
chin. In the breakdown it dozes off, chin sinking, and street lamps go over. At the drop the spring goes: the head
loops right over the top, down behind and up again, and lands still nodding. After that it goes round once more every
eight bars, and in between it cocks its head from side to side, meets a plum-coloured dog nodding back at it from the
floor, or splits its nod between left and right. The second time the spring goes, it goes backwards."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "OKAY", "artist": "Shiba San", "bpm": 123, "seconds": 359}
SWATCHES = {"caramel": "#e07c18", "cream": "#ffe2a8", "road": "#08b8b0", "tongue": "#ff2f78", "plum": "#7a1fc0",
            "lamp": "#ffd27a"}


def setup(cube):
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p.T
    return {"hero": Hero("voice", 250, 1400), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
            "lane": y < -0.86, "front": z > 0.8,
            "tilt": 0.05, "speed": 0.0, "low": 0.05, "low_speed": 0.0, "road": 0.0, "loop": 9.0, "way": 1.0, "scene": 0,
            "sway": 0.0, "tongue": 0.0, "lamp": 0.0, "doze": 0.0, "sides": np.zeros(2), "side_speed": np.zeros(2)}


def head(y, z, tilt, hinge_z, hinge_y, near, far, half):
    """Metres-ish along and across a block on an arm, and where the block is."""
    dz, dy, c, s = z - hinge_z, y - hinge_y, np.cos(tilt), np.sin(tilt)
    along, across = dz * c + dy * s, dy * c - dz * s
    return along, across, (along > near) & (along < far) & (np.abs(across) < half)


def spring(at, speed, rest, beats, knock):
    """One swing a beat, and a kick to set it off."""
    w = TAU * 0.92
    speed = speed - knock
    for _ in range(3):
        speed = speed + (w * w * (rest - at) - 0.55 * w * speed) * beats / 3
        at = at + speed * beats / 3
    return at, speed


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, x, y, z = s.ear, m["x"], m["y"], m["z"]
    beats = min(f.dt / s.span, 0.3)
    if f.discontinuity:
        m.update(tilt=0.05, speed=0.0, low=0.05, low_speed=0.0, loop=9.0, sway=0.0, doze=0.0, scene=0)
        m["sides"], m["side_speed"] = np.zeros(2), np.zeros(2)
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))
    alive = min(1.0, 4 * f.energy)
    awake = s.drive > 0.4 or s.since < 20
    m["doze"] = ease(m["doze"], float(s.calm > 4 and s.since > 8), 3.0 if s.calm > 4 else 0.4)
    doze = m["doze"]
    kind = s.scene % 4 if s.drops else 0

    # --- the spring -------------------------------------------------------------
    again = s.drops and s.scene != m["scene"] and awake and s.since > 8
    if s.drop or again:
        m["loop"], m["way"] = 0.0, -1.0 if (s.drops + s.scene) % 2 == 0 else 1.0
    m["scene"] = s.scene
    was = m["loop"]
    m["loop"] = min(9.0, was + beats / (2.0 if s.since < 8 else 1.5))
    knock = 3.3 * ear.beat * awake
    rest = 0.06 - 0.62 * doze
    if was < 1 <= m["loop"]:
        knock = 5.0  # it lands with all its weight
    m["tilt"], m["speed"] = spring(m["tilt"], m["speed"], rest, beats, knock)
    m["low"], m["low_speed"] = spring(m["low"], m["low_speed"], 0.06, beats, 3.0 * (ear.beat and ear.beats % 2 == 0))
    turn = min(m["loop"], 1.0)
    looping = turn < 1
    middle = np.clip(0.3 + 9 * turn * (1 - turn), 0, 1) if looping else 0.0
    m["sway"] = ease(m["sway"], (0.34 if ear.beats // 4 % 2 else -0.34) if kind == 1 and not looping else 0.0, 0.4)
    tilt = m["tilt"] + (m["sway"] * x if abs(m["sway"]) > 0.005 else 0.0)
    if kind == 3 and not looping:  # left ear, right ear
        for i in (0, 1):
            m["sides"][i], m["side_speed"][i] = spring(m["sides"][i], m["side_speed"][i], rest, beats, 4.0 * (ear.beat and ear.beats % 2 == i))
        tilt = np.where(x < 0, m["sides"][0], m["sides"][1])
    else:
        m["sides"][:], m["side_speed"][:] = m["tilt"], m["speed"]

    # --- the road ----------------------------------------------------------------
    moving = 0.25 + 0.75 * s.drive if not looping else 1.5
    m["road"] += beats * moving * (0.9 if s.drops < 2 else 1.3)
    if (s.opened >= 24 or s.drops) and kind != 2:
        dash = m["lane"] & ((z / 0.62 + m["road"]) % 1.0 < 0.45)
        rgb[dash] += c["road"] * (0.35 + 0.65 * s.drive) * alive
    if doze > 0.02:  # a lamp goes over every four beats
        m["lamp"] = (m["lamp"] + beats / 4) % 1.0
        lamp = (np.abs(z - 1.5 + 3 * m["lamp"]) < 0.10) & (y > -0.2)
        rgb[lamp] += c["lamp"] * doze * 0.75 * alive
    else:
        m["lamp"] = 0.0

    # --- the other dog --------------------------------------------------------------
    if kind == 2 and not looping:
        _, over, on = head(-y, -z, m["low"], -1.0, 0.72, 0.95, 2.2, 0.34)
        rgb[on] += c["plum"] * alive * (0.55 + 0.45 * ear.thump)

    # --- the head, and what it leaves behind when it loops -------------------------
    ghosts = (0.0, 0.07, 0.14) if looping else (0.0,)
    for late in ghosts:
        t = max(0.0, turn - late)
        # it strains, whips over, and slows as it comes back up
        spin = m["way"] * TAU * (t - 0.09 * np.sin(TAU * t)) if looping else 0.0
        hinge_z, hinge_y = -1.0 + middle, 0.72 * (1 - middle)
        along, over, on = head(y, z, tilt * (1 - middle) + spin, hinge_z, hinge_y,
                               0.95 - 0.45 * middle, 2.2 - 0.6 * middle, 0.34 + 0.20 * middle)
        if late:
            rgb[on] += c["tongue"] * (0.4 - 1.8 * late) * alive
            continue
        bright = (0.62 + 0.38 * ear.thump * s.drive) * (1 - 0.6 * doze) * alive
        if looping:
            bright = 1.0
        rgb[on] = c["caramel"] * bright
        brow = on & (over > 0.20 + 0.10 * middle)
        rgb[brow] += (c["cream"] - c["caramel"]) * bright * (1 - 0.5 * doze)
        collar = (np.abs(along - 0.80 + 0.45 * middle) < 0.06) & (np.abs(over) < 0.34)
        rgb[collar] = c["road"] * alive * (1 - 0.6 * doze)
    rgb *= s.light

    # --- the tongue: whoever is talking ----------------------------------------------
    m["tongue"] = ease(m["tongue"], h.level * (h.on or h.since < 0.2), 0.10)
    long = 0.85 * m["tongue"]
    if long > 0.04 and not looping:
        tongue = m["front"] & (np.abs(x) > 0.8) & (over < -0.36) & (over > -0.36 - long)
        rgb[tongue] = c["tongue"] * (alive * s.hero_light)
