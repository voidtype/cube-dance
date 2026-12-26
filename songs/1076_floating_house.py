"""A house that leaves with its people in it. A small timber cottage, one butter window lit, stands on its
stumps on the top edge, is slid along on rolling logs, let down the front post and set on the water, where it
follows a rowing boat's red lantern round the floor, riding low on slow indigo swell. Each stroke of the oars
tugs it on, and the shore lamps behind shrink to pinpricks. The singer is the window: it glows as she sings.
The drop is no crash: the moon slides out from behind its cloud and lays silver on the water, the house turns
once so its window light sweeps round the frame, and a second window lights beside the first.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Away With Me (Calibre Remix)", "artist": "SpectraSoul, Tamara Blessa", "bpm": 174.0, "seconds": 314}
SWATCHES = {"timber": "#B8500F", "butter": "#FFC848", "indigo": "#2418B0", "crest": "#5A62FF",
            "moon": "#DDE8FF", "lamp": "#FF9C3A", "lantern": "#FF2A10"}

SIDE = 1.15
CORNERS = np.array([(-1, 1), (1, 1), (1, -1), (-1, -1), (-1, 1)], np.float64) * SIDE   # from front left, x and z
MOONS = [(-1.1, 1.1), (1.1, -1.1), (1.1, 1.1), (-1.1, -1.1)]


def water(w):
    """A place on the way round the floor. w counts sides from the front left corner."""
    w = w % 4
    i = int(w)
    return CORNERS[i] + (CORNERS[i + 1] - CORNERS[i]) * (w - i)


def setup(cube):
    p = cube.xyz.astype(np.float32)
    lamps = [(x, 1.2, -SIDE) for x in (-0.75, -0.25, 0.25, 0.75)] + [(-SIDE, 1.2, z) for z in (-0.6, 0.0)] + [(SIDE, 1.2, z) for z in (-0.75, -0.2, 0.4)] + [(x, 1.2, SIDE) for x in (0.25, 0.8)]
    away = []                                              # metres along the beam from each lamp
    for q in lamps:
        d = np.abs(p - np.array(q, np.float32))
        along = d[:, 0] if abs(q[2]) == SIDE else d[:, 2]
        away.append(np.where(d.max(axis=1) < 0.3, along, 9.0))
    away = np.array(away, np.float32)
    g = Place(cube)
    return {"hero": Hero("voice", 330, 1000), "score": Score(fade=False), "at": g, "p": p,
            "x": p[:, 0], "y": p[:, 1], "z": p[:, 2], "lamp": away.min(axis=0),
            "low": p[:, 1] < -0.2, "chip": (np.floor(p[:, 1] / 0.11).astype(int) * 7 + np.floor((p[:, 0] - p[:, 2]) / 0.17).astype(int) * 3) % 4,
            "axis": np.abs(p).argmin(axis=1),
            "way": 0.0, "w": 1.0, "swell": 0.0, "tide": -1.13, "glow": 0.0, "row": 0.0, "far": 0.0,
            "moon": 0.0, "moon_at": 0, "turn": 0.0, "second": 0.0, "rings": [], "spin": 0.0, "roll": 0.0}


def render(f, rgb):
    d, c, dt = f.state, f.colour, f.dt
    h, s = d["hero"], d["score"].follow(f, d["hero"])
    ear, beats = s.ear, dt / s.span
    x, y, z = d["x"], d["y"], d["z"]
    if f.discontinuity:
        d["rings"].clear()
        d["way"], d["w"], d["moon"], d["second"], d["far"], d["spin"] = 0.0, 1.0, 0.0, 0.0, 0.0, 0.0
    alive = float(min(1.0, 14 * f.energy))
    raging = s.storm > 0.5
    scene = s.scene % 4 if raging else -1

    def ease(name, to, up, down=None):
        d[name] = float(d[name] + (to - d[name]) * (1 - np.exp(-beats / (up if to > d[name] else down or up))))

    d["glow"] = 1.0 if h.note else float(d["glow"] * np.exp(-beats / 1.2))
    # --- the journey: stumps, logs, the slope, then the sea ---------------------------------
    if raging and d["way"] < 3:
        d["way"] = 3.0
    if d["way"] < 3:
        d["way"] += beats * alive / (48 if d["way"] < 1 else 64)
    afloat = d["way"] >= 3
    d["row"] += beats / 4                                  # one stroke of the oars a bar
    stroke = d["row"] % 1
    if afloat:
        tug = 0.4 + 1.8 * float(np.exp(-3.5 * stroke))
        d["w"] += beats * tug / (44 if raging else 70)
        d["far"] = min(1.0, d["far"] + beats / 300)
    if s.drop:
        d["spin"], d["second"] = 0.0, 0.0
        d["moon_at"] = s.drops - 1
        d["moon"] = 0.25
    d["swell"] += beats * (0.16 if raging else 0.11)
    ease("tide", (-0.98 if s.drops < 2 else -0.86) if raging else -1.13, 16.0)
    t = d["swell"]

    def level(a, b):
        return d["tide"] + 0.15 * np.sin(1.5 * a + 0.9 * b - 2.4 * t) + 0.10 * np.sin(2.1 * b - 1.2 * a - 1.5 * t)

    # Where the house is, and how it leans
    if d["way"] < 1:
        hx, hy, hz, slide = -0.62, 1.2, SIDE, 0.0
    elif d["way"] < 2:
        q = d["way"] - 1
        hx, hy, hz, slide = -0.62 + 1.77 * q, 1.2, SIDE, q
    elif not afloat:
        q = d["way"] - 2
        hx, hy, hz, slide = SIDE, 1.2 - 2.25 * q * q * (3 - 2 * q), SIDE, 0.0
    else:
        hx, hz = water(d["w"])
        hy, slide = float(level(hx, hz)) + 0.13, 0.0
        hy = min(max(hy, -1.2), -0.85)

    hx, hy, hz = float(hx), float(hy), float(hz)

    # --- the sea: indigo below the swell, with a bright lip ------------------------------------
    sea = level(x, z)
    under = sea - y
    wet = under > 0
    fade_in = np.clip((d["way"] - 1.6) / 0.8, 0, 1) if not afloat else 1.0
    lip = (np.abs(under) < 0.035) & (y < -0.2)
    deep = np.clip(1.1 - under * 1.3, 0.35, 1)
    paint = np.zeros((7, len(x)), np.float32)              # one row for each colour, mixed at the end
    paint[0] = wet * deep * (float((0.42 + 0.20 * ear.rumble * s.drive) * fade_in * alive))
    paint[1] = lip * float(0.8 * fade_in * alive)
    # each kick sends a ripple out over the water from the house
    if ear.beat and s.drive > 0.5 and afloat:
        d["rings"] = d["rings"][-3:] + [0.25]
    d["rings"] = [r + beats * 0.75 for r in d["rings"] if r < 3.4]
    out = np.hypot(x - hx, z - hz)
    for r in d["rings"]:
        paint[1] += ((np.abs(out - r) < 0.055) & wet) * ((1 - r / 3.6) * alive * (0.9 if raging else 0.45))

    # --- shore lamps, getting smaller -----------------------------------------------------
    small = 0.05 * (1 - d["far"]) + 0.02
    show = (1 - 0.75 * d["moon"]) * (0.5 + 0.5 * (1 - d["far"]))
    paint[5] = (d["lamp"] < small) * (show * alive * 0.9)

    # --- the moon, sliding out from behind a cloud -------------------------------------------
    ease("moon", float(raging), 1.0, 10.0)
    if d["moon"] > 0.02:
        mx, mz = MOONS[d["moon_at"] % 4]
        size = 0.62 if s.drops < 2 else 0.80
        gap = np.sqrt(np.square(x - mx) + np.square(y - 1.05) + np.square(z - mz))
        cloud = (x - mx) * 0.6 + (y - 1.05) + (z - mz) * 0.5 > 1.6 - 3.0 * d["moon"]   # the cloud's hard edge
        disc = (gap < size) & cloud
        dent = (gap > size * 0.55) & (gap < size * 0.68)
        paint[4] = disc * np.where(dent, 0.45, 0.95) * alive
        # its light on the water: dashes that change places on the snare
        near = np.minimum(np.abs(x - mx), np.abs(z - mz)) < 0.3
        path = near & (y < 0.25) & (y > -0.1 + (sea - 0.4)) | wet & (np.hypot(x - mx, z - mz) < 1.45)
        dash = d["chip"] == ear.beats // 2 % 4
        paint[4] += path * dash * ~disc * (d["moon"] * (0.45 + 0.45 * ear.crack) * alive)

    # --- window light. After the drop it turns once with the house, then rests on the moon ----------
    if raging and s.since < 900:
        d["spin"] = min(1.0, d["spin"] + beats / 32) if scene != 2 else d["spin"] + beats / 64
        ease("second", float(s.since > 32), 3.0)
    elif not raging:
        ease("second", 1.0 if s.drops else 0.0, 4.0)
    warm = min(1.0, 0.62 + 0.30 * h.level + 0.35 * d["glow"])
    inward = np.arctan2(-hz, -hx)
    aim = inward + 2 * np.pi * d["spin"]
    beam = d["moon"] * (0.45 + 0.55 * h.level) if raging else 0.0
    if beam > 0.03 and afloat:
        rise = y - hy - 0.42 * out                      # it climbs a little as it goes
        for k in range(2):
            if k and d["second"] < 0.02:
                continue
            to = aim + 0.62 * k
            hot = ((x - hx) * float(np.cos(to)) + (z - hz) * float(np.sin(to)) > 0.9856 * out) & (out > 0.6) & (np.abs(rise) < 0.30 + 0.16 * out)
            if scene == 3:                             # the two windows answer each other
                beam_k = beam * (1.0 if ear.beats // 4 % 2 == k else 0.25)
            else:
                beam_k = beam
            paint[3] += hot * (beam_k * (1.0 if k == 0 else d["second"]) * 0.85 * alive)

    # --- the boat in front, its rope and its oars ----------------------------------------------
    if afloat or d["way"] > 2:
        bx, bz = water(d["w"] + 0.52) if afloat else water(1.52)
        gone = 1.0 if afloat else np.clip((d["way"] - 2) * 2, 0, 1)
        by = float(level(bx, bz)) + 0.06
        bx, bz, by = float(bx), float(bz), min(max(by, -1.25), -0.95)
        boat = np.hypot(x - bx, z - bz)
        oar = 0.12 + 0.42 * (1 - (1 - stroke) ** 2)
        splash = (np.abs(boat - oar) < 0.035) & d["low"] & (y < -0.9)
        paint[1] += splash * ((1 - stroke) * 0.9 * gone * alive)
        lantern = (boat < 0.26) & (np.abs(x - bx) + np.abs(z - bz) < 0.36) & (y < by + 0.20) & (y > by - 0.16)
        paint[:, lantern] *= 0.0
        paint[6] = lantern * (0.95 * gone * alive)

    # --- the house: studs of timber, a pitched roof and its windows, over everything -----------------
    turn = 2 * np.pi * d["spin"] if raging and s.since < 34 else 0.0
    lean = float(0.10 * np.sin(2.4 * t)) if afloat else 0.0
    a, b = x - hx, z - hz
    v = y - hy + lean * (a + b)
    wide = np.maximum(np.abs(a), np.abs(b))
    house = (wide < 0.46) & (v > -0.26) & (v < 0.30 + 0.9 * np.maximum(0.54 - wide, 0))
    # along the wall: on a post the house is seen end on, so its boards run the other way
    along = np.where(d["axis"] == 0, a, np.where(d["axis"] == 2, b, v))
    # as it turns the window slides round the corner, is gone behind, and comes back
    facing = float(np.cos(turn)) > -0.2
    pane = np.abs(along - 0.34 * float(np.sin(turn)) + 0.15 * d["second"])
    pair = np.abs(along - 0.34 * float(np.sin(turn)) - 0.17 * d["second"])
    one = house & (pane < 0.115) & facing
    two = house & (pair < 0.115) & ~one & facing & (d["second"] > 0.05)
    frame = house & ((pane < 0.155) & facing | (pair < 0.155) & facing & (d["second"] > 0.05)) & ~one & ~two
    board = house & ~one & ~two & ~frame
    seam = np.abs((np.abs(along) / 0.10 + 0.5) % 1 - 0.5) < 0.16
    paint[:, house] = 0.0
    paint[2] = (board & ~seam) * (0.80 * alive)
    paint[3] += one * (warm * alive) + two * float(d["second"] * (0.5 + 0.5 * max(h.level, d["glow"])) * alive)
    paint[4] += one * (0.30 * d["glow"] * alive)
    # stumps to stand on, then logs to roll on
    if d["way"] < 2.02:
        d["roll"] = slide * 1.77
        place = (x + 0.62 - d["roll"] * 0.5) / 0.29
        log = (z > 0.9) & (y > 0.9) & (y < 1.06) & (np.abs((place + 0.5) % 1 - 0.5) < 0.13) & (np.abs(x - hx) < 0.75)
        paint[:, log] = 0.0
        paint[5] += log * (0.75 * alive)
    rgb += paint.T @ np.array([c[n] for n in ("indigo", "crest", "timber", "butter", "moon", "lamp", "lantern")], np.float32)
    np.minimum(rgb, 1.0, out=rgb)
