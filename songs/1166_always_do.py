"""Hitting the mark. One corner of the stage floor has a cross of lime tape on it, and it always glows. An actor
crosses the dark, one step a beat, two feet of coloured light, and stops with both precisely on the cross.
Only then does the lamp find him, and its beam fills the whole post above him. In the drop the entire theatre, scenery and
lamp together, has been put down a metre and a half to one side: the pool falls on empty boards while he walks out to
the old place, and then the light comes over to him. New set, new coat, every eight bars: curtains, a staircase, a moon,
blinds. The lead plays the scenery, one flat a note. Later the sets lean, and slide home after the lamp does."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Always Do (Extended Mix)", "artist": "Above & Beyond and Mat Zo", "bpm": 128, "seconds": 390}
SWATCHES = {"tape": "#8cff00", "lamp": "#ffdca8",
            "velvet": "#e00830", "gilt": "#ff8a10", "cobalt": "#1030ff", "ice": "#30c8ff",
            "plum": "#7a10e0", "pink": "#ff48a8", "teal": "#00a088", "rust": "#ff4a10"}
SETS = (("velvet", "gilt", "ice"), ("cobalt", "ice", "gilt"), ("plum", "pink", "ice"), ("teal", "rust", "pink"))
MARK = 1        # the corner with the tape on it
CYCLE = 32      # beats to a night


def setup(cube):
    ways = []
    for a, b in ((4, 5), (4, 0)):                          # in from the far corner, by either wing
        one, two = cube.route(a, b), cube.route(b, MARK)
        ways.append((np.concatenate((one[0], two[0])), np.concatenate((one[1], two[1] + 1)).astype(np.float32)))
    x, y, z = cube.xyz.T.astype(np.float32)
    mark = np.zeros(cube.n, bool)
    mark[cube.corner[MARK]] = True
    far = np.linalg.norm(cube.xyz - cube.corner_xyz[MARK], axis=1)
    front = z > 0.95
    return {"tone": Hero("lead", 300, 1300), "score": Score(), "at": Place(cube), "ways": ways,
            "x": x, "y": y, "z": z, "mark": mark, "clear": np.clip((far - 0.45) / 0.05, 0, 1).astype(np.float32),
            "floor": front & (y < -0.95), "gantry": front & (y > 0.95), "front": front,
            "home": float(cube.corner_xyz[MARK][0]), "clock": 0.0, "night": 0, "flat": 0,
            "flats": np.zeros(4), "hit": 0.0, "big": 0.0, "was": 0.0}


def scenery(kind, x, y, z):
    """Which lights a set touches, and which of its four flats each belongs to."""
    if kind == 0:                                           # curtains, drawn back in folds
        return (np.abs(x) > 0.55) & ((np.abs(x) * 5.0) % 1 < 0.62) & (z < 0.95), (x > 0) * 2 + (y > 0)
    if kind == 1:                                           # a staircase, going up to the wing
        step = np.floor((x + 1.3) / 0.65)
        return y < -1.2 + 0.75 * np.maximum(step, 0), step.astype(int) % 4
    if kind == 2:                                           # a big moon, only its rim
        r = np.sqrt(x * x + (y - 0.5) ** 2 + (z + 0.3) ** 2)
        return np.abs(r - 1.5) < 0.26, (x > 0) * 2 + (y > 0.5)
    lean = (x + 0.9 * y + 0.4 * z) / 1.35                   # light through blinds
    return lean % 1 < 0.36, np.floor(lean).astype(int) % 4


def render(f, rgb):
    st, c = f.state, f.colour
    tone = st["tone"]
    s = st["score"].follow(f, tone)
    ear, beats = s.ear, f.dt / s.span
    x, y, z = st["x"], st["y"], st["z"]
    alive = min(1.0, 3 * f.energy)
    playing = s.drive > 0.5
    big = s.storm > 0.45 or s.drops > 0 and s.drive > 0.6
    st["big"] += (big - st["big"]) * (1 - np.exp(-beats / (0.05 if big else 1.5)))

    # One night is 32 beats. Steps land on the beat.
    st["clock"] += beats
    if ear.beat and abs(st["clock"] - round(st["clock"])) < 0.3:
        st["clock"] = float(round(st["clock"]))
    if f.discontinuity:
        st["clock"], st["flats"][:] = 0.0, 0
    if s.drop:
        st["clock"], st["night"] = 0.0, 3 if s.drops % 2 else 4   # blinds first, then the curtains
    elif st["clock"] >= CYCLE:
        st["clock"] -= CYCLE
        st["night"] += 1
    t, kind = st["clock"], st["night"] % 4
    back, fore, coat = (c[k] for k in SETS[kind])
    due = 8 if big else 16                                  # the beat he reaches the mark
    if not playing and not big:
        t = due + 4.0                                       # a breakdown: he just stands there
    there = t >= due
    if there and st["was"] < due:
        st["hit"] = 1.0
    st["was"] = t
    st["hit"] *= np.exp(-beats / 1.2)
    leaving = np.clip((CYCLE - 2 - t) / 0.3, 0, 1)

    # The theatre, put down in the wrong place
    over = np.clip((t - due) / 1.5, 0, 1)
    over = over * over * (3 - 2 * over)                     # the lamp coming over to him
    off = 1.5 if big else 0.0
    shift = off * (1 - over if s.drops >= 2 else 1)
    if tone.note:
        st["flat"] = (st["flat"] + 1) % 4
        st["flats"][st["flat"]] = 1.0
    st["flats"] *= np.exp(-beats / 0.8)
    tilt = 0.32 if s.drops >= 3 else 0.0
    shape, flat = scenery(kind, x - shift - tilt * y, y, z)
    lit = st["flats"][flat]
    show = shape * st["clear"] * leaving * alive
    dim = 0.05 + 0.33 * st["big"]
    wall = show * (dim * (0.6 + 0.4 * ear.thump) + 0.16 * lit) * (1 - 0.9 * lit * st["big"])
    trim = show * lit * (0.10 + 0.95 * st["big"])

    # The lamp: a hard pool on the boards, and all of the post when it's right above him
    lamp_x = st["home"] + off * (1 - over)
    on = there * leaving if off == 0 else leaving
    if not playing and not big:
        on = 0.12 + 0.75 * tone.level * tone.shine
    beam = np.abs(x - lamp_x) < 0.30
    found = np.clip(1 - abs(lamp_x - st["home"]) / 0.3, 0, 1)
    pool = beam * (st["floor"] | st["gantry"] | st["front"] * (np.abs(y) < 0.96))
    pool = pool * on * alive * (0.55 + 0.25 * ear.thump * playing + 0.45 * st["hit"] + 0.15 * found)
    tape = st["mark"] * (0.45 + 0.35 * tone.shine + 0.9 * st["hit"]) * min(1.0, 0.25 + alive)
    pool = pool * (1 - 0.8 * st["mark"])

    layers = np.stack((wall * s.light, trim * s.light, pool * s.light, tape * s.hero_light), 1).astype(np.float32)
    rgb += layers @ np.stack((back, fore, c["lamp"], c["tape"])).astype(np.float32)

    # The actor: two feet, one step a beat, both on the cross at the end
    idx, way = st["ways"][st["night"] % 2]
    stride, beat = 2.0 / due, min(t, due)
    step = np.floor(beat)
    swing = np.clip((beat - step) / 0.25, 0, 1)
    lead, rear = min(2.0, stride * (step + swing)), min(2.0, stride * max(0.0, step - 1 + swing))
    if there:
        lead, rear = 1.985, 1.915
    foot = np.maximum(np.abs(way - lead) < 0.028, 0.75 * (np.abs(way - rear) < 0.028))
    cloth = (way > rear) & (way < lead)
    rgb[idx] += coat * ((foot * (1.0 + 0.3 * there) + 0.22 * cloth) * leaving * alive * s.hero_light)[:, None]
