"""A limbo bar. One blazing white pole lies level across the cube and drops a notch every phrase, and nothing is ever
lit above it. Amber dancers fill the floor and spring up the posts in turn until they touch it, and blue sweat runs down
the walls, flying on the snare. The shout makes the pole flare. The chorus puts it on the floor: the whole bottom of the
cube bounces a few lamps high while sweat rains from the ceiling. Then the crowd throws it up the posts and it slams
down, and a second pole squashes what's left. Every other drop opens with the pole seesawing, dots sliding to the low end.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Get Low", "artist": "Lil Jon & The East Side Boyz, Ying Yang Twins", "bpm": 101, "seconds": 335}
SWATCHES = {"pole": "#fff6e4", "amber": "#ff8a00", "sweat": "#1f6bff"}
NOTCHES = (0.97, 0.68, 0.42, 0.16, -0.10, -0.34, -0.55)


def setup(cube):
    g = Place(cube)
    n32 = lambda v: np.asarray(v, np.float32)
    lane = n32(cube.rng.random(len(cube.runs))[g.run])
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "x": n32(g.x), "y": n32(g.y), "up": n32(g.up),
            "wall": np.minimum(np.abs(g.x), np.abs(g.z)) > 0.72, "post": g.post, "even": g.quarter % 2 == 0,
            "around": n32(g.around), "lane": lane, "shift": 9 * lane, "pace": 0.6 + 0.8 * lane,
            "clock": 0.0, "bar": 0.97, "rest": 0.0, "drip": 0.0, "shout": 0.0, "snare": 0.0}


def sweat(m, long):
    """Beads running down the walls, each with a hard front and a tail."""
    run = (m["up"] * 1.5 + float(m["drip"]) * m["pace"] + m["shift"]) % 1.0
    return np.clip(1.25 - run / long, 0, 1) * m["wall"]


def render(f, rgb):
    m, c, a = f.state, f.colour, f.audio
    h, y, wall = m["hero"], m["y"], m["wall"]
    s = m["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        m.update(rest=0.0, shout=0.0, snare=0.0)
    m["clock"] += beats
    if a.bpm:
        m["clock"] += ((a.beat - m["clock"] + 0.5) % 1 - 0.5) * min(1, 8 * f.dt)
    if s.drop:
        m["clock"] = 0.0
    clock = float(max(0.0, m["clock"]))
    alive = float(min(1.0, 3 * f.energy))
    m["shout"] = 1.0 if h.note else float(m["shout"] * np.exp(-beats / 0.35))
    m["snare"] = 1.0 if s.ear.snap else float(m["snare"] * np.exp(-beats / 0.4))
    m["drip"] = (m["drip"] + beats * (0.30 + 0.25 * float(s.ear.air))) % 1000.0
    low = s.storm > 0.75 and (f.track is not None or s.since < 64)
    hop = abs(float(np.sin(np.pi * clock)))
    thud = float(np.exp(-(clock % 1) / 0.22))
    drive, light = float(min(1, s.drive)), float(s.light)
    blaze = float((0.72 + 0.35 * m["shout"] + 0.2 * h.level) * max(alive, 0.2) * s.hero_light)
    # posts take turns to jump, so one at the front is always up
    turn = m["even"] == (int(clock) % 2 == 0)
    tail = 0.15 + 0.15 * m["snare"]
    amber = c["amber"] * light
    blue = c["sweat"] * light

    if not low:
        m["rest"] += beats
        step = min(len(NOTCHES) - 1, int(m["rest"] // 16))
        # it falls a notch with a little bounce
        m["bar"] += (NOTCHES[step] - m["bar"]) * (1 - float(np.exp(-beats / 0.18)))
        bar = float(m["bar"])
        under = y < bar - 0.12
        wet = sweat(m, tail) * under
        # pegs left at the notches it has been through, cold
        for old in NOTCHES[:step]:
            wet = np.maximum(wet, 0.5 * ((np.abs(y - old) < 0.025) & m["post"]))
        # dancers on the floor, shuffling a step on every beat
        shuffle = clock // 1 + min(1.0, (clock % 1) / 0.3)
        w = (m["around"] * 16 - shuffle * 0.5) % 1.0
        crowd = (w < 0.18 + 0.14 * drive) & (y < -0.70) & under
        # and up the posts until they touch the pole, then down again
        room = bar - 0.14 + 0.98
        tall = -0.98 + room * np.where(turn, 0.25 + 0.75 * hop, 0.25)
        tall = np.where(wall, tall, -2.0).astype(np.float32)
        leap = (y < tall) & (y > tall - (0.25 + 0.35 * drive)) & wall
        glow = (crowd | leap) * float((0.70 + 0.4 * thud) * alive)
        wet[crowd | leap] = 0
        rgb += np.multiply.outer(glow, amber).astype(np.float32)
        rgb += np.multiply.outer(wet, blue * float((0.7 + 0.5 * m["snare"]) * alive)).astype(np.float32)
        pole = np.abs(y - bar) < 0.105
        rgb[pole] = c["pole"] * blaze
        return

    # --- all the way down
    m["rest"], m["bar"] = 0.0, 0.97
    scene = int(s.scene) % 3
    seesaw = scene == 0 and s.drops % 2 == 1
    p = clock % 8
    line, base, roof, second = np.float32(-0.93), -0.93, 2.0, None
    if seesaw:
        lean = float(np.sin(np.pi * (clock / 4 + 0.5)))  # one bar each way
        lean = float(np.sign(lean)) * abs(lean) ** 0.5
        line = -0.93 + 0.42 * (1 + lean * m["x"])
    elif scene == 1:
        up = float(np.clip((p - 4) / 3.2, 0, 1) ** 0.6 * (1 - np.clip((p - 7.6) / 0.4, 0, 1) ** 2))
        base = -0.93 + 1.75 * up
        line = np.float32(base)
    elif scene == 2:
        second = -0.30 - 0.16 * thud
        roof = second
    # the bottom of the cube is packed, and opposite corners take turns to jump
    tall = 0.30 + (0.75 + 0.2 * m["shout"]) * np.where(turn, hop, 0.3 * hop)
    top = np.maximum(line, -0.93) + tall if scene != 1 or p < 4 else np.maximum(-0.93 + tall, base)
    strip = (y < np.minimum(top, roof)) & (wall | (y < line + 0.36))
    if scene == 1 and p < 1.6:
        # the slam throws a splash up every post, which falls straight back
        splash = -0.95 + 1.8 * float(np.sin(np.pi * p / 1.6))
        strip |= (np.abs(y - splash) < 0.16) & wall
    wet = sweat(m, tail)
    # the ceiling drips too: blue pieces on the top rails that slide on the beat
    slide = (m["around"] * 8 + clock * 0.25) % 1.0
    wet = np.maximum(wet, (y > 0.70) & (slide < 0.12 + 0.2 * m["snare"]))
    wet[strip] = 0
    hit = float(np.exp(-s.since / 1.2))
    rgb += np.multiply.outer(strip * float((0.75 + 0.45 * thud + 0.3 * hit) * alive), amber).astype(np.float32)
    rgb += np.multiply.outer(wet, blue * float((0.75 + 0.5 * m["snare"]) * alive)).astype(np.float32)
    pole = np.abs(y - line) < 0.08
    rgb[pole] = c["pole"] * min(1.15, blaze * (0.62 + 0.4 * thud) + 0.5 * hit)
    if second is not None:
        rgb[np.abs(y - second) < 0.09] = c["pole"] * blaze
    # dots racing along the pole, each with a gap of dark cut round it
    pace = -clock / 2 if scene == 1 else clock / 2
    if seesaw:
        pace = clock // 4 * 2 + min(1.0, (clock % 4) / 1.5) * 2
    w = (m["around"] * 8 - pace) % 1.0
    on_pole = pole & ~m["post"]
    rgb[on_pole & (w < 0.46)] = 0
    rgb[on_pole & (w > 0.08) & (w < 0.38)] = c["amber"] * float((0.8 + 0.4 * thud) * alive * light)
