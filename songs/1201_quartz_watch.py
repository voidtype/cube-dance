"""Inside a quartz watch. A two-pronged silver crystal hums on one post, and beside it a line of
lamps halves that hum: each lamp is longer than the one before and blinks at half its pace. The
last and longest, along the front of the roof, only shows its two ends. It has not moved yet.

The drop is that lamp's one blink, and then a vermilion hand as long as the cube, which jumps
round the dial with a thud on every beat and quivers as it stops. The wedge it jumped across
glows behind it and each stab stamps a white mark at its tip. Every eight bars the works are
seen another way: hand upright, dial laid flat, two hands crossing, a stopwatch filling up.
The second drop starts on the stopwatch and has two hands. A breakdown is only the crystal
ringing up all four posts, with the slowest lamps breathing.
"""

import numpy as np

from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Now It's Time", "artist": "Mind Vortex", "bpm": 175, "seconds": 334}
SWATCHES = {"silver": "#b9cbe6", "lamp": "#ffc46b", "vermilion": "#ff2a08", "steel": "#33548c", "white": "#fff3e4"}
KNOBS = {"hand": Knob(1.0, 0.3, 1.3), "crystal": Knob(1.0, 0.2, 1.4)}

LAMPS = [(0, .12, .18), (0, .23, .31), (0, .36, .47), (0, .52, .67), (0, .72, .92), (1, .16, .42), (1, .50, .90)]
HOURS = 12


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T
    legs = [cube.route(1, 5), cube.route(5, 7), cube.route(7, 3)]  # round the front, back to the crystal
    lamps, cases = [], []
    for leg, a, b in LAMPS:
        idx, p = legs[leg]
        lamps.append(idx[(p > a) & (p < b)])
        cases.append(idx[(np.abs(p - a) < .008) | (np.abs(p - b) < .008)])
    idx, p = legs[2]
    last = idx[(p > .06) & (p < .94)]
    ends = idx[(np.abs(p - .09) < .03) | (np.abs(p - .91) < .03)]
    fork, up = cube.route(1, 3)
    prong = np.abs(x[fork] + 1.15) > .1
    # Two dials: one upright, seen from the front, and one lying flat
    dials = []
    for a, b in ((x, y), (x, -z)):
        dials.append((np.arctan2(a, b).astype(np.float32), np.hypot(a, b).astype(np.float32)))
    marks = [np.abs((d[0] / TAU * HOURS + .5) % 1 - .5) / HOURS * TAU * d[1] < .035 for d in dials]
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": at, "lamps": lamps, "cases": cases,
            "last": last, "ends": ends, "fork": fork, "up": up, "prong": prong, "dials": dials, "marks": marks,
            "back": z < 0, "tick": 0, "u": 9.0, "stamps": [], "ring": 0.0, "blink": 9.0, "on": 0.0, "calm": 0.0}


def off_by(angle, there):
    """How far round from the hand, -pi to pi."""
    return (angle - there + np.pi) % TAU - np.pi


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["stamps"].clear()
        st.update(u=9.0, blink=9.0, ring=0.0, on=0.0)
    alive = .3 + .7 * min(1.0, 3 * f.energy)
    phase = float(f.audio.beat) if f.audio.bpm else (f.t / s.span) % 1
    count = ear.beats

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    ease("on", float(s.drops > 0) * np.clip(s.storm * 2.2, 0, 1), .15 if s.since < 2 else 2.0)
    ease("calm", float(s.drive < .4 and s.drops > 0), 4.0)
    st["ring"] = 1.0 if h.note else st["ring"] * np.exp(-beats / .9)
    on, calm = st["on"], st["calm"]

    # --- the crystal: a shiver so quick it is a haze, tallest at the tips of its prongs
    idx, up = st["fork"], st["up"]
    reach = .36 + .14 * h.level + .14 * st["ring"] + .15 * calm
    along = (up - .16) / reach
    haze = np.clip(along, 0, 1) ** .6 * (along < 1) * st["prong"] + .55 * (up > .05) * (up < .16)
    shiver = .72 + .28 * np.sin(TAU * (g.grain[idx] + 9 * f.t))
    hum = (.30 + .35 * h.level + .55 * st["ring"]) * k["crystal"] * alive * (1 - .75 * on)
    rgb[idx] += c["silver"] * (haze * shiver * hum)[:, None]
    if calm > .01:  # with nothing to divide, the ring climbs all four posts and stands there in waves
        wave = np.sin(np.pi * 5 * g.up) ** 2 * np.abs(np.sin(np.pi * (f.t / s.span / 16 + g.quarter / 4)))
        rgb += c["steel"] * (g.post * (wave > .35) * wave * calm * (.35 + .5 * h.level) * (.75 + .25 * np.sin(TAU * (g.grain + 7 * f.t))))[:, None]

    # --- the lamps: each at half the pace of the one before
    show = 3 + s.opened // 12 if s.drops == 0 else 7
    dim = (1 - .92 * on) * alive
    for i, lamp in enumerate(st["lamps"]):
        rgb[st["cases"][i]] += c["lamp"] * (.16 * dim)
        if i >= show or calm > .5 and i < 4:
            continue
        lit = phase % .5 < .25 if i == 0 else phase < .5 if i == 1 else count >> (i - 2) & 1
        if lit:
            rgb[lamp] += c["lamp"] * ((.55 + .3 * (i > 3)) * dim)

    # --- the hand
    if ear.beat:
        st["tick"] += -1 if f.reverse else 1
        st["u"] = 0.0
    else:
        st["u"] += beats
    u, tick, step = st["u"], st["tick"], TAU / HOURS
    swing = 1 - np.exp(-7 * u) * np.cos(17 * u)
    scene = (s.scene + 3 * (s.drops > 1)) % 4
    if on > .01:
        flat = int(scene == 1)
        angle, r = st["dials"][flat]
        thud = np.exp(-u / .5)
        rgb += c["steel"] * (st["marks"][flat] * on * .75)[:, None]
        hands = [(tick - 1 + swing) * step]
        if s.drops > 1:
            hands.append(hands[0] + np.pi)
        for j, there in enumerate(hands):
            d = off_by(angle, there)
            ahead = np.cos(d)
            side = np.abs(np.sin(d)) * r
            arm = (ahead > 0) & (side < .36) | (ahead < 0) & (side < .13)
            swept = (d < 0) & (d > -step * 1.5) & (ahead > 0)  # where it was a moment ago
            rgb += c["vermilion"] * ((arm * (.85 + .4 * thud) + swept * ~arm * .75 * thud) * on * k["hand"])[:, None]
        if scene == 2:  # the minute hand comes the other way, a quarter as fast, across the back
            d = off_by(st["dials"][0][0], -(tick + swing - 1) * step / 2)
            rgb += c["silver"] * (((np.cos(d) > 0) & (np.abs(np.sin(d)) * st["dials"][0][1] < .28) & st["back"]) * on * .8)[:, None]
        elif scene == 3:  # the stopwatch: the dial fills behind the hand, then clears
            done = tick % HOURS
            turn = (angle % TAU) / TAU * HOURS
            full = (turn < done) & (turn % 1 > .22)
            rgb += c["vermilion"] * (full * on * .36)[:, None]
        elif scene == 0:  # the wheel that lets it go, on the back, a tooth to the beat
            teeth = (st["dials"][0][0] / TAU * 24 - (tick + swing) * .5) % 1 < .42
            rgb += c["steel"] * (teeth * st["back"] * on * (.30 + .5 * thud))[:, None]

    rgb *= s.light

    # --- the last lamp, and the marks each stab stamps
    st["blink"] = 0.0 if s.drop else st["blink"] + beats
    wait = (1 - on) * (.35 + .25 * np.cos(TAU * phase) * (s.togo < 16))
    rgb[st["ends"]] += c["vermilion"] * (wait * alive * max(s.hero_light, .5))
    if st["blink"] < 2.9:  # a full second
        rgb[st["last"]] = np.maximum(rgb[st["last"]], c["white"] * 1.0 if st["blink"] < .3 else c["vermilion"] * 1.3)
    if h.note and on > .3:
        st["stamps"] = st["stamps"][-3:] + [[0.0, tick, int(scene == 1)]]
    for stamp in st["stamps"]:
        stamp[0] += beats
        glow = np.exp(-stamp[0] / .6)
        if glow > .05:
            angle, r = st["dials"][stamp[2]]
            d = off_by(angle, stamp[1] * step)
            rgb += c["white"] * (((np.cos(d) > 0) & (np.abs(np.sin(d)) * r < .10)) * glow * on * s.hero_light)[:, None]
