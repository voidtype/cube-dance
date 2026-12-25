"""A power station switching on. Corners are transformers with humming yellow windings, edges are
lines with an open breaker in the middle, and every bass note throws one shut: two arms, a gap, a
blue-white arc.

The intro brings the yard up one transformer at a time. A breakdown is a power cut: red pilot lamps,
a voltmeter needle creeping round its dial, and a voice that puts single districts' windows back on.
Before the drop the knife switch stands open in the dark and falls in the last beat. It lands as a white
floor and a yellow wall, then the current laps the frame once and leaves the three phases running behind
it, red, yellow and blue. Later the generator's rotor turns in the frame, the city lights by district,
and fault currents race and meet. When those come round again the yard runs differently: finer bars, a
rotor lying on its side, faults that burst outwards. The second power cut has linemen's lamps walking the
dead lines. The second drop is a double-pole switch, floor at the front and roof at the back, both reaching halfway over, two currents
chasing each other, then two rotors arcing where they cross. Breakers go in opposite pairs from there on.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, turned

API = 1
SONG = {"title": "Power", "artist": "Netsky, Urbandawn", "bpm": 174, "seconds": 226}
SWATCHES = {"hum": "#ffb000", "red": "#ff1808", "yellow": "#ffc800", "blue": "#0a38ff",
            "arc": "#c4e4ff", "sodium": "#ff7a10"}
KNOBS = {"breakers": Knob(1.0, 0, 1.5), "hum": Knob(1.0, 0, 1.5)}
PADS = {"throw": Pad("fire", "arc"), "blackout": Pad("hold", "blue")}
ORDER = np.array([0, 5, 3, 6, 1, 4, 2, 7])  # the order the transformers come on


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    along = (p[np.arange(cube.n), axis] + 1) / 2
    # Twelve lines: which axis, and the two transformers at the ends
    ids = [np.flatnonzero(at.edge == e) for e in range(12)]
    line_axis = np.array([axis[i[0]] for i in ids])
    ends = np.array([[at.near[i[along[i].argmin()]], at.near[i[along[i].argmax()]]] for i in ids])
    pairs = [{int(a), int(b)} for a, b in ends]
    facing = [pairs.index({7 - a for a in q}) for q in pairs]  # the line right across the cube
    # Once round the frame: floor 0-1, far wall 1-2, roof 2-3, hinge wall 3-4. For a switch on either side.
    lap = {side: ((np.arctan2(at.y, at.x * side) / (np.pi / 2) + 1.5) % 4).astype(np.float32) for side in (-1, 1)}
    windows = np.floor(cube.xyz * 9).astype(int)
    code = np.sin(windows @ np.array([12.99, 78.23, 37.72])) * 43758.5
    return {"bass": Hero("bass"), "voice": Hero("voice"), "score": Score(), "at": at, "axis": axis,
            "u": along, "ids": ids, "line_axis": line_axis, "ends": ends, "win": (code % 1.0).astype(np.float32),
            "heat": np.zeros(8), "town": np.zeros(8), "age": np.full(12, 99.0), "glow": np.zeros(12),
            "now": 0, "turn": 0.0, "crawl": 0.0, "thump": 0.0, "volts": 0.0, "dead": -1, "count": 0,
            "fault": 0.0, "phase": 0, "spark": 9.0, "sparkline": 0,
            "thrown": (0, facing[0]), "throw_age": 9.0, "facing": facing, "lap": lap, "linemen": Walkers(cube, 3)}


def render(f, rgb):
    st, c, g, cube = f.state, f.colour, f.state["at"], f.cube
    hero, voice = st["bass"], st["voice"]
    s = st["score"].follow(f, hero)
    ear, dt = s.ear, f.dt
    voice.hear(f.audio, ear, dt, s.span)
    beats = dt / s.span * (0 if f.freeze else -1 if f.reverse else 1)
    step = abs(beats)
    if f.discontinuity:
        st["age"][:], st["glow"][:], st["heat"][:], st["town"][:] = 99.0, 0, 0, 0
        st["spark"], st["volts"] = 9.0, 0.0
    alive = min(1.0, 3 * f.energy)
    storm, quiet = s.storm, 1 - s.drive
    raging = storm > 0.5
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-step / 0.35)
    if ear.beat:
        st["count"] += 1
        st["phase"] = st["count"] % 3
        # In the later drops one district trips out every two bars
        st["dead"] = int(ORDER[st["count"] // 8 % 8]) if s.drops > 1 and raging else -1
    st["crawl"] += beats * (0.25 + 0.5 * s.drive)
    st["turn"] += beats * (0.05 + 0.10 * storm)
    st["fault"] += beats * 0.5
    st["age"] += step
    st["spark"] += step
    st["glow"] *= np.exp(-step / (0.9 if hero.on else 0.35))
    st["town"] *= np.exp(-step / 5.0)
    scene = (s.scene + (1 if s.drops > 1 else 0)) % 4 if raging else -1
    again = raging and (s.scene // 4) % 2 == 1  # the second time round the yard runs differently
    u, axis, near = st["u"], st["axis"], g.near
    phases = np.stack((c["red"], c["yellow"], c["blue"]))

    # --- transformers: windings that crawl out from a corner ------------------------------
    up = min(8, 1 + s.opened // 8) if not s.drops else 8
    want = np.zeros(8)
    if s.drive > 0.4:
        want[ORDER[:up]] = 0.45
        want[ORDER[st["count"] % up]] = 1.0  # the load is passed round the yard, one a beat
    if raging:
        want *= 0.5
    st["heat"] += (want - st["heat"]) * (1 - np.exp(-step / 0.25))
    coil = (g.arm * 5 - st["crawl"]) % 1.0 < 0.42
    reach = g.arm < 0.36
    rgb += c["hum"] * (st["heat"][near] * coil * reach * 0.8 * f.knob["hum"] * alive)[:, None]

    # --- the power cut -------------------------------------------------------------------------
    hush = np.clip(s.togo / 4, 0, 1) ** 1.5 if not raging and s.since > 3 else 1.0
    cut = quiet * (s.calm > 2) * alive
    if cut > 0.01:
        blink = 0.25 + 0.75 * max(0.0, np.sin(np.pi * st["fault"] / 2)) ** 2
        rgb += c["red"] * ((g.gaps.min(axis=1) < 0.09) * (g.y > 0) * cut * blink)[:, None]
        # The voltmeter: a needle creeping round, with a ghost of where it has been
        goal = np.clip(1 - s.togo / 32, 0, 1) if s.togo < 90 else np.clip(s.calm / 64, 0, 1) * 0.6
        st["volts"] += (goal + 0.04 * voice.level - st["volts"]) * (1 - np.exp(-step / 1.5))
        a = np.pi * (1.15 - 1.3 * st["volts"])
        second = s.drops > 0  # the other pair of walls, read from the other side
        angle = np.arctan2(g.y, -g.z if second else g.x)
        off = (a - angle + np.pi) % (2 * np.pi) - np.pi
        dial = np.abs(g.x if second else g.z) > 0.8
        rgb += c["arc"] * ((np.abs(off) < 0.08) * dial * cut)[:, None]
        rgb += c["hum"] * ((off < -0.08) * (off > -0.95) * dial * cut * 0.75)[:, None]
        tail = np.abs(np.abs(off) - np.pi) < 0.32  # the needle's red counterweight, straight across the dial
        rgb += c["red"] * (tail * dial * cut * 0.9)[:, None]
        if second:  # linemen walk the dead lines, a step on every beat
            st["linemen"].move(step * 0.5 * st["thump"] + step * 0.06)
            rgb += c["arc"] * (st["linemen"].light(0.24).max(axis=1) * cut)[:, None]
    if voice.note and not raging:
        st["town"][int(cube.rng.integers(8))] = 1.0
    lamp = st["town"][near] * (st["win"] > 0.5) * (g.arm < 0.9)
    rgb += c["sodium"] * (lamp * (0.04 + 0.7 * cut) * alive)[:, None]

    # --- the grid is live ----------------------------------------------------------------------
    if storm > 0.02:
        power = storm * (0.9 + 0.5 * st["thump"])
        if scene == 0:  # three phases: four parallel bars at a time, cut in moving blocks
            on = axis == st["phase"]
            block = (u * 2 - ear.beats * 0.5 - st["crawl"]) % 1.0 < 0.62
            if again:  # finer bars, and the two halves of the yard run against each other
                way = np.where(g.across > 0, 1, -1)
                block = (u * 4 - way * (ear.beats * 0.5 + st["crawl"])) % 1.0 < 0.5
            rgb += phases[axis] * (on * block * power)[:, None]
            # The yellow phase never lets go: two far posts stand solid and swap with the other two each bar
            stand = g.post & ((g.x * g.z > 0) == (st["count"] // 4 % 2 == 0))
            rgb[stand] = c["yellow"] * (storm * (0.7 + 0.3 * st["thump"]))
            last = axis == (st["phase"] - 1) % 3
            rgb += phases[axis] * (last * ~stand * block * 0.5 * st["thump"] * storm)[:, None]
        elif scene == 1:  # the rotor: three poles turning, cut by the frame
            for way in (1, -1)[:2 if s.drops > 1 else 1]:
                q = turned(cube.xyz, 0.0, 0.5 * way, (1.45 if again else 0.35) * way)
                spin = np.arctan2(q[:, 2], q[:, 0]) / (2 * np.pi) - way * st["turn"]
                pole = (spin * 3) % 1.0
                blade = pole < (0.30 if s.drops < 2 else 0.20)
                hue = np.floor(spin * 3).astype(int) % 3
                rgb += phases[hue] * (blade * power * 0.95)[:, None]
                rgb += c["arc"] * ((pole < 0.025) * storm * 0.8)[:, None]
                if way == 1:
                    first = blade
                else:
                    both = first & blade  # neither colour where they cross, only the arc
                    rgb[both] = c["arc"] * storm * (0.55 + 0.45 * st["thump"])
        elif scene == 2:  # the city by district, two far corners at a time
            here = int(ORDER[ear.beats // 2 % 8])
            for k, d in enumerate((here, 7 - here)):
                lit = (near == d) * (st["win"] > (0.35 if k or s.drops < 2 else -1))  # later the first is solid
                rgb += (c["sodium"] if k else c["yellow"]) * (lit * power)[:, None]
            old = int(ORDER[(ear.beats // 2 - 1) % 8])
            rgb += c["blue"] * (((near == old) | (near == 7 - old)) * (st["win"] > 0.6) * 0.4 * storm)[:, None]
        elif scene == 3:  # fault currents: run the lines from both ends and meet on the beat
            head = 0.5 * min(1.0, f.audio.beat)
            side = np.minimum(u, 1 - u)
            if again:  # they burst out of the middle instead
                side = 0.5 - side
            tail = (side < head) & (side > head - 0.16)
            pair = axis != st["phase"]
            rgb += phases[axis] * (tail * pair * storm)[:, None]
            rgb += c["arc"] * ((side < 0.07 if again else side > 0.43) * pair * st["thump"] * storm)[:, None]
        if st["dead"] >= 0:
            rgb[near == st["dead"]] *= 0.03

    # --- the bass throws a breaker -------------------------------------------------------------
    if hero.note:
        live = set(ORDER[:up].tolist())
        ok = [e for e in range(12) if e != st["now"] and (st["ends"][e][0] in live or st["ends"][e][1] in live)
              and (scene != 0 or st["line_axis"][e] != st["phase"])]
        if ok:
            e = int(ok[int(cube.rng.integers(len(ok)))])
            st["now"] = e
            for line in (e, st["facing"][e])[:2 if s.drops > 1 else 1]:  # in pairs after the second switch
                st["age"][line], st["glow"][line] = 0.0, 1.0
    if s.drive > 0.4 and not raging and s.opened:  # between drops the last breaker thrown stays shut
        st["glow"][st["now"]] = max(st["glow"][st["now"]], 0.5)
    if ear.snap and s.drive > 0.4:  # the snare knocks sparks off a post
        st["spark"], st["sparkline"] = 0.0, (st["sparkline"] + 1) % 4

    rgb *= (1 - (0.45 if s.drops < 2 else 0.22) * hero.shine) * s.light * hush * (1 - f.pad["blackout"].held)

    fall = 1 - st["spark"] * 0.9
    if fall > 0:
        height = (g.y + 1) / 2
        post = g.post & (g.quarter == st["sparkline"])
        hot = np.exp(-np.maximum(height - fall, 0) * 5) * (height > fall) * (g.grain > 0.55)
        rgb += c["sodium"] * (post * hot * fall * s.light * 0.9)[:, None]

    strong = f.knob["breakers"] * alive * s.hero_light * (0.15 + 0.85 * hush)
    for e in np.flatnonzero(st["glow"] > 0.04):
        i, age = st["ids"][e], st["age"][e]
        gap = np.abs(u[i] - 0.5)
        open_ = 0.20 * max(0.0, 1 - age / 0.30)  # the arms close in under a third of a beat
        arms = gap > open_
        rgb[i] += c["hum"] * (arms * st["glow"][e] * strong)[:, None]
        jag = np.sin(60 * u[i] + 40 * age) * np.sin(97 * u[i] - 23 * age) > -0.2
        zap = np.exp(-age / 0.35)
        if age < 0.6:  # and the surge runs out from the gap to both ends
            rgb[i] += c["arc"] * ((np.abs(gap - 0.9 * age) < 0.07) * 1.2 * strong)[:, None]
        rgb[i] += c["arc"] * ((gap < 0.20) * np.where(arms, 1.0, jag) * zap * 1.5 * strong)[:, None]

    # --- the main switch -------------------------------------------------------------------------
    # Hinged on one bottom edge. It stands open in the dark, falls in the last beat, and lands on the drop.
    # From the second drop on it's a double-pole: the back half is the same switch upside down.
    if s.since < 3.2:
        side = -1 if s.drops % 2 == 0 else 1  # the other wall each time
        double = s.drops > 1
        lap = st["lap"][side]
        back = (g.z < 0) & double
        if double:
            lap = np.where(back, (lap + 2) % 4, lap)
        run = max(0.0, s.since - 1) / 2.2  # it holds for a beat, then the current laps the frame
        start = 2.5 if double else 2.7  # the current is thrown part of the way across the next face
        head, tail = start + (4 - start) * min(1.0, run * 1.5), 4.05 * run
        lit = (lap < head) & (lap >= tail)
        rgb *= (lap < tail)[:, None]  # dark ahead of it, the grid live behind it
        blade = lit & ((lap < 1) | (lap > head - 0.2) & (run > 0 or not double))
        punch = (1.0 if s.since < 1 else 0.85) * (1 - f.pad["blackout"].held)
        wall = lit & ~blade
        rgb[wall & ~back] = c["yellow"] * punch
        rgb[wall & back] = c["blue"] * punch
        rgb[blade] = c["arc"] * punch
    elif s.togo < 4 and s.since > 20 and (not raging or s.togo < 1):
        side = -1 if s.drops % 2 == 1 else 1
        a = np.pi / 2 * (1 - np.clip(1 - s.togo, 0, 1) ** 2)
        px, py = (g.x * side + 1) * 1.3, (g.y + 1) * 1.3
        if s.drops:
            px, py = np.where(g.z < 0, 2.6 - px, px), np.where(g.z < 0, 2.6 - py, py)
        dist = np.abs(-np.sin(a) * px + np.cos(a) * py)
        rgb += c["red"] * ((dist < 0.09) * 0.8 * alive * np.clip(4 - s.togo, 0, 1))[:, None]
    # --- the pad: throws the darkest pair of lines, over everything, even while the switch is landing
    if f.pad["throw"].pressed:
        level = np.array([rgb[i].max(axis=1).mean() for i in st["ids"]])
        e = int(np.argmin(level + level[st["facing"]]))
        st["thrown"], st["throw_age"] = (e, st["facing"][e]), 0.0
    if st["throw_age"] < 2:
        age = st["throw_age"]
        for e in st["thrown"]:
            i = st["ids"][e]
            gap = np.abs(u[i] - 0.5)
            shut = gap > 0.20 * max(0.0, 1 - age / 0.30)
            rgb[i] = np.maximum(rgb[i], c["hum"] * (shut * (1 - age / 2))[:, None])
            hot = shut & (gap < 0.12 + 0.5 * age) & (age < 0.8)
            rgb[i[hot]] = c["arc"]
        st["throw_age"] += max(step, dt / s.span * 0.5)  # it still finishes when the picture is frozen
    f.light("throw", c["arc"], 0.2 + 0.8 * hero.shine)
