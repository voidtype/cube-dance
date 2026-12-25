"""A letter to a reggae hero, sung by a busker under one swinging bulb.

The bulb hangs from the top front rail and sways over four beats; its hard-edged pool of tungsten light slides
over the floor rails and brightens with the voice. A foot taps the kick, left corner then right.
One twisted thread is the letter: every off-beat guitar chop sews one more stitch along the frame. At first there's
only red; after the first drop gold brings it home and green takes it out again, and then it unpicks itself. By the end the whole letter stays up.
Other verses rock three tilted ribbons, throw three short shuttles, or cross a red sheet with a green one: gold
where they overlap.
Each time the bass stops, the thread is dropped: black, but for the bulb and one long white stitch on two sides, jumping on with each chop. The
bass comes back as one of four things: all three threads yanked across the cube, two wide ribbons snapping over
each other, a great knot pulled tight in one corner until a second ties itself opposite, or the red, gold and green flag rocking from beat to beat.
In the breakdown only the rim of the bulb's light swings through the posts, with three loose lengths of gold. The
guitar's return whips the threads away into the dark, then the bass opens the flag. From there the drops
last longer, white needles race home through them, and there are twice as many shuttles.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, inside, skin, slab, turned

API = 1
SONG = {"title": "Mr. Bobby", "artist": "", "bpm": 0, "seconds": 229}
SWATCHES = {"red": "#FF1408", "gold": "#FFA800", "green": "#00D030", "bulb": "#FF9A48", "spark": "#FFE9C0"}

HOME, FAR = 3, 4                               # the bulb's corner, high in front, and the one opposite
LEGS = ((4, 2, 1), (2, 1, 4), (1, 4, 2))       # three ways across that share no rail
STITCH = 0.25                                  # of a rail


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    legs = []
    for leg in LEGS:
        far = np.full(cube.n, -1.0, np.float32)
        turn = np.zeros(cube.n, np.float32)
        here = HOME
        for k, step in enumerate(leg):
            idx, along = cube.route(here, here ^ step)
            axis = {4: 0, 2: 1, 1: 2}[step]
            a, b = (j for j in range(3) if j != axis)
            mid = (cube.corner_xyz[here] + cube.corner_xyz[here ^ step]) / 2 * 0.95
            new = far[idx] < 0
            far[idx[new]] = k + along[new]
            turn[idx[new]] = (np.arctan2(xyz[idx, b] - mid[b], xyz[idx, a] - mid[a]) / (2 * np.pi))[new]
            here ^= step
        idx = np.flatnonzero(far >= 0)
        legs.append((idx, far[idx], turn[idx]))
    gap = np.linalg.norm(xyz[:, None] - cube.corner_xyz[None], axis=2).astype(np.float32)
    return {"chop": Hero("stab", 500, 2000), "voice": Hero("voice"), "score": Score(fade=False),
            "xyz": xyz, "legs": legs, "gap": gap, "clock": 0.0, "sewn": 1.0, "head": 1.0,
            "hit": 0.0, "foot": 0, "tap": 0.0, "loose": 0.0,
            "rest": 0.0, "since": 999.0, "whip": 999.0, "out": 0.0, "hush": 0.0, "step": 0, "swing": 0.0,
            "drops": 0, "late": False, "writing": False, "from": 0.0}


def thread(rgb, leg, colour, start, end, power, twist=0.0, duty=0.62):
    """A twisted cord from start to end, in rails."""
    idx, u, turn = leg
    on = (u >= start) & (u <= end)
    if not on.any():
        return
    idx, u, turn = idx[on], u[on], turn[on]
    cord = ((u / STITCH + turn - twist) % 1.0 < duty) * power
    rgb[idx] += cord[:, None] * colour


def needle(rgb, leg, at, colour, power, size=0.13):
    idx, u, _ = leg
    near = np.abs(u - at) < size
    rgb[idx[near]] = np.maximum(rgb[idx[near]], colour * power)


def big_one(rgb, st, c, t, power):
    """The bass is back: ``t`` beats ago. Four shapes in turn, the next four the other way round."""
    n = st["drops"] - 1
    other = bool(n // 4 % 2)
    first = t < 1
    q, colours = st["swing"], (c["red"], c["gold"], c["green"])
    xyz = st["xyz"] * np.array([-1 if other else 1, 1, 1], np.float32)
    kind = n % 4
    if kind == 0:
        # All three threads yanked across at once, solid at first
        end, tail = 0.9 + 2.1 * min(1.0, t / 1.5), 2 * np.clip((t - 4) / 5, 0, 1)   # the last rail holds
        for k, leg in enumerate(st["legs"]):
            way = (leg[0], 3 - leg[1], leg[2]) if other else leg
            thread(rgb, way, colours[k], tail, end, power, q / 3, duty=1.01 if t < 2 else 0.62)
            if t < 2.5:
                needle(rgb, way, end - 0.25, c["spark"], power, 0.30)
    elif kind == 1:
        # Two wide ribbons snap over each other
        half = 0.20 + 0.24 * np.exp(-max(0.0, t - 1) / 3)
        tilt = 0.55 * np.cos(q * np.pi)
        a = inside(slab(turned(xyz, 0.4, 0.3, 0.35 + tilt, (0, 0.25, 0)), half)) > 0.5
        b = inside(slab(turned(xyz, -0.5, 0.2, 1.75 - tilt, (0.35, 0, 0)), half)) > 0.5
        rgb[a] = (c["gold"] if first else c["red"]) * power
        rgb[b] = c["green"] * power
        rgb[a & b] = (c["spark"] if first else c["gold"]) * power
    elif kind == 2:
        # A knot as big as the cube, pulled tighter on every beat, until the slack ties a second one opposite
        tie = FAR ^ 4 if other else FAR
        knot, twin = st["gap"][:, tie], st["gap"][:, tie ^ 7]
        size = 1.45 + 1.5 * 0.88 ** max(0.0, q)
        small = 1.45 * np.clip((t - 1.5) / 2, 0, 1)
        second = twin < small
        knot, size = np.where(second, twin, knot), np.where(second, small, size)
        strand = knot / 0.30 + q * 0.5
        on = (knot < size) & (strand % 1.0 < (1.01 if first else 0.72))
        rgb[on] = np.array(colours)[np.floor(strand[on]).astype(int) % 3] * power
        rim = on & (knot > size - (0.8 if first else 0.18))
        rgb[rim] = c["spark" if first else "gold"] * power
    else:
        # The flag, rocking from one side to the other
        half = 0.19 + 0.13 * np.exp(-max(0.0, t - 2) / 4)
        y = turned(xyz, 0.6, 0.25, 0.62 * np.cos(q * np.pi), (0.3, 0.1, 0))[:, 1]
        for k in range(3):
            stripe = np.abs(y - (1 - k) * (2 * half + 0.14)) < half
            rgb[stripe] = (c["spark"] if first and k == 1 else colours[k]) * power
    if st["late"] and t > 1:
        # Later on, three white needles race home through whatever's there
        for k, leg in enumerate(st["legs"]):
            needle(rgb, leg, 3 - (0.6 * t + 0.35 * k) % 3, c["spark"], power, 0.17)


def render(f, rgb):
    st, c, xyz = f.state, f.colour, f.state["xyz"]
    chop, voice = st["chop"], st["voice"]
    s = st["score"].follow(f, chop)
    voice.hear(f.audio, s.ear, f.dt, s.span)
    beats = f.dt / s.span
    if f.discontinuity:
        st["sewn"] = st["head"] = 1.0
        st["hit"] = st["tap"] = st["rest"] = st["loose"] = st["out"] = st["hush"] = 0.0
        st["since"] = st["whip"] = 999.0
    st["clock"] += beats
    clock = st["clock"]
    there = min(1.0, f.energy * 4)             # nobody plays, only the bulb stays on
    sway = np.sin(clock * np.pi / 2)

    # The band stops its bass for a bar at the end of each verse. When it's back, that's the drop
    st["since"], st["whip"] = min(999.0, st["since"] + beats), min(999.0, st["whip"] + beats)
    drive = s.ear.drive
    if drive > 0.5:
        if st["out"] > 2 and st["since"] > 12:
            st["late"] = st["late"] or st["out"] > 16
            st["since"], st["whip"], st["step"], st["swing"] = 0.0, 999.0, 0, 0.0
            st["drops"] += 1
        st["out"] = 0.0
    elif f.energy > 0.15 and (st["out"] or drive < 0.45):
        st["out"] += beats
    since, gap, late = st["since"], st["out"], st["late"]
    if s.ear.beat and since > 0.6:
        st["step"] += 1
    st["swing"] += (st["step"] - st["swing"]) * (1 - np.exp(-beats / 0.09))
    # Its guitar stopped too, in the breakdown: the first chop back whips the threads away
    if chop.note and st["rest"] > 4.5 and gap > 12 and st["whip"] > 32:
        st["whip"] = 0.0
    st["rest"] = 0.0 if chop.note else st["rest"] + beats
    st["hush"] += ((1.1 < gap) - st["hush"]) * (1 - np.exp(-beats / (0.12 if gap else 0.03)))
    slack = gap > 6 and st["whip"] > 32
    st["loose"] += (slack - st["loose"]) * (1 - np.exp(-beats / (1.5 if slack else 0.1)))
    loose, hush = st["loose"], st["hush"]

    st["hit"] *= np.exp(-beats / 0.28)
    if chop.note:
        st["hit"] = 1.0
        st["sewn"] += STITCH
    st["head"] += (st["sewn"] - st["head"]) * (1 - np.exp(-beats / 0.07))
    hit = st["hit"]

    # The bulb and its pool of light
    lamp = np.array([0.55 * sway, 1.24, 1.24], np.float32)
    aim = np.array([0.75 * sway, -1.0, -0.42], np.float32)
    aim /= np.linalg.norm(aim)
    off = xyz - lamp
    down = off @ aim
    away = np.einsum("ij,ij->i", off, off)
    wide = np.sqrt(np.maximum(away - down * down, 0))
    sung = 0.35 + 0.65 * voice.level * there
    pool = inside(wide - 0.30 * down, 0.02) * (down > 0.7)
    rgb += (pool * (0.10 + 0.50 * sung) * (1 - 0.85 * hush))[:, None] * c["bulb"]
    if loose > 0.02:
        # In the breakdown only the rim of its light is left, swinging wide
        rim = skin(wide - (0.62 + 0.10 * voice.level) * down, 0.13) * (down > 0.1)
        rgb += (rim * loose * there * (0.30 + 0.70 * voice.level))[:, None] * c["bulb"]

    # A foot on the pavement
    st["tap"] *= np.exp(-beats / 0.3)
    if s.ear.kick:
        st["tap"], st["foot"] = 1.0, 1 - st["foot"]
    toe = st["gap"][:, (1, 5)[st["foot"]]] < 0.18 + 0.22 * st["tap"]
    rgb += (toe * st["tap"] * 0.6 * there * (1 - hush))[:, None] * c["bulb"]

    colours = (c["red"], c["gold"], c["green"])
    legs = st["legs"]
    play = there * (1 - hush)
    n = st["drops"]
    if since < (12 if late else 9) and hush < 0.5:
        big_one(rgb, st, c, since, there)
    elif st["whip"] < 7:
        # Out of the bulb's corner, across, and gone
        t = st["whip"]
        end, tail = 1.0 + 2 * min(1.0, t / 1.4), 3 * np.clip((t - 1.8) / 2.6, 0, 1) ** 1.5
        for k, leg in enumerate(legs):
            if tail < 2.98:
                thread(rgb, leg, colours[k], tail, end, there, clock, duty=0.8)
                needle(rgb, leg, end - 0.1, c["spark"], there, 0.2)
    elif play > 0.02:
        # Two scenes to a verse, and never the same pair twice running
        scene = ((0, 0), (0, 2), (1, 3), (2, 0), (3, 1))[0 if n == 0 else 1 + (n - 1) % 4][since > 26]
        st["writing"] = st["writing"] and scene == 0
        if scene == 0:
            # The letter, a stitch for every chop, then unpicked from its first word
            if not st["writing"]:
                st["writing"], st["from"] = True, st["sewn"]
            u = max(0.0, st["head"] - st["from"])
            u = 2 + u % 9.5 if n else 0.5 + u % 4.0
            kept = 8.0 if late else 5.0 if n else 3.0      # in the end the whole letter hangs there
            for k, leg in enumerate(legs if n else legs[:1]):
                way = (leg[0], 3 - leg[1], leg[2]) if k == 1 else leg    # gold comes home
                a, b = max(0.0, u - kept - 3 * k), min(3.0, u - 3 * k)
                if b > 0 and a < 3:
                    thread(rgb, way, colours[k], a, b, (0.60 + 0.35 * hit) * play, clock / 4)
                if 0 <= u - 3 * k < 3:
                    needle(rgb, way, u - 3 * k, c["spark"], (0.45 + 0.55 * hit) * play, 0.10 + 0.08 * hit)
        elif scene == 1:
            # Three ribbons, rocking a little after each other
            for k in range(3):
                lean = (0.75 if late else 0.55) * np.sin(clock * np.pi / 2 - 0.55 * k)
                p = turned(xyz, 0.5, 0.25 * np.cos(clock * np.pi / 4), lean, (0, 0.72 * (1 - k), 0))
                rgb += (inside(slab(p, 0.14 + 0.05 * hit)) * (0.55 + 0.45 * hit) * play)[:, None] * colours[k]
        elif scene == 2:
            # Shuttles: each chop throws them one stitch on, gold against the other two
            for k, leg in enumerate(legs):
                for twin in range(1 + late):
                    way = (leg[0], 3 - leg[1], leg[2]) if (k == 1) != bool(twin) else leg
                    a = (st["head"] + 1.3 * k + 2.1 * twin) % 4.2
                    thread(rgb, way, colours[k], a - (0.9 if late else 1.7), a, (0.60 + 0.35 * hit) * play, clock / 4, duty=1.01)
                    needle(rgb, way, a, c["spark"], (0.45 + 0.55 * hit) * play, 0.10 + 0.08 * hit)
        else:
            # A red sheet leans one way, a green one is thrown on by the chops. Gold where they meet
            half = 0.25 + 0.06 * hit
            a = np.abs(turned(xyz, 0.5, 0.2, 0.5 * sway)[:, 1] - 0.3) < half
            b = np.abs(turned(xyz, 0.3, 0.0, 1.2 + 0.2 * sway)[:, 1] - 1.3 * np.sin(st["head"] * 0.8)) < half
            rgb[a] = c["red"] * (0.6 + 0.4 * hit) * play
            rgb[b] = c["green"] * (0.6 + 0.4 * hit) * play
            rgb[a & b] = c["gold"] * play
    if hush > 0.3 and loose < 0.5 and st["whip"] > 32:
        # The thread is dropped: a long white stitch on two sides, further on with each chop
        k = int(st["sewn"] / 3) % 3
        for leg in (legs[k], legs[(k + 1) % 3]):
            needle(rgb, leg, 0.4 + st["sewn"] % 3 * 0.75, c["spark"], (0.35 + 0.65 * hit) * hush * there, 0.40)
    if loose > 0.02:
        # Loose ends: three solid lengths of gold drift where the thread was
        for k, leg in enumerate(legs):
            a = (clock / 8 + k * 1.1) % 3.3
            thread(rgb, leg, c["gold"], a - 0.9, a, loose * there * (0.55 + 0.35 * voice.level), duty=1.01)

    rgb *= s.light
    bulb = inside(np.sqrt(away) - 0.17 - 0.05 * voice.level * there, 0.02)
    rgb += (bulb * (0.45 + 0.55 * sung) * s.hero_light)[:, None] * c["spark"]
    np.minimum(rgb, 1.0, out=rgb)
