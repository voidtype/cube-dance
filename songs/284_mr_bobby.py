"""A letter to a reggae hero, sung by a busker under one swinging bulb.

The bulb hangs from the top front rail and sways over four beats; its hard-edged pool of tungsten light slides
over the floor rails and brightens with the voice. A foot taps the kick, left corner then right.
One twisted thread is the letter: every off-beat guitar chop sews one more stitch along the frame. It leaves the
bulb's corner in red, comes back in gold and goes out again in green, using nine rails and never the same one
twice, so three rails always stay dark. When it's tied, it unpicks itself from the start.
Other verses hang three tilted ribbons that rock like people dancing slowly, or let three short shuttles weave.
In the breakdown the thread slackens to a few loose gold stitches. The drop pulls all three threads at once from
the bulb's corner; four beats later they meet in the far corner and tie a knot. The next drop pulls them back.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, inside, slab, turned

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
            "rest": 0.0, "since": 999.0, "pulls": 0}


def thread(rgb, leg, colour, start, end, power, twist=0.0, spark=0.0, duty=0.62):
    """A twisted cord from start to end, in rails, with a hot needle at ``end``."""
    idx, u, turn = leg
    on = (u >= start) & (u <= end)
    if not on.any():
        return
    idx, u, turn = idx[on], u[on], turn[on]
    cord = ((u / STITCH + turn - twist) % 1.0 < duty) * power
    rgb[idx] += cord[:, None] * colour
    return idx, u


def needle(rgb, leg, at, colour, power, size=0.13):
    idx, u, _ = leg
    near = np.abs(u - at) < size
    rgb[idx[near]] = np.maximum(rgb[idx[near]], colour * power)


def render(f, rgb):
    st, c, xyz = f.state, f.colour, f.state["xyz"]
    chop, voice = st["chop"], st["voice"]
    s = st["score"].follow(f, chop)
    voice.hear(f.audio, s.ear, f.dt, s.span)
    beats = f.dt / s.span
    if f.discontinuity:
        st["sewn"] = st["head"] = 1.0
        st["hit"] = st["tap"] = st["rest"] = st["loose"] = 0.0
        st["since"], st["pulls"] = 999.0, 0
    st["clock"] += beats
    clock = st["clock"]
    there = min(1.0, f.energy * 4)             # nobody plays, only the bulb stays on
    sway = np.sin(clock * np.pi / 2)
    st["since"] = min(999.0, st["since"] + beats)
    # The guitar stopped while the band was away: its first chop back pulls the threads tight
    if st["since"] > 32 and (s.drop or chop.note and st["rest"] > 4.5 and s.calm > 12):
        st["since"], st["pulls"], st["loose"] = 0.0, st["pulls"] + 1, 0.0
    since = st["since"]
    st["rest"] = 0.0 if chop.note else st["rest"] + beats
    slack = s.calm > 6 and since > 32
    st["loose"] += (slack - st["loose"]) * (1 - np.exp(-beats / 2))
    loose = st["loose"]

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
    wide = np.sqrt(np.maximum(np.square(off).sum(axis=1) - down * down, 0))
    sung = 0.35 + 0.65 * voice.level * there
    pool = inside(wide - 0.30 * down, 0.02) * (down > 0.7)
    rgb += (pool * (0.10 + 0.32 * sung))[:, None] * c["bulb"]

    # A foot on the pavement
    st["tap"] *= np.exp(-beats / 0.3)
    if s.ear.kick:
        st["tap"], st["foot"] = 1.0, 1 - st["foot"]
    toe = st["gap"][:, (1, 5)[st["foot"]]] < 0.18 + 0.22 * st["tap"]
    rgb += (toe * st["tap"] * 0.5 * there)[:, None] * c["bulb"]

    colours = (c["red"], c["gold"], c["green"])
    legs = st["legs"]
    play = there * (1 - loose)
    if since < 32:
        # The big one: all three pulled tight at once, then stitches keep running to the knot
        back = st["pulls"] % 2 == 0
        end = 3 * min(1.0, since / 4) ** 0.8
        tail = max(0.0, 1.5 * min(1.0, (since - 4) / 4))
        slide = max(0.0, since - 8) * 0.375
        for k, leg in enumerate(legs):
            way = (leg[0], 3 - leg[1], leg[2]) if back else leg
            if since < 8:
                thread(rgb, way, colours[k], tail, end, 0.95 * there, clock)
                if since < 4.4:
                    needle(rgb, way, end, c["spark"], there, 0.16)
            else:
                # one after another, so the knot is always being pulled by someone
                a = (slide + k) % 4.5
                thread(rgb, way, colours[k], a - 1.5, a, (0.6 + 0.4 * hit) * there, clock / 2)
                needle(rgb, way, a, c["spark"], (0.5 + 0.5 * hit) * there, 0.10)
        knot = st["gap"][:, HOME if back else FAR]
        tied = since - 4
        if tied > 0:
            ring = int(tied) % 3
            size = 0.75 * np.exp(-tied / 12) + 0.12 * hit
            pull = (knot < size) * there
            strand = np.floor(knot / 0.13 + clock).astype(int) % 3
            rgb *= (1 - pull)[:, None]
            rgb += pull[:, None] * np.array(colours)[(strand + ring) % 3] * 0.95
    elif play > 0.02:
        scene = (s.scene if s.drops else s.ear.beats // 32) % 4
        if scene in (0, 2):
            # The letter, a stitch for every chop, then unpicked from its first word
            u = st["head"] % 14.0
            for k, leg in enumerate(legs):
                way = (leg[0], 3 - leg[1], leg[2]) if k == 1 else leg    # gold comes home
                a, b = max(0.0, (u - 5.0) - 3 * k), min(3.0, u - 3 * k)
                if b > 0 and a < 3:
                    thread(rgb, way, colours[k], a, b, (0.42 + 0.3 * hit) * play, clock / 4)
                if 0 <= u - 3 * k < 3:
                    needle(rgb, way, u - 3 * k, c["spark"], (0.45 + 0.55 * hit) * play, 0.10 + 0.08 * hit)
        elif scene == 1:
            # Three ribbons, rocking a little after each other
            for k in range(3):
                lean = 0.55 * np.sin(clock * np.pi / 2 - 0.55 * k)
                p = turned(xyz, 0.5, 0.25 * np.cos(clock * np.pi / 4), lean, (0, 0.72 * (1 - k), 0))
                rgb += (inside(slab(p, 0.07 + 0.09 * hit)) * (0.45 + 0.5 * hit) * play)[:, None] * colours[k]
        else:
            # Shuttles: each chop throws them one stitch on, gold against the other two
            for k, leg in enumerate(legs):
                way = (leg[0], 3 - leg[1], leg[2]) if k == 1 else leg
                a = (st["head"] + 1.3 * k) % 4.2
                thread(rgb, way, colours[k], a - 1.2, a, (0.5 + 0.35 * hit) * play, clock / 4)
                needle(rgb, way, a, c["spark"], (0.45 + 0.55 * hit) * play, 0.10 + 0.08 * hit)
    if loose > 0.02 and since >= 32:
        # Loose ends: a few gold stitches drift on the slack thread
        for k, leg in enumerate(legs):
            a = (clock / 8 + k * 1.1) % 3.4
            thread(rgb, leg, c["gold"], a - 0.4, a, 0.45 * loose * there * (0.6 + 0.4 * voice.level), clock / 8, duty=0.4)

    rgb *= s.light
    bulb = inside(np.sqrt(np.square(off).sum(axis=1)) - 0.17 - 0.05 * voice.level * there, 0.02)
    rgb += (bulb * (0.45 + 0.55 * sung) * s.hero_light)[:, None] * c["spark"]
    np.minimum(rgb, 1.0, out=rgb)
