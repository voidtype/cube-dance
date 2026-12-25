"""Blitz is German for lightning, so this draws it the way it really happens.

THE LEADER: in the bare intro one violet spark feels its way down one post, a step a beat, halts,
and joins the ground on the eighth. THE STROKE: each stab runs the same channel again from top to
floor, and each time it grows another fork, so a bar of stabs is one bolt being drawn. The next bar
strikes elsewhere. THE AIR: whatever the bolt touched stays orange and crumbles into embers, so you
always see where it has been. THE BALL: the breakdown is ball lightning, one hollow orange globe
drifting through a black frame while blue streamers grow up from the floor to meet what's coming.

The first drop comes down. In the second the ground strikes back: bolts climb from the floor, cyan,
two at a time from opposite corners. In between, chains leap corner to corner, a crawler spreads over
the ceiling with drips hanging from it, and the globe comes back throwing arcs.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, skin

API = 1
SONG = {"title": "Mefjus - Blitz (Levela Remix)", "artist": "", "bpm": 172, "seconds": 248}
SWATCHES = {"white": "#f2ecff", "violet": "#5a2bff", "cyan": "#38d8ff", "air": "#ff6a00", "coal": "#b01800"}
KNOBS = {"bolt": Knob(1.0, 0, 1.5), "air": Knob(1.0, 0.2, 2.0)}
PADS = {"strike": Pad("fire", "white")}
TOP = 2  # the bit of a corner's number that says top


def _tree(cube, legs):
    """Legs are (from, to, how far along, starts at, fork, brightness). Gives the LEDs on the bolt,
    when light gets to each, which stroke first reaches it, and how bright it is there."""
    when, fork = np.full(cube.n, 99, np.float32), np.full(cube.n, 9, np.int8)
    much = np.zeros(cube.n, np.float32)
    for a, b, far, start, k, w in legs:
        idx, along = cube.route(a, b)
        use = along <= far
        idx, along = idx[use], along[use]
        # A bolt is crooked: it zigzags from strip to strip across the width of the truss,
        # and only the strips it's near are lit. The corner pieces light whole, as the joints.
        axis = (4, 2, 1).index(a ^ b)
        side = np.delete(cube.xyz[idx], axis, axis=1) @ np.array([1.0, 0.83])
        across = (side - side.min()) / max(np.ptp(side), 1e-3)
        kinks = np.linspace(0, 1, 6) + np.r_[0, cube.rng.uniform(-0.06, 0.06, 4), 0]
        sway = np.where(np.arange(6) % 2, 0.95, 0.05) + cube.rng.uniform(-0.1, 0.1, 6)
        nick = (np.abs(across - np.interp(along, kinks, sway)) > 0.44) & ~cube.corners[idx]
        new = fork[idx] > k
        idx, along, nick = idx[new], along[new], nick[new]
        when[idx], fork[idx] = start + along, k
        much[idx] = w * np.where(nick, 0.0, 1 - 0.35 * along * (far < 1))
    lit = np.flatnonzero(much > 0)
    return lit, when[lit], fork[lit], much[lit]


def setup(cube):
    s = {"hero": Hero("stab", 300, 2000), "score": Score(), "at": Place(cube)}
    tops = [i for i in range(8) if cube.corner_xyz[i][1] > 0]
    tops = [tops[i] for i in np.argsort([np.arctan2(cube.corner_xyz[i][2], cube.corner_xyz[i][0]) for i in tops])]
    s["tops"], down, up, crawl = tops, [], [], []
    for c in tops:
        for one, two in ((4, 1), (1, 4)):
            def legs(flip):
                a = c ^ flip
                return [(a, a ^ TOP, 1, 0, 0, 1.0),                              # the channel
                        (a, a ^ one, 1, 0.1, 1, 0.75), (a ^ one, a ^ one ^ TOP, 0.62, 1.1, 1, 0.6),  # first fork
                        (a, a ^ two, 0.55, 0.1, 2, 0.6),                          # second
                        (a ^ TOP, a ^ TOP ^ two, 0.4, 1, 3, 0.7), (a ^ TOP, a ^ TOP ^ one, 0.25, 1, 3, 0.7)]
            down.append(_tree(cube, legs(0)))
            up.append(_tree(cube, legs(TOP)))
            crawl.append(_tree(cube, [(c, c ^ one, 1, 0, 0, 1.0), (c, c ^ TOP, 0.22, 0.2, 0, 0.6),
                                      (c ^ one, 5 ^ c if one == 4 else c ^ 5, 1, 1, 1, 0.9),
                                      (c ^ one, c ^ one ^ TOP, 0.42, 1, 1, 0.6),
                                      (c ^ 5, c ^ 5 ^ TOP, 0.3, 2, 2, 0.6), (c ^ 5, c ^ one, 0.6, 2, 2, 0.8),
                                      (c, c ^ two, 0.5, 0.2, 3, 0.7)]))
    s.update(down=down, up=up, crawl=crawl, ember=(0.55 + 1.1 * s["at"].grain),
             heat=np.zeros(cube.n, np.float32), strokes=[], tree=down[0], pick=0, stage=0, bar=-1,
             gap=9.0, walk=0, came=0, leader=0.0, step=0, post=0, thunder=[], foot=cube.corner_xyz[0],
             drift=0.0, calm=0.0, reach=0.0)
    s["routes"] = {(a, a ^ b): _tree(cube, [(a, a ^ b, 1, 0, 0, 1.0)]) for a in range(8) for b in (1, 2, 4)}
    s["high"] = cube.xyz01[:, 1]
    return s


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g, dt = st["hero"], st["at"], f.dt
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["heat"][:] = 0
        st["strokes"], st["thunder"], st["leader"], st["calm"] = [], [], 0.0, 0.0
    alive = min(1.0, 4 * f.energy)
    second = s.drops >= 2
    storm, floating = s.storm, s.calm > 4
    st["calm"] += (floating - st["calm"]) * (1 - np.exp(-beats / 3))
    # Forks open the first two drops, one down and one up. After that each drop starts elsewhere.
    scene = (s.scene + (3, 0, 0, 2, 1)[s.drops % 5]) % 4 if s.drops else -1
    st["gap"] += beats
    heat = st["heat"]
    heat *= np.exp(-beats / (k["air"] * (1.3 if storm > 0.5 else 2.2) * st["ember"]))

    def strike(tree, stage, power=1.0, speed=3.2):
        st["strokes"] = st["strokes"][-4:] + [[0.0, tree, stage, power, speed]]

    # --- the intro: one leader, feeling its way down ------------------------------------------
    opening = not s.drops and s.opened < 64 and not floating
    if opening and alive > 0.05:
        if ear.beat:
            st["step"] += 1
            if st["step"] % 8 == 0:  # it touches, and the channel lights
                strike(st["down"][2 * st["post"]], 0 if s.opened < 32 else 1)
                st["post"] = (st["post"] + (2 if st["step"] % 16 else 1)) % 4
        goal = (st["step"] % 8 + 0.6) / 8
        st["leader"] = goal if goal < st["leader"] else st["leader"] + (goal - st["leader"]) * (1 - np.exp(-beats / 0.08))
        lit, when, fork, _ = st["down"][2 * st["post"]]
        on = (fork == 0) * (when < st["leader"])
        tip = on * (when > st["leader"] - 0.07)
        rgb[lit] += c["violet"] * (on * 0.16 * alive)[:, None]
        rgb[lit] += c["white"] * (tip * (0.55 + 0.6 * ear.thump) * alive)[:, None]

    # --- each stab: the same channel again, with one more fork ----------------------------------
    stab = h.note and st["gap"] > (0.45 if storm > 0.4 else 0.9)
    stab = stab or ear.snap and st["gap"] > 0.95 and s.drive > 0.4
    if s.drop or f.pad["strike"].pressed:
        st["reach"] = st["calm"] = 0.0
        st["pick"], st["stage"], st["gap"], st["bar"] = st["pick"] + 3, 3, 0.0, ear.beats // 4
        n = st["pick"] % 8
        st["tree"] = (st["up"] if second else st["down"])[n]
        strike(st["tree"], 3, 1.3, 2.2)
        strike((st["up"] if second else st["down"])[(n + 4) % 8], 3 if second else 0, 1.3, 2.2)
        st["thunder"] = [[0.0, np.asarray(f.cube.corner_xyz[st["tops"][n // 2] ^ (0 if second else TOP)])]]
    elif stab and not opening and not floating and alive > 0.1:
        st["gap"] = 0.0
        kind = scene if storm > 0.4 else 0
        if ear.beats // 4 != st["bar"] or st["stage"] >= 4:
            st["bar"], st["stage"] = ear.beats // 4, 0
            st["pick"] += 3 if st["pick"] % 2 else 5
        n = st["pick"] % 8
        if kind == 1:  # chain lightning: on to the next corner, never straight back
            ways = [b for b in (1, 2, 4) if b != st["came"]]
            b = ways[int(f.cube.rng.integers(2))]
            tree = st["routes"][(st["walk"], st["walk"] ^ b)]
            strike(tree, 0, 1.15, 2.4)
            if second:  # and its mirror image, in the far corner
                strike(st["routes"][(7 - st["walk"], (7 - st["walk"]) ^ b)], 0, 1.15, 2.4)
            st["walk"], st["came"] = st["walk"] ^ b, b
            st["foot"] = f.cube.corner_xyz[st["walk"]]
        else:
            tree = st["crawl"][n] if kind == 3 else (st["up"] if second and storm > 0.4 else st["down"])[n]
            strike(tree, st["stage"] if s.drops or s.opened > 96 else min(st["stage"], 1))
            if second and kind == 0:
                strike(st["up"][(n + 4) % 8], 0, 0.9)
            st["foot"] = f.cube.corner_xyz[st["tops"][n // 2] ^ (TOP if kind != 3 and not second else 0)]
        st["tree"], st["stage"] = tree, st["stage"] + 1
        if ear.snap and storm > 0.4:
            st["thunder"] = st["thunder"][-1:] + [[0.0, np.asarray(st["foot"])]]

    # --- the globe: alone in the breakdown, back in the storm throwing arcs ---------------------
    globe = max(st["calm"] * alive, storm * (scene == 2) * (s.since > 1))
    if globe > 0.02:
        st["drift"] += beats * (0.075 if floating else 0.22)
        d = st["drift"]
        at = np.array([1.0 * np.sin(d * 1.9), 0.75 * np.sin(d * 1.3 + 0.6), 1.0 * np.cos(d * 1.5)])
        r = 0.72 + 0.10 * h.level + 0.08 * ear.thump * storm
        gap = ball(f.cube.xyz - at, r)
        rgb += c["air"] * (skin(gap, 0.13) * globe * (0.55 + 0.4 * h.level))[:, None]
        rgb += c["coal"] * ((gap < 0) * globe * 0.16)[:, None]
        if not floating:
            heat[:] = np.maximum(heat, 0.45 * (np.abs(gap) < 0.05))

    # --- the ground reaching up to meet it --------------------------------------------------------
    nearly = np.clip(1 - s.togo / 32, 0, 1) if s.togo < 90 else 0.25 * min(1.0, s.calm / 32)
    st["reach"] += (st["calm"] * nearly - st["reach"]) * (1 - np.exp(-beats / 1.0))
    if st["reach"] > 0.02:
        tall = st["reach"] * (0.35 + 0.65 * ((g.quarter * 0.37 + 0.2) % 1.0)) * 1.0
        hair = (g.post | g.corner) * (st["high"] < tall) * (g.arm < 1.1)
        rgb += c["violet"] * (hair * 0.35 * alive)[:, None]
        rgb += c["cyan"] * (hair * (st["high"] > tall - 0.05) * (0.5 + 0.5 * ear.thump) * alive)[:, None]

    # --- thunder: a thin shell rolling out from where it struck ----------------------------------------
    for one in st["thunder"]:
        one[0] += beats
        far = 1.5 * one[0]
        shell = skin(ball(f.cube.xyz - one[1], far), 0.24)
        rgb += c["violet"] * (shell * 0.9 * np.clip(1 - one[0] / 2, 0, 1) * storm)[:, None]
    st["thunder"] = [one for one in st["thunder"] if one[0] < 2]

    # The live channel hums violet with the bass
    lit, _, fork, much = st["tree"]
    hum = (fork < max(1, st["stage"])) * much
    if not floating and not opening:
        rgb[lit] += c["violet"] * (hum * ear.rumble * (0.10 + 0.35 * storm) * alive * np.exp(-st["gap"] / 3))[:, None]

    # --- the air it burned -------------------------------------------------------------------------------
    warm = np.clip(1.5 * heat - 0.15, 0, 1)[:, None]
    lit = heat * (heat > 0.10)  # embers go out, they don't smear
    rgb += (c["coal"] + (c["air"] - c["coal"]) * warm) * (lit * 0.8)[:, None]
    rgb *= s.light

    # --- the bolt, on top ------------------------------------------------------------------------------------
    blue = c["cyan"] if second else c["violet"]
    for one in st["strokes"]:
        one[0] += beats
        age, (lit, when, fork, much), stage, power, speed = one
        front = age * speed
        on = (fork <= stage) * (when < front) * much
        head = on * (when > front - 0.16)
        glow = np.exp(-np.maximum(age - 0.25, 0) / 0.22) * power * k["bolt"]
        heat[lit] = np.maximum(heat[lit], on * min(1.0, power) * (age < 1.3))
        core = on * glow * (0.75 + 0.25 * h.level)
        rgb[lit] *= (1 - np.minimum(3 * core, 1))[:, None]
        light = s.hero_light * max(alive, 0.3)
        rgb[lit] += (blue * (0.8 if second else 0.35) + c["white"] * (0.2 if second else 0.65)) * (core * light)[:, None]
        rgb[lit] += c["white"] * (head * 0.8 * light)[:, None]
    st["strokes"] = [one for one in st["strokes"] if one[0] < 1.8]
    f.light("strike", c["white"], 0.3 + 0.7 * ear.thump)
