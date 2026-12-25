"""Blitz is German for lightning, so this draws it the way it really happens.

THE LEADER: in the bare intro one violet spark feels its way down one post, a step a beat, halts,
and joins the ground on the eighth. THE STROKE: each stab runs the same channel again from top to
floor, and each time it grows another fork, so a bar of stabs is one bolt being drawn. The next bar
strikes elsewhere. THE AIR: whatever the bolt touched stays orange and crumbles into embers, so you
always see where it has been. THE BALL: the breakdown is ball lightning, one hollow orange globe
sliding round a black frame, a violet one coming to meet it, while blue streamers grow up from the floor to meet what's coming.

THE DROPS: the last four beats go black but for one leader feeling along the path that's about to go.
First drop: the lightning sign itself, a solid white Z round one corner of the cube, answered a beat
later by its violet twin across from it while the first burns orange. Second: the ground strikes back,
a cyan U that stands up out of the floor. Third: two globes, cyan and violet, burst from opposite
corners and turn white where they run into each other. In between, chains leap corner to corner,
a crawler spreads over the ceiling, and the globes come back sliding along the frame throwing arcs.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin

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


def _sign(cube, corners):
    """When a leader walking these corners gets to each light, 0 to 1. 99 is off the path.
    No crooked strips here: the whole width of the truss, so it has hard sides."""
    when = np.full(cube.n, 99, np.float32)
    for i, (a, b) in enumerate(zip(corners, corners[1:])):
        idx, along = cube.route(a, b)
        when[idx] = np.minimum(when[idx], (i + along) / (len(corners) - 1))
    return when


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
    # Embers come away in lumps a hand wide, each in its own time, so what's left keeps hard ends
    lump = s["at"].run * 64 + np.floor((cube.xyz @ np.array([1.0, 1.0, 1.0]) + 4) / 0.17).astype(int)
    _, lump = np.unique(lump, return_inverse=True)
    lump = cube.rng.random(lump.max() + 1)[lump].astype(np.float32)
    # The three drops, from each top corner: (what goes first, what answers a beat later)
    s["signs"] = [((_sign(cube, (c ^ 4, c, c ^ 2, c ^ 3)), _sign(cube, (c ^ 1, c ^ 5, c ^ 7, c ^ 6))),
                   (np.minimum(_sign(cube, (c ^ 2, c)), _sign(cube, (c ^ 7, c ^ 5))),
                    np.minimum(_sign(cube, (c ^ 6, c ^ 4)), _sign(cube, (c ^ 3, c ^ 1))))) for c in tops]
    s["floor"] = [np.minimum(_sign(cube, (c ^ 2, c ^ 3)), _sign(cube, (c ^ 3, c ^ 7))) < 9 for c in tops]
    ring = [cube.corner_xyz[i] * 0.94 for i in (7, 5, 4, 0, 1, 3, 2, 6, 7)]  # every corner once, along the edges
    s["ring"] = np.array(ring)
    s["ringat"] = (7, 5, 4, 0, 1, 3, 2, 6)
    s.update(hit=None, was=-1)
    s.update(down=down, up=up, crawl=crawl, ember=0.4 + 1.3 * lump, lump=lump,
             heat=np.zeros(cube.n, np.float32), strokes=[], tree=down[0], pick=0, stage=0, bar=-1,
             gap=9.0, walk=0, came=0, leader=0.0, step=0, post=0, thunder=[], foot=cube.corner_xyz[0],
             drift=0.0, calm=0.0, reach=0.0)
    s["routes"] = {(a, a ^ b): _tree(cube, [(a, a ^ b, 1, 0, 0, 1.0)]) for a in range(8) for b in (1, 2, 4)}
    s["high"] = cube.xyz01[:, 1]
    return s


def _which(before):
    """The shape of the drop after this many, and the corner it's built on."""
    return before % 3, ((2, 2, 3)[before % 3] + before // 3) % 4


def _on_ring(st, d):
    d %= 8
    i = int(d)
    return st["ring"][i] + (st["ring"][i + 1] - st["ring"][i]) * (d - i)


def _burst(f, st, rgb, light):
    """A drop, in one of its three shapes. Everything it covers is replaced, not added to."""
    c, (age, kind, n, power) = f.colour, st["hit"]
    xyz, heat = f.cube.xyz, st["heat"]
    fade = power * np.exp(-max(age - 0.75, 0) / 0.45) * light
    if kind == 2:  # two globes from the far ends of one side
        top = st["tops"][n]
        r = 1.70 + 0.50 * (1 - np.exp(-age / 0.6))
        one = ball(xyz - f.cube.corner_xyz[top], r)
        two = ball(xyz - f.cube.corner_xyz[top ^ 6], r)
        a, b = one < 0, two < 0
        hole = age > 1  # after a beat only their walls are left, still growing
        if hole:
            a, b = a & (one > -0.5), b & (two > -0.5)
        for mask, tint in ((a & ~b, 0.9 * c["cyan"] + 0.15 * c["white"]), (b & ~a, 1.15 * c["violet"]), (a & b, c["white"])):
            rgb[mask] = rgb[mask] * (1 - min(1, fade)) + tint * fade
        heat[a | b] = np.maximum(heat[a | b], 0.9 * (age > 0.7) * (age < 1))
        return
    for late, when in enumerate(st["signs"][n][kind]):
        old = age - late
        if old < 0 or late and power < 1:
            continue
        on = when < (0.55 if kind == 0 else 0.4) + old * 5
        if kind == 1 and not late:
            on = on | st["floor"][n]
        first, then = (c["white"], 1.1 * c["violet"]) if kind == 0 else (0.75 * c["cyan"] + 0.35 * c["white"], c["violet"])
        fade = power * np.exp(-max(old - 0.7, 0) / 0.3) * light
        rgb[on] = rgb[on] * (1 - min(1, fade)) + (then if late else first) * fade
        if 0.5 < old < 1.1:
            heat[on] = 1.0


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g, dt = st["hero"], st["at"], f.dt
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["heat"][:] = 0
        st["strokes"], st["thunder"], st["leader"], st["calm"], st["hit"] = [], [], 0.0, 0.0, None
    alive = min(1.0, 4 * f.energy)
    second, third = s.drops >= 2, s.drops >= 3
    # The deck knows a drop is coming: everything goes out but the leader on its way there
    hush = float(np.clip((s.togo - 4) / 1.5, 0, 1)) if s.since > 20 else 1.0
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
    opening = not s.drops and s.opened < 64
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
        if s.drop:
            st["hit"], st["strokes"], st["was"] = [0.0, *_which(s.drops - 1), 1.0], [], 0
            heat[:] = 0
        else:
            strike(st["tree"], 3, 1.3, 2.2)
        st["thunder"] = [[0.0, np.asarray(f.cube.corner_xyz[st["tops"][n // 2] ^ (0 if second else TOP)])]]
    elif stab and not opening and not floating and alive > 0.1 and s.since > 1.8:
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

    elif floating and h.note and st["gap"] > 1.5 and alive > 0.1:  # each note, the globe spits an arc ahead of it
        st["gap"] = 0.0
        i = int(st["drift"] % 8)
        a, b = st["ringat"][(i + 1) % 8], st["ringat"][i]
        ways = [w for w in (1, 2, 4) if a ^ w != b]
        strike(st["routes"][(a, a ^ ways[int(f.cube.rng.integers(2))])], 0, 0.9, 2.4)
    # Deep in the later choruses each new act opens with a sign of its own, without the answer
    if s.scene != st["was"]:
        if second and storm > 0.8 and s.since > 20 and s.togo > 90:
            st["hit"] = [0.0, (s.drops + s.scene) % 3, (s.drops + s.scene) % 4, 0.8]
        st["was"] = s.scene

    # --- the globe: alone in the breakdown, back in the storm throwing arcs ---------------------
    globe = max(st["calm"] * alive * (not opening), storm * (scene == 2) * (s.since > 1))
    if globe > 0.02:
        st["drift"] += beats * (0.11 if floating else 0.3)
        r = 0.62 + 0.16 * h.level + 0.10 * ear.thump * storm
        one = ball(f.cube.xyz - _on_ring(st, st["drift"]), r)
        a = one < 0
        rgb[a] += c["air"] * (globe * (0.22 + 0.25 * h.level))
        rgb += (0.8 * c["air"] + 0.3 * c["white"]) * (inside(np.abs(one + 0.07) - 0.07) * globe)[:, None]
        # Its opposite comes the other way. They pass through each other, white where they do.
        rival = globe * (1.0 if third else np.clip((s.calm - 24) / 8, 0, 1) if floating else 0.0)
        if rival > 0.02:
            two = ball(f.cube.xyz - _on_ring(st, 4.5 - 0.8 * st["drift"]), r)
            b = two < 0
            rgb[b] += c["violet"] * (rival * 0.4)
            rgb += c["cyan"] * (inside(np.abs(two + 0.07) - 0.07) * rival * 0.7)[:, None]
            rgb[a & b] = c["white"] * rival * 0.95
        if not floating:
            heat[a] = np.maximum(heat[a], 0.5)

    # --- the ground reaching up to meet it --------------------------------------------------------
    nearly = np.clip(1 - s.togo / 32, 0, 1) if s.togo < 90 else 0.25 * min(1.0, s.calm / 32)
    st["reach"] += (st["calm"] * nearly * (not opening) - st["reach"]) * (1 - np.exp(-beats / 1.0))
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
    hot, warm = heat > 0.45 + 0.2 * st["lump"], heat > 0.16 + 0.2 * st["lump"]  # orange, then coal, then gone
    rgb[hot] += c["air"] * 0.62
    rgb[warm & ~hot] += c["coal"] * 0.30
    rgb *= s.light * hush

    # --- the bolt, on top ------------------------------------------------------------------------------------
    for one in st["strokes"]:
        one[0] += beats
        age, (lit, when, fork, much), stage, power, speed = one
        front = age * speed
        on = (fork <= stage) * (when < front) * much
        head = on * (when > front - 0.16)
        glow = np.exp(-np.maximum(age - 0.25, 0) / 0.22) * power * k["bolt"]
        if not floating:  # in the breakdown nothing burns, the globes have the dark to themselves
            heat[lit] = np.maximum(heat[lit], on * min(1.0, power) * (age < 1.3))
        core = on * glow * (0.75 + 0.25 * h.level)
        rgb[lit] *= (1 - np.minimum(3 * core, 1))[:, None]
        light = s.hero_light * hush * max(alive, 0.3)
        blue = c["cyan"] if (second or floating) and not (third and power < 1) else c["violet"]  # by the third they duel
        rgb[lit] += (blue * (0.8 if second else 0.35) + c["white"] * (0.2 if second else 0.65)) * (core * light)[:, None]
        rgb[lit] += c["white"] * (head * 0.8 * light)[:, None]
    st["strokes"] = [one for one in st["strokes"] if one[0] < 1.8]
    # --- the leader, alone in the dark on the path the drop will take --------------------------------------------
    if hush < 1 and alive > 0.1:
        kind, n = _which(s.drops)
        far = np.floor(2 * np.clip(4 - s.togo, 0, 4) + 1) / 9  # it halts every half beat
        if kind == 2:  # two shells closing on the corners the globes will come out of
            gap = np.minimum(*(ball(f.cube.xyz - f.cube.corner_xyz[st["tops"][n] ^ w], 0) for w in (0, 6)))
            tip, trail = np.abs(gap - 1.9 * (1 - far)) < 0.09, gap < 0
        else:
            when = st["signs"][n][kind][0]
            tip, trail = (when < far) & (when > far - 0.06), when < far
        rgb[trail] += c["violet"] * (0.10 * (1 - hush))
        rgb[tip] = c["white"] * (1 - hush)
    if st["hit"]:
        _burst(f, st, rgb, max(alive, 0.3))
        st["hit"][0] += beats
        if st["hit"][0] > 3.2:
            st["hit"] = None
    f.light("strike", c["white"], 0.3 + 0.7 * ear.thump)
