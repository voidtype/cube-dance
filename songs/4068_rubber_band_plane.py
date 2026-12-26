"""A rubber-band aeroplane being wound up. One tan strand runs along one bottom edge, twisted like the
real thing, and every couple of beats an unseen finger puts another knot in it: a row of small ones,
then fat knots on top of the knots. The hooks at its ends go red with the strain and the paper-white
wing on the rail above begins to shudder. That's all there is, one edge and one wing.

The drop lets go. The knots spring out one after another in a long buzz, a red-tipped propeller whirls
on the front, and the wing climbs in steep banked spirals from the floor to the roof. Eight bars
later it loops the loop, then glides flat round the roof while the slack rubber whips round the floor,
then dives through its own propeller. When the beat goes it's back on its rail to be wound again.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU, turned

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Victor Ruiz - ENERGY (Original Mix)", "artist": "", "bpm": 133, "seconds": 377}
SWATCHES = {"rubber": "#c8823a", "paper": "#fff6e6", "red": "#ff1e0c", "hot": "#ffb45a"}
KNOBS = {"torque": Knob(1.0, .3, 2), "bank": Knob(1.0, 0, 1.6)}
PADS = {"turn": Pad("fire", "rubber"), "snap": Pad("fire", "red")}

# Where each knot sits along the strand and how fat it is: small ones first, then fat ones over them
SMALL, FAT = 13, 8
KNOTS = np.array([(.10 + .80 * i / (SMALL - 1), .016) for i in range(SMALL)]
                 + [(.14 + .72 * ((i * 3) % FAT) / (FAT - 1), .036) for i in range(FAT)], np.float32)


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    strand, along = cube.route(5, 4)
    twist = np.arctan2(y[strand] + 1.13, x[strand] - 1.16) / TAU  # which side of the strand each light is on
    rail, reach = cube.route(7, 6)
    return {"hero": Hero("stab"), "score": Score(), "at": Place(cube), "xyz": cube.xyz, "x": x, "y": y, "z": z,
            "strand": strand, "along": along.astype(np.float32), "twist": twist.astype(np.float32),
            "rail": rail, "reach": reach.astype(np.float32),
            "hooks": np.concatenate([cube.corner[5], cube.corner[4]]),
            "nose": np.flatnonzero(x > .94), "floor": np.flatnonzero(y < -.94),
            "wound": 0.0, "shown": 0.0, "turn": 0.0, "grip": 0.0, "loose": 0.0, "knots": 0.0,
            "prop": 0.0, "climb": 0.0, "flap": 0.0, "time": 0.0}


def wing(st, yaw, roll, height, half=.13, chord=.75, pitch=0.0):
    """A flat sheet banked over, only as wide as a wing. Its light, and how far out along it."""
    p = turned(st["xyz"], yaw, pitch, roll, (0, height, 0))
    body = np.clip(1.5 - np.abs(p[:, 1]) / half, 0, 1) * np.clip((chord - np.abs(p[:, 2])) / .05, 0, 1)
    return body, p[:, 0]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = -1 if f.reverse else 1
    alive = .3 + .7 * min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(wound=0.0, shown=0.0, grip=0.0, loose=0.0)
    st["time"] += beats * way
    now, y, z = st["time"], st["y"], st["z"]
    flying = s.since < 20 or s.drops and s.storm > .42
    st["flap"] = 1.0 if h.note or ear.snap else st["flap"] * np.exp(-beats / .5)
    if s.drop or f.pad["snap"].pressed:
        st["loose"], st["climb"], st["knots"] = 1.0, 0.0, max(st["shown"], 8.0)
        st["wound"] = 0.0

    # --- the strand. A turn for every beat that's heard, and the finger lets it creep between
    if not flying:
        turned_now = ear.beat or f.pad["turn"].pressed
        st["wound"] = min(1.0, st["wound"] + (turned_now * .85 + .15 * beats) * k["torque"] / 58)
        if turned_now:
            st["grip"] = 1.0
        st["shown"] = st["wound"] * len(KNOTS)
        st["loose"] *= np.exp(-beats / 1.0)
        st["turn"] += (.02 + .30 * st["grip"]) * beats
        turns, fresh = 2 + 9 * st["wound"], st["grip"]
    else:  # letting go, knot by knot, over four bars
        st["knots"] = max(0.0, st["knots"] - beats * 1.3)
        st["shown"] = st["knots"]
        part = st["knots"] / len(KNOTS)
        st["turn"] -= beats * (.5 + 1.2 * part) * way
        turns, fresh = 2 + 9 * part, st["loose"]
        st["loose"] = 1.0 if part else st["loose"] * np.exp(-beats / 4)
    st["grip"] *= np.exp(-beats / .35)
    tight = st["shown"] / len(KNOTS)
    strand, along = st["strand"], st["along"]
    ply = (along * turns + st["twist"] + st["turn"]) % 1
    light = np.where(ply < .5, .62, .10) * (.6 + .4 * tight + .3 * fresh)
    lump = np.zeros(len(strand), np.float32)
    dark = np.zeros(len(strand), bool)
    count = int(np.ceil(st["shown"]))
    if count:
        spot, fat = KNOTS[:count, 0], KNOTS[:count, 1].copy()
        fat[-1] *= max(.2, st["shown"] % 1 or 1.0)  # the newest is still being pulled tight
        gap = np.abs(np.subtract.outer(along, spot))
        dark = (gap < fat * .55).any(axis=1)
        lump = np.clip(2.2 - gap / fat, 0, 1).max(axis=1)  # the rubber bulges round each knot
        newest = np.clip(2.5 - gap[:, -1] / .03, 0, 1) * fresh
    else:
        newest = 0.0
    seen = alive if not flying else alive * (.35 + .65 * min(1.0, st["loose"]))
    tint = c["rubber"] * light[:, None] + c["hot"] * (lump * (.35 + .65 * tight))[:, None]
    tint[dark] = 0.0
    # A pulse travels through the spar from one wingtip to the other.
    # The kick loads the wing. Air catches the opposite tip on the offbeat.
    rail, u = st["rail"], st["reach"]
    if ear.beats // 8 % 2:
        u = 1 - u
    sweep = abs(u - (1 - ear.thump)) < .10 + .13 * ear.rumble
    rgb[rail] += np.outer(sweep * s.drive * alive * (.36 + .43 * ear.thump), c["red"])
    rgb[rail] += np.outer((u < .28 * ear.air) * s.drive * alive, c["hot"])
    # The hooks take the strain
    rgb[st["hooks"]] += c["red"] * ((tight ** 2 * (.45 + .35 * ear.thump)) * seen)

    if not flying:
        rgb *= s.light
        show = alive * s.hero_light
        rgb[strand] += tint * show + c["hot"] * (np.ones(len(strand)) * newest * show)[:, None]
        # --- the wing, waiting on its rail. It rocks, and then it shakes
        shake = tight ** 2
        rock = .06 * np.sin(TAU * now / 8) + .24 * shake * np.sin(TAU * now * 1.0) + .16 * shake * st["flap"]
        body, out = wing(st, TAU / 4, rock, 1.15, half=.20, chord=9.0)
        body = body * (st["x"] > .94) * (np.abs(out) < .62 + .25 * tight)
        rgb += c["paper"] * (body * (.32 + .30 * h.level + .35 * shake * st["flap"]) * show)[:, None]
        rgb += c["red"] * (body * (np.abs(out) > .50 + .25 * tight) * shake * show)[:, None]
        return

    # --- let go
    rgb[strand] += tint * (seen * 1.1)
    scene = s.scene % 4 if s.since > 32 else 0
    scene = (scene + (s.drops - 1) * (s.since > 32)) % 4
    st["climb"] += beats * way
    up = st["climb"]
    bank = k["bank"] * (1 + .54 * ear.crack)

    # The propeller on the front: two blades with red tips. Fast enough to blur, slow enough to follow
    if scene in (0, 3) or st["loose"] > .3:
        whirl = .12 + .13 * min(1.0, st["loose"]) + .22 * ear.rumble
        st["prop"] += beats * whirl * way
        nose = st["nose"]
        a = (np.arctan2(y[nose], z[nose]) / TAU - st["prop"]) * 2 % 1  # both blades at once
        blade = a < .15 + .14 * ear.thump
        streak = np.clip(1 - (1 - a) / .30, 0, 1) * .30
        rgb[nose] += c["red"] * ((blade * .95 + streak) * alive)[:, None]

    rise = 1.0
    if scene == 0:  # steep spirals, floor to roof in four bars
        part = up % 16 / 16
        height = -.85 + 1.95 * part ** .8
        body, out = wing(st, TAU * up / 16 * 1.5, .52 * bank, height, half=.23, chord=1.5)
    elif scene == 1:  # loop the loop
        body, out = wing(st, 0.0, .18 * bank * np.sin(TAU * up / 16), 0.0, half=.23, chord=1.5, pitch=TAU * up / 16)
        body = body * (z * np.cos(TAU * up / 16) - y * np.sin(TAU * up / 16) > -.2)  # one side of the turn, so it goes round
    elif scene == 2:  # gliding flat round the roof, and the slack rubber whipping round the floor
        body, out = wing(st, TAU * up / 32, .16 * bank * np.sin(TAU * up / 8), 1.12, half=.23, chord=1.0)
        floor = st["floor"]
        angle = np.arctan2(z[floor], st["x"][floor]) / TAU
        wave = .17 * np.sin(TAU * (3 * angle - up / 4))
        whip = (np.abs(y[floor] + 1.13 - wave) < .075) * ((angle + up / 16) % 1 < .62)
        rgb[floor] += c["rubber"] * (whip * (.7 + .4 * ear.thump) * alive)[:, None]
    else:  # diving, over and over, wing over wing
        part = up % 8 / 8
        height = 1.2 - 2.2 * part ** 1.6
        body, out = wing(st, TAU * (up // 8) / 4 + .3, .75 * bank * (1 if up // 8 % 2 else -1), height, half=.22, chord=1.4)
        rise = 1 - .5 * part
    rgb *= s.light
    tip = np.abs(out) > 1.5
    show = alive * s.hero_light * (.90 + .20 * h.level + .25 * st["flap"]) * rise
    rgb[body > .3] *= .25
    rgb += c["paper"] * (body * ~tip * show)[:, None] + c["red"] * (body * tip * show)[:, None]
    if s.since < 1:  # the snap runs down the strand
        crack = np.clip(1.5 - np.abs(along - s.since) / .10, 0, 1)
        rgb[strand] += c["paper"] * (crack * s.hero_light)[:, None]
