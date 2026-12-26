"""A sedated carthorse. The four posts are its legs, chestnut with white socks, and the straw-coloured line they
carry is its back. With the beat it plods, a pair of hooves lifting and stamping yellow sparks along the floor.
When the drums leave, its knees give way one at a time and the back tips and sags after them; the riff shivers
along its spine. Just before a drop it's down on all fours in the dark. The drop slaps it awake: it leaps to full
height and gallops, hooves striking sparks round the floor, and every eighth beat it rears and crashes down.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ket Is For Horses - Original Mix", "artist": "Organ Donors", "bpm": 133, "seconds": 341}
SWATCHES = {"bay": "#8c3208", "sock": "#fff3dc", "straw": "#ffb21a", "spark": "#ffe000"}
KNOBS = {"sparks": Knob(1.0, 0, 1.6), "wobble": Knob(1.0, 0, 1.6)}
PADS = {"slap": Pad("fire", "spark"), "kneel": Pad("hold", "bay")}
# Legs: 0 back left, 1 front left, 2 back right, 3 front right
GALLOP = (1, 3, 2, 0)
BUCKLE = (3, 0, 1, 2)
STAND = 0.96


def setup(cube):
    at = Place(cube)
    u, v = np.clip((at.x + 1) / 2, 0, 1), np.clip((at.z + 1) / 2, 0, 1)
    floor = np.flatnonzero(at.up < 0.14)
    feet = cube.corner_xyz[[0, 1, 4, 5]]
    leg = at.post | at.corner
    return {"hero": Hero("lead", 380, 1200), "score": Score(), "at": at,
            "up": at.up.astype(np.float32), "x": at.x.astype(np.float32),
            "carry": np.stack(((1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v), 1).astype(np.float32),
            "middle": np.clip(2 - at.x**2 - at.z**2, 0, 1).astype(np.float32),
            "which": ((at.x > 0) * 2 + (at.z > 0))[leg], "leg": np.flatnonzero(leg), "coat": (at.grain > 0.5)[leg],
            "saddle": (np.minimum(np.abs(at.x), np.abs(at.z)) > 0.62) | leg,
            "floor": floor, "reach": np.linalg.norm(cube.xyz[floor][:, None] - feet[None], axis=2).astype(np.float32),
            "bits": at.grain[floor] > 0.55,
            "hoof": np.zeros(4), "lift": np.zeros(4), "bend": np.zeros(4), "sag": 0.0,
            "stamps": [], "shivers": [], "stride": 0, "half": 0.0, "wait": 9.0, "next": 0,
            "swish": 0.0, "slap": 0.0, "breath": 0.0}


def stamp(st, legs, power=1.0):
    for i in legs:
        st["hoof"][i] = st["lift"][i] = 0.0
        st["stamps"].append([int(i), 0.0, power])
    st["stamps"] = st["stamps"][-7:]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, up = st["hero"], st["up"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["stamps"].clear(), st["shivers"].clear()
        st["bend"][:] = 0
    storm = s.storm if s.drops else 0.0
    gallop = s.drops > 0 and (s.since < 16 or storm > 0.7)
    down = max(float(np.clip((7 - s.togo) / 5, 0, 1)), float(f.pad["kneel"].held))
    slapped = s.drop or f.pad["slap"].pressed
    st["breath"] += beats
    st["wait"] += beats

    # --- which hooves are in the air
    if slapped:
        st["bend"][:] = 0
        st["slap"], st["half"], st["stride"], st["sag"] = 1.0, 0.0, 0, 0.0
        stamp(st, range(4), 1.4)
    elif gallop:
        st["half"] += beats
        if s.ear.beat and st["half"] > 0.25 or st["half"] >= 0.5:
            st["half"] = 0.0
            st["stride"] += 1
            n = st["stride"] % 16
            if n in (12, 13, 14, 15):                       # two beats up on its hind legs
                st["lift"][[1, 3]] = 0.62
                if n in (12, 14):
                    stamp(st, (0, 2), 0.8)
            elif n == 0:                                    # and down
                stamp(st, (1, 3), 1.5)
            else:
                now = GALLOP[n % 4]
                both = (now, 3 - now) if s.drops >= 2 else (now,)
                for i in range(4):
                    st["lift"][i] = 0.26
                stamp(st, both)
    elif s.drive > 0.5 and s.ear.beat:                      # a plod: opposite corners together
        st["stride"] += 1
        pair = ((1, 2), (0, 3))[st["stride"] % 2]
        st["lift"][list(((0, 3), (1, 2))[st["stride"] % 2])] = 0.24
        stamp(st, pair, 0.9)
    elif s.drive <= 0.5:
        st["lift"][:] = 0
        if h.note and st["wait"] > 2 or st["wait"] > 4:     # another knee goes
            st["bend"][BUCKLE[st["next"] % 4]] = 1.0
            st["next"], st["wait"] = st["next"] + 1, 0.0
    st["hoof"] += (st["lift"] - st["hoof"]) * (1 - np.exp(-beats / 0.12))
    st["bend"] *= np.exp(-beats / (4.0 if s.drive < 0.5 else 1.0))
    st["sag"] += ((1 - s.drive) * 0.28 + 0.05 - st["sag"]) * (1 - np.exp(-beats / 0.8))
    st["slap"] *= np.exp(-beats / 0.7)
    if s.ear.snap:
        st["swish"] = 1.0
    st["swish"] *= np.exp(-beats / 0.3)

    # --- its back lies across the tops of its legs
    sway = 0.05 * k["wobble"] * (1 - s.drive) * np.sin(0.8 * st["breath"] + np.array([0, 1.7, 3.1, 4.6]))
    bounce = 0.05 * s.ear.thump * s.drive * (1 - storm)
    tops = STAND - 0.60 * np.maximum(np.clip(1.3 * st["bend"], 0, 1), down) - np.abs(sway) - bounce
    back = st["carry"] @ tops.astype(np.float32) - st["middle"] * (st["sag"] * k["wobble"])
    spine = np.zeros_like(up)
    if h.note:
        st["shivers"] = st["shivers"][-3:] + [0.0]
    st["shivers"] = [t + beats for t in st["shivers"] if t < 1.6]
    for t in st["shivers"]:                                 # the riff runs along it, both ways from the middle
        spine = np.maximum(spine, np.clip(1.6 - np.abs(np.abs(st["x"]) - 0.75 * t) / 0.16, 0, 1) * (1 - t / 1.6))
    over = up - back
    line = np.clip((0.06 + 0.10 * spine - np.abs(over)) * 40, 0, 1)

    # --- the legs under it, muscle rippling up the coat with every stride
    leg, which = st["leg"], st["which"]
    foot = st["hoof"].astype(np.float32)[which]
    height, tall = up[leg] - foot, back[leg] - foot
    under = np.clip((tall - height) * 40, 0, 1) * np.clip(height * 60, 0, 1)
    sock = under * (height < 0.20) * (height > 0.035)
    knee = under * (np.abs(height - 0.5 * tall) < 0.045)
    bent = np.clip(1.3 * np.maximum(st["bend"], down), 0, 1).astype(np.float32)[which]
    muscle = (height * 3.2 - 0.5 * st["breath"] * (0.3 + 0.7 * s.drive) + 0.5 * (which % 3 == 0)) % 1.0 < 0.36
    coat = st["coat"] * muscle * under * (height >= 0.20)
    hush = 1 - 0.7 * down
    glow = alive * hush * s.light
    rgb[leg] += (c["bay"] * (coat * glow * (0.95 + 0.45 * s.ear.rumble * s.drive + 0.4 * storm))[:, None]
                 + c["straw"] * (knee * glow * (0.35 + 0.9 * bent))[:, None]
                 + c["sock"] * (sock * glow * (0.55 + 0.45 * s.ear.thump * s.drive + 0.25 * storm))[:, None])

    # --- sparks along the floor from each hoof that lands
    floor = st["floor"]
    burn = np.zeros(len(floor), np.float32)
    for one in st["stamps"]:
        one[1] += beats
        i, t, power = one
        d = st["reach"][:, i]
        front = 0.25 + 1.5 * t
        burn += (d < front) * (d > front - 0.5 - 0.4 * power) * st["bits"] * (power * np.exp(-t / 0.55))
        burn += (d < 0.36) * (power * np.exp(-t / 0.2))
    st["stamps"] = [o for o in st["stamps"] if o[1] < 1.4]
    rgb[floor] += c["spark"] * (np.minimum(burn, 1.4) * k["sparks"] * glow * (0.75 + 0.45 * storm))[:, None]

    # --- the back, the shiver and the slap, on top
    shine = s.hero_light * alive * (1 - 0.6 * down)
    line = line * np.maximum(st["saddle"], spine > 0.05)    # a dark saddle, until something runs across it
    rgb *= 1 - 0.3 * h.shine
    rgb += c["straw"] * (line * shine * (0.55 + 0.5 * st["swish"] * s.drive + 0.25 * storm + st["slap"]))[:, None]
    rgb += c["sock"] * (line * spine * shine * 1.3)[:, None]
    f.light("slap", c["spark"], 0.3 + 0.7 * s.ear.thump)
