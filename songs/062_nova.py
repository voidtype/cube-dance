"""One star's whole life, lived in one corner of the cube, and what it leaves behind.

A star photographed through a telescope has spikes. Here one corner is the star and the edges
leaving it are its spikes: every note of the song throws one of them out, long as the note is loud, and
wakes a faint distant star in another corner. Four ideas:

- Cloud. At first there's cold dust, and every two bars one hard-edged shell of gas falls in from the
  far corner, quicker as it nears, and is swallowed. The more the star has eaten the wider the shells
  and the whiter it burns.
- Giant. When the beat first arrives the star swells beat by beat into a boiling red ball that
  swallows the edges round it. Then its core gives way: it all falls back into a point, and black.
- Nova. The drop goes off from that corner, not across the cube: a solid white ball with a hard
  side, eaten hollow from within, then the star's layers, hydrogen, sulphur, oxygen, a beat apart.
  Eight bars on, a pulsar is left, turning its two beams through the wreck, then a nursery of new
  stars, then two bodies on crossing orbits, white where one passes through the other. The notes
  are now debris, thrown out along one edge at a time.
- Two stars. In the lull a twin has grown in the far corner and the notes pass between them. They
  go off together, one white and one red, and turn gold where they collide in the six-sided belt
  halfway between. That belt stays as the disc of a black hole: both corners go dark, their notes
  fall into it, and jets leave on the snare.

Nothing is timed to a recording, and all lengths are in beats.
"""

import math

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Score

API = 1
SONG = {"title": "Nova", "artist": "Nu:Logic", "bpm": 174, "seconds": 249}
SWATCHES = {"dust": "#3a1c5e", "white": "#eaf2ff", "blue": "#3c7bff", "giant": "#ff1c08", "boil": "#ff8a1e",
            "oxygen": "#00c8a8", "hydrogen": "#ff1f6a", "sulphur": "#ffb02a"}
KNOBS = {"star": Knob(1.0, 0, 1.5), "gas": Knob(1.0, 0.1, 1.5)}
PADS = {"nova": Pad("fire", "white"), "giant": Pad("hold", "giant")}
STAR, TWIN = 7, 0  # opposite corners


def setup(cube):
    p = cube.xyz / 1.3
    rng = cube.rng
    gaps = np.linalg.norm(cube.xyz[:, None] - cube.corner_xyz[None], axis=2) / 2.6
    waves = rng.normal(size=(5, 3))
    waves /= np.linalg.norm(waves, axis=1)[:, None]
    warp = 0.9 * np.sin(p @ waves[3] * 2.3) + 0.7 * np.sin(p @ waves[4] * 3.4 + 1)
    axis = (cube.corner_xyz[STAR] - cube.corner_xyz[TWIN]) / np.linalg.norm(cube.corner_xyz[STAR] * 2)
    side = np.cross(axis, [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side)
    other = np.cross(axis, side)
    home = cube.corner_xyz
    state = {
        "xyz": cube.xyz.astype(np.float32), "bolts": [], "count": 0, "wreck": 0.0,
        "arms": [np.stack([np.abs(cube.xyz - home[i]).argmax(axis=1) == j for j in range(3)]).astype(np.float32)
                 for i in range(8)],  # which of a corner's three edges each light belongs to
        "hero": Hero("voice", 300, 1100), "score": Score(), "gaps": gaps.astype(np.float32),
        "tufts": [(p @ w * k + warp * m).astype(np.float32) for w, k, m in zip(waves, (3.0, 4.6, 8.0), (1.0, 1.4, 1.8))],
        "grain": rng.random(cube.n).astype(np.float32), "dir": p / np.linalg.norm(p, axis=1)[:, None],
        "high": (p @ axis), "turn": np.arctan2(p @ other, p @ side) / TAU % 1.0,
        "side": side, "other": other, "axis": axis,
        "mass": 0.0, "giant": 0.0, "sink": 0.0, "clock": 0.0, "spin": 0.0, "infall": 0.0, "eaten": 0, "held": 0.0, "shells": [], "wink": np.zeros(8), "at": 0,
        "blast": 99.0, "twin": 0.0, "jet": 0.0, "born": np.zeros(8), "beat": 0.0, "novas": 0, "began": 0, "rested": False,
    }
    return {n: v.astype(np.float32) if getattr(v, "size", 0) == cube.n or n == "dir" else v for n, v in state.items()}


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, gaps, step = s.ear, st["gaps"], dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["shells"].clear()
        st["bolts"].clear()
        st.update(mass=0.0, giant=0.0, blast=99.0, twin=0.0, jet=0.0, wreck=0.0, novas=0, began=0, rested=False,
                  infall=0.0, eaten=0, held=0.0)
        st["wink"][:] = st["born"][:] = 0

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - math.exp(-step / (up if to > st[name] else down or up)))

    def add(col, amount):
        rgb[:] += amount.astype(np.float32)[:, None] * col

    # --- how old the star is ---------------------------------------------------------
    after = float(np.clip((s.storm - 0.38) / 0.25, 0, 1))  # the world the explosion leaves
    # It holds through a chorus that thins out, until a real lull
    ease("wreck", float(st["novas"] > 0 and not st["rested"] and s.calm < 6), 1.0, 5.0)
    after = max(after, min(1.0, 1.2 * st["wreck"])) if st["novas"] else after
    before = 1 - after
    st["clock"] += step * (0.0 if f.freeze else 0.4)
    st["beat"] = 1.0 if ear.beat else st["beat"] * math.exp(-step / 0.45)
    # A lull inside the chorus isn't a new star. Only a proper breakdown grows one.
    st["rested"] = st["rested"] or s.calm > 16
    real = s.drop and (st["rested"] or not st["novas"])
    if real:
        st["novas"], st["began"], st["rested"] = st["novas"] + 1, ear.beats, False
    if real or f.pad["nova"].pressed:
        st["blast"], st["mass"], st["giant"] = 0.0, 0.0, 0.0
        st["shells"], st["bolts"] = [], []
    st["blast"] += step
    st["mass"] = min(1.0, st["mass"] + before * alive * step / (56 if st["novas"] else 150))
    swell = min(1.0, (s.opened % 32 + 4) / 26) if s.drive > 0.5 and not after and st["mass"] > 0.8 else 0.0
    ease("giant", max(swell, ear.lift**1.4 * before, f.pad["giant"].held), 3.0, 2.0)
    ease("twin", float(st["novas"] >= 1 and (before > 0.5 or st["novas"] >= 2)), 24.0, 4.0)
    falling = float(np.clip(1 - s.togo / 5, 0, 1)) if s.togo < 5 and before > 0.5 else 0.0
    last = float(s.togo > 0.7)
    double = st["novas"] >= 2
    # The pad's giant swells at once and pushes the wreck aside, whatever the song is doing
    ease("held", float(f.pad["giant"].held), 0.35, 0.7)
    held = st["held"]
    after *= 1 - 0.9 * held
    r1 = gaps[:, STAR]
    r = np.minimum(r1, gaps[:, TWIN]) if double else r1

    # --- the cloud: cold dust sinking towards the star ------------------------------------
    a, b, d = st["tufts"]
    st["sink"] += step * (0.10 + 0.25 * st["giant"] + 2.5 * falling)
    if before > 0.01:
        curd = np.sin(a + 5 * r1 + 2.2 * st["sink"]) * np.sin(b - 0.5 * st["clock"])
        lump = np.clip(curd * 6 - 3.6, 0, 1)
        fall = np.exp(-((st["grain"] * 0.25 + r1 * 1.6 + st["sink"]) % 1.0) / 0.05)
        reach = np.clip(1.25 - 0.45 * r1, 0, 1)
        cold = before * alive * k["gas"] * (1 - 0.7 * st["giant"]) * (1 - falling)
        add(c["dust"], lump * reach * cold * (0.8 + 0.5 * h.level))
        add(c["blue"], fall * lump * cold * (0.12 + 0.5 * st["mass"]))
        if st["novas"]:  # the second cloud is made of what the first star threw out
            add(c["oxygen"], np.clip(-curd * 6 - 4.4, 0, 1) * cold * 0.5)
        # A shell of gas falls in every two bars, lit only where the frame cuts it
        st["infall"] += step / 8
        if st["infall"] >= 1 or ear.beat and ear.beats % 8 == 0 and st["infall"] > 0.6:
            st["infall"], st["eaten"] = 0.0, st["eaten"] + 1
        meal = st["eaten"]
        thick = 0.09 + 0.02 * st["mass"]
        pair = int(meal >= 2)  # once the star is feeding, a second shell chases the first
        for j in range(1 + pair):
            whose = meal - int(j and st["infall"] < 0.5)  # it keeps its colour and corner until it lands
            if j and whose < 2:
                continue
            towards = gaps[:, TWIN if st["novas"] and whose % 2 else STAR]
            way = (st["infall"] + 0.5 * j) % 1.0
            front = 1.65 * (1 - way**1.3)
            shell = np.clip((thick * (1 - 0.3 * pair) - np.abs(towards - front)) * 40, 0, 1)
            gone = before * alive * (1 - st["giant"]) * (1 - falling) * min(1.0, 12 * way)
            add(c[("blue", "hydrogen", "oxygen")[(2 * whose + j) % 3]], shell * gone * k["gas"] * 1.1)

    # --- the red giant -----------------------------------------------------------------
    size = 0.92 * max(st["giant"] * (1 - falling) ** 1.6, held) * (1 + 0.07 * st["beat"])
    if max(st["giant"] * before, held) > 0.02:
        for corner, much in ((STAR, 1.0), (TWIN, st["twin"])):
            if much < 0.05:
                continue
            ball = np.clip((size * much - gaps[:, corner]) * 25, 0, 1)
            rim = np.exp(-np.square((gaps[:, corner] - size * much) / 0.03)) * min(1, 3 * size)
            boil = np.square(np.sin(d + 1.3 * st["clock"]) * np.sin(1.6 * b - 0.9 * st["clock"]))
            cell = np.clip(boil * 9 - 1.6 + 0.7 * st["beat"], 0, 1)  # hot cells, black between them
            glow = max(before * alive * last, held)
            add(c["giant"], ball * (0.05 + 0.75 * cell) * glow)
            add(c["boil"], (ball * np.clip(boil * 3 - 1.7, 0, 1) * 0.8 + rim) * glow)

    # --- what the explosion leaves ----------------------------------------------------------
    act = (ear.beats - st["began"]) // 32
    scene = (3, 1, 4, 3, 2, 4)[act % 6] if double else (0, 1, 2, 4, 1)[act % 5]
    if after > 0.01:
        ridge = 1 - np.abs(np.sin(0.7 * a + 0.35 * st["clock"]))
        wisp = 1 - np.abs(np.sin(0.6 * b - 0.27 * st["clock"]))
        gas = after * k["gas"] * (0.6 + 0.4 * ear.rumble)
        knots = np.clip(ridge * wisp * 9 - 6.6, 0, 1) * (st["blast"] > 9)
        if scene == 2:
            add(c["hydrogen"], knots * gas * 0.8)

    if ear.beat and after > 0.5 and scene == 0 and ear.beats % 4 == 0 and st["blast"] > 3:
        st["shells"] = st["shells"][-3:] + [[0.0, ear.beats // 4 % 3]]
    for shell in st["shells"]:  # its layers, peeling off one after another
        shell[0] += step
        out = 0.24 * shell[0]
        gap = r1 - out
        skin = np.where(gap > 0, np.exp(-np.square(gap / 0.02)), np.clip(3.2 + gap / 0.035, 0, 1))
        add(c[("oxygen", "hydrogen", "sulphur")[shell[1]]], skin * after * math.exp(-shell[0] / 5) * 1.15)

    if after > 0.01 and scene == 1:  # the pulsar: two beams, straight across the cube from each other
        st["spin"] += step / 8 * (-1 if f.reverse else 1)
        for j in range(2 if double else 1):
            turn = TAU * (st["spin"] * (1 - 2 * j) + 0.25 * j)
            lean = 0.45 * st["axis"] * (1 - 2 * j)
            beam = lean + np.cos(turn) * st["side"] + np.sin(turn) * st["other"]
            hit = np.abs(st["dir"] @ (beam / np.linalg.norm(beam)).astype(np.float32))
            wide = np.clip((hit - 0.87) / 0.02, 0, 1)
            add(c["blue"], wide * after * 0.8)
            add(c["white"], np.clip((hit - 0.965) / 0.015, 0, 1) * after * (0.55 + 0.45 * st["beat"]))

    if after > 0.01 and scene == 4:  # two bodies on crossing orbits, hard-sided, white where they share space
        st["spin"] += step / 12 * (-1 if f.reverse else 1)
        depth = []
        for j, big in ((0, 1.18), (1, 0.98)):
            turn = TAU * (st["spin"] * (1 - 2 * j) + 0.15)
            there = 1.6 * (math.cos(turn) * st["side"] + math.sin(turn) * st["other"]) + 0.55 * (1 - 2 * j) * st["axis"]
            far = np.sqrt(np.square(st["xyz"] - there.astype(np.float32)).sum(axis=1))
            depth.append(np.clip((big * (1 + 0.05 * st["beat"]) - far) * 25, 0, 1))
        both = depth[0] * depth[1]
        add(c["hydrogen"], (depth[0] - both) * after * (0.7 + 0.3 * st["beat"]))
        add(c["oxygen"], (depth[1] - both) * after * (0.7 + 0.3 * st["beat"]))
        add(c["white"], both * after * 1.2)

    st["born"] *= math.exp(-step / 4.0)
    if after > 0.5 and scene == 2 and (ear.snap or h.note) and st["born"].max() < 0.8:  # new stars, lit by snare and voice
        st["at"] = (st["at"] + 3) % 7
        st["born"][st["at"]] = 1.0
    for i in np.flatnonzero(st["born"] > 0.04):
        near = gaps[:, i]
        lit = float(st["born"][i])
        add(c[("sulphur", "hydrogen", "oxygen")[i % 3]],
            np.clip((0.86 - 0.6 * lit - near) * 25, 0, 1) * (near > 0.60 - 0.6 * lit) * min(1.0, 1.6 * lit) * after)
        add(c["white"], np.exp(-near / 0.10) * lit**2 * after)

    st["jet"] *= math.exp(-step / 0.9)
    if after > 0.01 and scene == 3:  # the black hole: a disc on the belt between the two stars
        st["spin"] += step / 6 * (-1 if f.reverse else 1)
        if ear.snap and st["jet"] < 0.4:
            st["jet"] = 1.0
        tilt = 0.16 * np.sin(TAU * (st["turn"] - st["clock"] / 13))
        off = np.abs(st["high"] - tilt * 1.5)
        disc = np.clip((0.22 - off) * 25, 0, 1)
        arm = (2 * (st["turn"] - st["spin"]) + 0.55 * off) % 1.0
        hot = np.clip((0.55 - arm) * 12, 0, 1)
        add(c["sulphur"], disc * (0.32 + 0.78 * hot) * after)
        add(c["white"], disc * (arm < 0.07) * after * 0.9)
        head = 0.75 * (1 - st["jet"])
        jet = np.exp(-np.square((r - head) / 0.07)) * st["jet"]
        add(c["blue"], jet * after * 1.3)

    # --- everything makes way for the star -------------------------------------------------
    rgb *= (1 - 0.45 * h.shine * (0.5 + 0.5 * before)) * s.light

    # --- the nova -------------------------------------------------------------------------
    t = st["blast"]
    if t < 9:
        rgb *= min(1.0, max(0.0, t - 7, held))  # nothing but the shells for the first two bars
        # The first beat: a solid ball of light with a hard side, then hollowed out from its heart
        if t < 5:
            if double:
                edge = 0.80 + 0.12 * min(1.0, t) + 0.08 * min(2.0, max(0.0, t - 1.0))
                hole = 1.3 * (1 - math.exp(-max(0.0, t - 1.0) / 0.7))
                one, two = (np.clip((edge - gaps[:, i]) * 40, 0, 1) for i in (STAR, TWIN))
                both = one * two
                empty = np.clip((r - hole) * 40, 0, 1) * math.exp(-max(0.0, t - 3.2) / 0.8)
                add(c["white"], (one - both) * empty * 1.4)
                add(c["hydrogen"], (two - both) * empty * 1.4)
                add(c["sulphur"], both * min(1.0, 5 - t) * 1.4)
            else:
                edge = 0.78 + 0.25 * min(1.0, t) + 0.27 * max(0.0, t - 1)
                hole = 2.13 * (1 - math.exp(-max(0.0, t - 1) / 1.4)) + 0.12 * min(1.0, max(0.0, t - 0.7) * 4)
                shell = np.clip((edge - r) * 40, 0, 1) * np.clip((r - hole) * 40, 0, 1)
                add(c["white"], shell * (r < edge - 0.12) * 1.5)
                add(c["blue"], shell * (r >= edge - 0.12) * 1.5)
        # Its layers leave a beat apart, thin and hard, slowing as they go. Black in between.
        far = 1.0 if double else 1.85
        for name, wait, wide in (("blue", 0.0, 0.0), ("hydrogen", 1.0, 0.09), ("sulphur", 2.0, 0.09),
                                  ("oxygen", 3.0, 0.09), ("hydrogen", 4.5, 0.06), ("oxygen", 6.0, 0.06)):
            age = t - wait
            if age < 0 or double and (name == "sulphur" or wait == 4.5):
                continue
            front = far * (1 - math.exp(-age / 1.6)) * (1.7 if double else 1.15) + 0.03
            behind = front - r
            wide *= 0.65 if double else 1.0  # two of everything, so half as thick
            if name == "blue":  # sparks thrown off the back of the first one
                spark = np.clip(np.sin(d - 9 * age) * 8 - 6, 0, 1)
                add(c["blue"], spark * (behind > 0.1) * (behind < (0.35 if double else 0.55)) * math.exp(-age / 1.5) * 1.2)
            else:
                hard = np.clip((wide - np.abs(behind - wide)) * 40, 0, 1)
                add(c[name], hard * math.exp(-max(0, age - 2) / 1.5) * 1.3)
        if double and t > 2.5:  # where the two shells hit, a belt halfway between that stays alight
            belt = np.clip((0.10 + 0.12 * math.exp(-(t - 2.5) / 1.2) - np.abs(st["high"])) * 25, 0, 1)
            add(c["sulphur"], belt * min(1.0, max(0.25, 9 - t)) * 1.1)

    # --- the star, and its spikes: the hero --------------------------------------------------
    st["wink"] *= math.exp(-step / 1.6)
    if h.note:
        st["at"] = (st["at"] + 3) % 7
        st["wink"][st["at"]] = 1.0
        st["count"] += 1
        if after > 0.5 and t > 5:
            st["bolts"] = st["bolts"][-3:] + [[0.0, st["count"] % 3, TWIN if double and st["count"] % 2 else STAR]]
    shine = k["star"] * alive * s.hero_light * last
    young = before * (1 - st["giant"])
    core = 0.06 + 0.07 * st["mass"] + 0.05 * h.level
    long = (0.06 + 0.12 * young + (0.42 + 0.45 * max(st["mass"], after)) * h.level) * (1 - 0.8 * falling)
    # What's left of the star after the nova: spikes, a cinder, an ember, nothing at all, a cinder
    left = 1 - after**3 * (1 - (0.75, 0.45, 0.25, 0.0, 0.35)[scene]) * min(1.0, max(0.0, t - 5) / 2)
    long = long * left
    shine, core, long = float(shine), float(core), float(long)
    tone = c["white"] * (0.55 + 0.45 * max(st["mass"], after, falling)) + c["hydrogen"] * 0.5 * young * (1 - st["mass"])
    for corner, much in ((STAR, 1.0), (TWIN, st["twin"])):
        if much < 0.05:
            continue
        if st["novas"] and young > 0.1:  # in the second lull the two stars take turns to speak
            much *= 1 - 0.85 * young * float((st["count"] % 2 == 0) == (corner == TWIN))
        near = gaps[:, corner]
        # One edge speaks for each note, until the giant or the nova lights all three
        arms = st["arms"][corner]
        alone = 0.94 * young * (1 - falling)
        pick = 1 - alone * (1 - arms[st["count"] % 3])
        spike = np.clip((long * f.size - near) * 25, 0, 1) * pick
        add(tone, (np.exp(-np.square(near / core)) * (0.22 + 1.0 * h.level) + spike * (0.10 + 0.25 * before + 1.1 * h.level)) * shine * much * left)
        add(c["blue"], np.exp(-np.square((near - long) / 0.05)) * pick * 1.2 * h.level * shine * much * (1 - st["giant"]) * left)
    for bolt in st["bolts"]:  # debris: one hard-ended streak for each note, splitting where the edge does
        bolt[0] += step
        nose = 0.10 + 0.42 * bolt[0]
        end = 1.12 if scene == 3 else 1.75  # it falls into the disc if there is one
        near = gaps[:, bolt[2]]
        streak = np.clip((nose - near) * 40, 0, 1) * np.clip((near - nose + 0.24) * 40, 0, 1) * (near < end)
        streak *= st["arms"][bolt[2]][bolt[1]] * shine * after
        add(c["white"], streak * (near > nose - 0.07) * 1.4)
        add(c[("blue", "oxygen", "sulphur", "hydrogen", "blue")[scene]], streak)
    st["bolts"] = [bolt for bolt in st["bolts"] if bolt[0] < 4.8]
    for i in np.flatnonzero(st["wink"] > 0.04):  # the far stars that answer
        add(c["white"], np.exp(-gaps[:, i] / 0.13) * float(st["wink"][i]) * shine * (0.55 + 0.2 * after))
    np.clip(rgb, 0, 1.6, out=rgb)
    f.light("nova", c["white"], 0.2 + 0.8 * st["giant"])
