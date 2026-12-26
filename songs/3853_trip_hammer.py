"""A trip hammer nobody alive built.

Four wooden pegs creep round one side of the cube like a mill wheel. One of them always leans on the
tail of an iron beam, and as it goes down, the hammer head on the nearest post goes up. When the kick is
heard the peg slips off and the head falls the whole height of the frame. What lies on the block starts
as dull ember and gets hotter with each blow. At the drop a sheet of white sparks skids out over the
floor and for one bar a small sun beats there. After that it's metal: every blow draws the bar longer
along the floor, the bass glows through it, and every eight bars it's quenched in blue steam. The later
drops bring more hammers.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "GxDSWORK (Original Mix)", "artist": "Klinical", "bpm": 140.0, "seconds": 294}
SWATCHES = {"iron": "#3f5f9e", "wood": "#a8551c", "ember": "#c21a00", "gold": "#ff8a12", "sun": "#ffd873",
            "spark": "#fff6e6", "steam": "#4fb4ff"}
KNOBS = {"sparks": Knob(1.0, 0, 1.4), "iron": Knob(1.0, 0.3, 1.5)}

BLOCKS = (5, 0, 1, 4)  # floor corners in the order the hammers join: nearest, across from it, the others


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    post = [(np.abs(x - cube.corner_xyz[b, 0]) < 0.36) & (np.abs(z - cube.corner_xyz[b, 2]) < 0.36) for b in BLOCKS]
    # Once round the wheel's side of the cube, 0 to 4: down the front post, back, up, forward
    side = np.abs(z) > np.abs(y)
    turn = np.where(side, np.where(z > 0, 0.5 - y / 2.6, 2.5 + y / 2.6), np.where(y < 0, 1.5 - z / 2.6, 3.5 + z / 2.6)) % 4
    floor, near = np.flatnonzero(y < -0.94), [np.flatnonzero(p) for p in post]
    far = [np.linalg.norm(cube.xyz - cube.corner_xyz[b], axis=1).astype(np.float32) for b in BLOCKS]
    # Walking distance over the floor from each block
    walk = [np.abs(x - cube.corner_xyz[b, 0]) + np.abs(z - cube.corner_xyz[b, 2]) for b in BLOCKS]
    return {"hero": Hero("bass", 40, 190), "score": Score(), "at": Place(cube), "y": y, "turn": turn,
            "wheel": x < -0.94, "far": far, "walk": [w[floor] for w in walk], "floor": floor, "near": near,
            "legs": np.flatnonzero(np.any(post, axis=0)),
            "since": np.full(4, 99.0), "from": np.zeros(4), "heat": np.zeros(4), "blows": np.zeros(4), "next": 0,
            "pegs": 0, "pace": 4.0, "glow": 0.0, "show": np.array([1.0, 0, 0, 0]), "scene": 0, "quench": 99.0, "rise": 0.0}


def add(rgb, where, tone, light):
    rgb[where] += (tone * light[:, None]).astype(np.float32)


def lifted(beats, pace):
    """How high a head is, this long after its blow: a rest on the block, a steady lift, a wait at the top."""
    u = np.clip((beats - 0.35) / max(pace - 0.6, 0.8), 0, 1)
    return u * u * (3 - 2 * u)


def render(f, rgb):
    st, c, y = f.state, f.colour, f.state["y"]
    s, h, g = st["score"].follow(f, st["hero"]), st["hero"], st["at"]
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["since"][:], st["heat"][:], st["blows"][:], st["quench"] = 99.0, 0.0, 0.0, 99.0
    alive = min(1.0, 3 * f.energy)
    storm = s.storm
    st["since"] += beats
    st["quench"] += beats
    st["heat"] *= np.exp(-beats / 40)
    st["glow"] += (h.level - st["glow"]) * (1 - np.exp(-f.dt / 0.07))
    glow = st["glow"]

    # How many hammers are working
    if s.drop:
        st["scene"], st["blows"][:], st["quench"] = 0, 0.0, 99.0
    elif s.scene != st["scene"]:
        st["scene"] = s.scene
        if storm > 0.4 and s.since > 20:
            st["quench"], st["blows"][:], st["heat"][:] = 0.0, 0.0, 0.25
    crew = (2, 4)[(s.scene + max(0, s.drops - 1)) % 2] if storm > 0.4 and s.drops and s.since > 4 else 1
    st["show"] += ((np.arange(4) < crew) - st["show"]) * (1 - np.exp(-beats / 0.7))

    # A blow: the first falls on kicks, the second on snares, four take turns
    hit = -1
    if s.drop:
        hit = 0
    elif crew == 1 and ear.kick or crew == 2 and (ear.kick or ear.snap) or crew == 4 and (ear.kick or ear.snap):
        hit = 0 if crew == 1 else (0 if ear.kick else 1) if crew == 2 else st["next"] % 4
        if st["since"][hit] < 0.9 or st["since"].min() < 0.45 or f.energy < 0.04:
            hit = -1
    struck = [0, 1] if s.drop and s.drops % 2 == 0 else [hit] if hit >= 0 else []
    for k in struck:
        if k == 0:
            st["pace"] += (np.clip(st["since"][0], 1.5, 4.0) - st["pace"]) * 0.5
            st["pegs"] = (st["pegs"] + 1) % 4
        st["from"][k] = 1.0 if s.drop else lifted(st["since"][k], st["pace"])
        st["since"][k] = 0.0
        st["heat"][k] = min(1.0, st["heat"][k] + (0.16 if storm > 0.4 else 0.07))
        st["blows"][k] += 1
        st["next"] += 1

    # --- the wheel, one peg always on the tail ---
    up = lifted(st["since"][0], st["pace"])
    if st["since"][0] < 0.35:  # it slips off, and the next one comes round
        up_wheel = -0.12 * (1 - st["since"][0] / 0.35)
    else:
        up_wheel = up
    lone = 1.0 - 0.55 * storm
    gap = np.abs((st["turn"] - 0.10 - 0.80 * up_wheel - st["pegs"] + 0.5) % 1.0 - 0.5)
    leaning = np.abs(st["turn"] - 0.10 - 0.80 * up_wheel) < 0.3
    peg = np.clip((0.085 - gap) * 60, 0, 1) * st["wheel"]
    rgb += c["wood"] * (peg * np.where(leaning, 1.0, 0.42) * alive * lone)[:, None]

    # --- the heads ---
    for k in range(4):
        show = st["show"][k] * alive
        if show < 0.03:
            continue
        gone, height = st["since"][k], lifted(st["since"][k], st["pace"] if crew == 1 else 1.6 * crew)
        foot = -1.02 + 1.62 * height
        idx = st["near"][k]
        v = y[idx]
        body = np.clip((v - foot) * 30, 0, 1) * np.clip((foot + 0.80 - v) * 30, 0, 1)
        lip = np.clip((0.12 - np.abs(v - foot - 0.08)) * 30, 0, 1)
        ring = np.exp(-gone / 0.5)
        add(rgb, idx, c["iron"], body * (0.75 + 0.6 * ring) * show * f.knob["iron"])
        add(rgb, idx, c["gold"] * (0.40 + 0.5 * st["heat"][k]) + c["spark"] * ring * 0.8, lip * show)
        if gone < 0.4:  # the fall itself hangs in the air for a moment
            path = (v > foot + 0.7) * (v < -0.3 + 1.6 * st["from"][k])
            add(rgb, idx, c["iron"], path * 1.1 * (1 - gone / 0.4) ** 2 * show)

    # --- what lies on the block ---
    drop_near = s.since < 4.2
    floor = st["floor"]
    grain_on = g.grain[floor] > 0.72
    quench = np.exp(-st["quench"] / 3.0)
    for k in range(4):
        show = st["show"][k] * alive
        if show < 0.03:
            continue
        heat, ring = st["heat"][k], np.exp(-st["since"][k] / 0.45)
        size = 0.24 + 0.16 * heat + 0.10 * ring
        idx = f.cube.corner[BLOCKS[k]]
        lump = np.clip((size - st["far"][k][idx]) * 25, 0, 1)
        hot = c["ember"] + (c["gold"] - c["ember"]) * min(1.0, 1.1 * heat + 0.5 * ring)
        add(rgb, idx, hot, lump * (0.40 + 0.45 * heat + 0.5 * ring) * show)
        back = st["walk"][k]
        if s.drops and storm > 0.05 and not (drop_near and k < 2):  # drawn out along the floor, a blow at a time
            long = min(2.5, 0.7 + 0.24 * st["blows"][k]) / (1.0 if crew < 4 else 1.7)
            bar = np.clip((long - back) * 14, 0, 1)
            cool = np.clip(back / max(long, 0.1), 0, 1)
            pulse = 0.28 + 0.95 * glow * (0.65 + 0.35 * np.cos(5.0 * back - 6.283 * f.audio.beat))
            white = np.square(1 - cool)[:, None]
            add(rgb, floor, c["sun"] * white + c["gold"] * (1 - white), bar * pulse * storm * show)

        # sparks run out over the floor from each blow
        t = st["since"][k]
        reach = (0.7 + 0.5 * heat) if storm < 0.4 or not s.drops else 2.2
        if t < 2 and not s.since < 2:
            front = reach * (1 - np.exp(-t / 0.35))
            fly = grain_on * (back < front + 0.05) * np.clip(1 - (front - back) / 0.7, 0, 1)
            add(rgb, floor, c["spark"], fly * np.exp(-t / 0.55) * 0.95 * show * f.knob["sparks"])

    if quench > 0.03 and storm > 0.05:  # into the water: blue steam climbs the posts in puffs
        st["rise"] += beats * 0.35
        legs = st["legs"]
        puff = (y[legs] * 0.55 + g.lane[legs] * 0.35 - st["rise"]) % 0.5
        steam = np.clip((0.14 - puff) * 25, 0, 1) * (y[legs] < -1.3 + 1.1 * st["quench"])
        add(rgb, legs, c["steam"], steam * quench * 0.85 * storm)
        add(rgb, floor, c["steam"], np.full(len(floor), np.exp(-st["quench"] / 0.8) * 0.7))
    rgb *= s.light

    # --- the drop: a sheet of sparks along the floor, then a small beating sun ---
    if s.since < 5:
        suns = (0, 1) if s.drops % 2 == 0 else (0,)
        t = s.since
        for k in suns:
            back, front = st["walk"][k], 5.6 * (1 - np.exp(-t / 0.55))
            sheet = np.clip((front - back) * 8, 0, 1) * np.clip(1 - (front - back) / 2.8, 0, 1)
            add(rgb, floor, c["spark"], sheet * (0.3 + 0.7 * (g.grain[floor] > 0.4)) * 1.2 * np.exp(-t / 2.0) * f.knob["sparks"])
            throb = np.exp(-(t % 1.0) / 0.35)
            fade = np.clip((4.6 - t) * 1.6, 0, 1)
            size = 0.95 + 0.30 * throb + 0.12 * glow
            core = np.clip((size - st["far"][k]) * 14, 0, 1)
            halo = np.clip(1 - np.abs(st["far"][k] - size - 0.30 - 0.25 * (t % 1.0)) / 0.06, 0, 1) * (1 - t % 1.0)
            rgb += c["sun"] * (core * (0.75 + 0.35 * throb) * fade)[:, None] + c["gold"] * (halo * 0.8 * fade)[:, None]    # In the dark before it, only the ember is left
    if s.light < 0.9:
        ember = np.clip((0.30 - st["far"][0]) * 25, 0, 1)
        rgb += c["ember"] * (ember * (1 - s.light) * s.hero_light * alive * (0.4 + 0.4 * glow))[:, None]
