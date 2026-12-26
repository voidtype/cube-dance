"""The dance floor as a guillotine. A slanted silver blade is winched up the posts one click a beat, over
a row of glitter-red heads that nod along the floor. It hangs at the top through the build, the last thing
lit. The drop lets go of the rope: a solid slab of silver a third of a post thick falls from roof to floor in a
third of a beat, red goes up all four posts to the roof where it lands, and the heads roll off along the edges, shedding sequins, and go on dancing without their bodies.
The riff is a sword: every note is one more tilted cut through the cube, silver on one side and red on the
other. The second drop is scissors as well: two upright slabs shut from both sides at once while the first one falls.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "1009196_Heads_Will_Roll_A_Trak_Club_Mix", "artist": "", "bpm": 132.0, "seconds": 384}
SWATCHES = {"steel": "#dfe9ff", "red": "#ff0620", "wine": "#7a0018", "sequin": "#ff7a9c"}
KNOBS = {"cuts": Knob(1.0, 0, 1.5), "heads": Knob(1.0, 0, 1.5)}
PADS = {"chop": Pad("fire", "steel")}
HEADS = 7


def setup(cube):
    turns = np.array([[0.5, 1, 0.3], [-0.9, 0.7, 0.4], [0.2, 0.8, -1], [1, 0.45, -0.6], [-0.4, 1, 0.8],
                      [0.9, -0.5, 0.7], [-1, 0.6, -0.3], [0.1, 1, -0.7]], np.float32)
    turns /= np.linalg.norm(turns, axis=1)[:, None]
    g = Place(cube)
    return {"hero": Hero("lead", 300, 1500), "score": Score(), "at": g, "walk": Walkers(cube, HEADS),
            "cuts": [], "turns": (cube.xyz @ turns.T).astype(np.float32), "n": 0,
            "slant": (g.up - 0.09 * g.x - 0.04 * g.z).astype(np.float32), "xyz": cube.xyz.astype(np.float32),
            "tall": (np.abs(g.x) > 0.69) & (np.abs(g.z) > 0.69), "bigs": 0, "snip": 9.0,
            "blade": 0.0, "to": 0.0, "fall": 9.0, "hit": 9.0, "roll": np.zeros(HEADS), "sequins": np.zeros(cube.n, np.float32),
            "seats": 0.14 + 0.72 * np.arange(HEADS) / (HEADS - 1), "loose": 0.0, "big": 999.0, "rest": 0.0, "weight": 0.0, "party": 0.0, "tick": 0.0, "fallen": 0,
            "pace": np.where(np.arange(HEADS) % 2, -1, 1) * (0.55 + 0.08 * np.arange(HEADS))}


def struck(f, st, s):
    """The first full-weight kick after a rest of a bar or more. Needs no deck, and lands on the kick itself."""
    ear, wave = s.ear, f.audio.wave
    st["big"] += f.dt / s.span
    st["rest"] = max(st["rest"] - 0.5 * f.dt / s.span, s.calm if s.calm > 0 else 0.0)
    weight = 0.0
    if wave is not None and len(wave) >= 32:
        total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
        low = (total[12:] - total[:-12]) / 12
        weight = float(np.sqrt(np.square(low).mean())) / max(ear._full, 1e-3)
    st["weight"] = max(weight, st["weight"] * np.exp(-f.dt / 0.05))
    hit = st["big"] > 12 and (s.drop or st["rest"] > 4 and s.opened >= 8 and (ear.kick or ear.beat) and st["weight"] > 0.85)
    if hit:
        st["big"], st["rest"] = 0.0, 0.0
    return bool(hit)


def ring(u):
    """A place on the floor square, in metres, u edges from the front left corner."""
    u = u % 4
    side, w = u.astype(int), u % 1 * 2 - 1
    x = np.choose(side, [w, np.ones_like(w), -w, -np.ones_like(w)])
    z = np.choose(side, [np.ones_like(w), -w, -np.ones_like(w), w])
    return np.stack((x, -np.ones_like(w), z), 1) * 1.28


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["cuts"].clear()
        st["sequins"][:] = 0
        st.update(blade=0.0, to=0.0, fall=9.0, hit=9.0, loose=0.0, fallen=0, snip=9.0, big=999.0, rest=0.0, party=0.0)
    alive = min(1.0, 3 * f.energy)
    calm = s.drive < 0.5
    twin = 0.5 + 0.5 * np.sin(6.283 * (g.grain * 37 + 1.7 * f.t * (0.5 + g.grain)))

    # The winch: up one click a beat, and let go on the drop, then every 16 beats of it
    if calm and s.calm < 0.5:
        st["to"] = min(st["to"], 0.12)
    big = struck(f, st, s)
    goal = s.drive * (1.0 if st["big"] < 96 else 0.0)
    st["party"] = 1.0 if big else st["party"] + (goal - st["party"]) * (1 - np.exp(-beats / 3))
    party = st["party"]
    st["bigs"] += big
    chop = big or f.pad["chop"].pressed
    if ear.beat and not chop:
        if party > 0.5 and st["fall"] > 15.5:
            chop = True
        else:
            st["to"] = min(1.0, st["to"] + (0.09 if party > 0.5 else 0.045 if calm else 1 / 60))
            st["tick"] = 1.0
    if chop:
        st.update(fall=0.0, hit=9.0, blade=1.0, to=0.0, fallen=st["fallen"] + 1)
        st["loose"] = 1.0
        if st["bigs"] >= 2 if big else st["fallen"] % 2 == 0:  # scissors as well
            st["snip"] = 0.0
    st["snip"] += beats
    st["fall"] += beats
    st["hit"] += beats
    st["tick"] *= np.exp(-beats / 0.25)
    if st["fall"] < 0.34:
        st["blade"] = 1 - (st["fall"] / 0.34) ** 2
    elif st["fall"] - beats < 0.34:
        st["blade"], st["hit"] = 0.0, 0.0
    elif st["fall"] > 4:
        st["blade"] += (st["to"] - st["blade"]) * (1 - np.exp(-f.dt / 0.05))
    if st["fall"] > 4 and party < 0.3:
        st["loose"] *= np.exp(-beats / 6)
    falling = np.exp(-max(0, st["fall"] - 0.34) / 0.9)

    # Red splash up the posts, a jet for each strip, bouncing on the beat
    splash = np.exp(-st["hit"] / 5) if st["hit"] < 9 else 0.0
    kick = ear.thump
    if party > 0.05 or splash > 0.02:
        jet = (0.16 + 0.95 * splash) * (0.25 + 0.75 * g.lane) * (0.45 + 0.55 * kick) * max(splash, 0.8 * party)
        inked = np.clip((jet - g.up) * 30, 0, 1) * g.post * (0.45 + 0.5 * twin)
        if st["hit"] < 6:  # where it lands: every strip of every post, floor to roof, then it drains
            high = 1.1 * min(1.0, 0.2 + st["hit"] / 0.3) - max(0.0, st["hit"] - 1.5) * (0.12 + 0.35 * g.lane)
            inked = np.maximum(inked, np.clip((high - g.up) * 30, 0, 1) * st["tall"] * (1.0 - 0.25 * twin))
        rgb += c["red"] * (inked * alive)[:, None]
    # The block they lie on: a thin wine line, front and back, only while the blade is hanging
    seat = (g.up < 0.05) * (np.abs(g.x) < 0.8) * (np.abs(g.z) > 0.9)
    rgb += c["wine"] * (seat * alive * (0.35 + 0.5 * kick * s.drive) * (1 - st["loose"]))[:, None]

    # Heads: nodding in a row, one more every eight beats, then rolling, then off round the frame
    many = HEADS if st["fallen"] or calm else min(HEADS, 1 + s.opened // 8)
    st["roll"] += beats * st["pace"] * st["loose"] * (0.35 + 1.1 * kick)
    if st["loose"] < 0.05:
        st["roll"] *= 0
    if party > 0.5 and st["big"] // 32 % 2 == 1:
        st["walk"].move(beats * (0.15 + 1.3 * kick) * 0.6)
        there = st["walk"].at
    else:
        there = ring(st["seats"] + st["roll"] + 2 * (np.arange(HEADS) % 2))
        nod = np.abs(np.sin(np.pi * (ear.beats + np.arange(HEADS)) / 2)) * kick
        there[:, 1] += 0.10 * nod
    gap = np.zeros((f.cube.n, many), np.float32)
    for k in range(3):
        gap += np.square(np.subtract.outer(st["xyz"][:, k], there[:many, k].astype(np.float32)))
    near = gap.min(axis=1)
    size = 0.23 + 0.05 * kick * s.drive + 0.05 * party
    head = np.clip((size - np.sqrt(near)) * 25, 0, 1)
    st["sequins"] = np.maximum(st["sequins"] * np.exp(-beats / 3.5), head * st["loose"])
    rgb *= (1 - 0.7 * head)[:, None]
    rgb += c["red"] * (head * f.knob["heads"] * (1.5 + 0.7 * twin) * alive * 1.2)[:, None]
    rgb += c["steel"] * (head * (twin > 0.93) * alive)[:, None]
    shed = st["sequins"] * (g.grain > 0.72) * (1 - head) * twin
    rgb += (c["sequin"] * (shed * 1.1)[:, None] + c["steel"] * (shed * (g.grain > 0.92))[:, None]) * alive

    # Breakdown: sequins come down slowly through the dark, on a few strips
    if calm:
        fall = (g.up * 1.3 + 0.09 * f.t / s.span + g.lane * 7) % 1.0
        dust = np.clip(1 - fall / 0.16, 0, 1) * (g.lane > 0.62) * (g.grain > 0.5) * twin
        rgb += c["sequin"] * (dust * 0.7 * alive * min(1, s.calm / 4))[:, None]
    rgb *= s.light

    # The riff: every note one cut
    if h.note:
        st["n"] += 1 + (st["n"] % 3 == 2)
        st["cuts"] = st["cuts"][-3:] + [[0.0, st["n"] % 8, 0.9 * (h.pitch - 0.5) + 0.3 * (-1) ** st["n"]]]
    for one in st["cuts"]:
        one[0] += beats * (0.35 if h.on and one is st["cuts"][-1] else 1)
        glow = np.exp(-one[0] / 0.45)
        if glow < 0.04:
            continue
        d = st["turns"][:, one[1]] - one[2] - 0.12 * one[0]
        metal, wound = (d > 0) & (d < 0.15), (d <= 0) & (d > -0.28 * (1 - glow) - 0.06)
        power = f.knob["cuts"] * alive * s.hero_light * glow
        rgb += c["steel"] * (metal * 1.35 * power)[:, None] + c["red"] * (wound * 1.0 * power)[:, None]

    # The blade itself: a hard lower edge, dull steel above it, and the streak it leaves
    dropping = st["fall"] < 0.34 or st["hit"] < 0.5
    if dropping:  # a slab with a hard lower edge, from above the roof to the floor
        edge = st["slant"] + 0.10 - 0.98 * st["blade"]
        body = lip = (edge > 0) & (edge < 0.38)
    else:
        edge = st["slant"] - 0.10 - 0.72 * st["blade"]
        body = (edge > 0) & (edge < 0.20)
        lip = (edge > 0) & (edge < 0.08)
    shown = alive * s.hero_light * (0.75 + 0.25 * s.drive)
    rgb *= (1 - 0.8 * body)[:, None]
    rgb += c["steel"] * ((0.35 * body + (0.85 + 0.5 * st["tick"]) * lip) * max(shown, float(dropping)))[:, None]
    if falling > 0.03:
        rgb += c["steel"] * ((edge > 0) * g.post * (g.lane < 0.5) * falling * 0.7 * (st["hit"] > 0.5) * np.clip(1.1 - edge, 0, 1))[:, None]
    if st["snip"] < 5:  # the scissors: they shut from both sides together, and stay shut for a beat
        inner = 0.98 * max(0.0, 1 - (st["snip"] / 0.34) ** 2)
        shut = (np.abs(g.x) >= inner - 0.04) & (np.abs(g.x) < inner + 0.34)
        rgb *= (1 - 0.8 * shut)[:, None]
        rgb += c["steel"] * (shut * 1.15 * float(np.exp(-max(0.0, st["snip"] - 1.3) / 0.8)))[:, None]
    slam = np.exp(-st["hit"] / 0.5) if st["hit"] < 9 else 0.0
    if slam > 0.02:
        rgb += c["steel"] * ((g.up < 0.07) * slam * 1.2)[:, None]
    f.light("chop", c["steel"], 0.2 + 0.8 * st["blade"])
