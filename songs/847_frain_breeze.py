"""An ice cream headache. Slush sits in a cup round the foot of the cube and is sucked up one front post like a
straw, a gulp of fat lumps on every beat, then across the forehead, the top front rail. Each snare jabs a cold
spike out of the far top corner. Then the headache lands: splintered needles jam in from all eight corners, the
top four on the kick and the bottom four on the snare, squeezing what's left of the slush into the middle of
each edge as the bass growls. They thaw, dripping down the posts until the cup is full, and the next sip comes
up the other straw in another flavour. If the music stops, one needle creeps down and waits for it."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
SONG = {"title": "4681213_FrainBreeze_Original_Mix", "artist": "", "bpm": 108.01, "seconds": 233}
SWATCHES = {"raspberry": "#ff0f5a", "mango": "#ff7a00", "ice": "#38b4ff", "frost": "#eafaff"}
SIP, FREEZE, THAW = 32, 20, 12  # beats


def setup(cube):
    at = Place(cube)
    x, y, front = at.x, at.y, at.z > 0.7
    straws = []
    for way in (-1, 1):  # floor rail 0-1, the straw 1-2, forehead 2-3
        rail = np.where(y < 0, (1 + way * x) / 2, 2 + (1 - way * x) / 2)
        path = np.where(at.post, np.where(way * x > 0, 1 + at.up, 99.0), rail)
        straws.append(np.where(front, path, 99.0).astype(np.float32))
    splinter = 0.30 + 0.70 * at.lane
    thin = np.where(at.z > 0, 1.0, at.lane < 0.4)
    return {"hero": Hero("bass", 45, 260), "score": Score(fade=False), "at": at, "straws": straws, "front": front,
            "splinter": splinter, "thin": thin, "bowl": front | (at.z > -0.8) & (at.lane < 0.45), "top": y > 0, "tall": (at.post | at.corner) & (at.z > -0.8),
            "spike": [at.gaps[:, 3] * 2 / splinter, at.gaps[:, 7] * 2 / splinter],
            "lump": 0.55 + 0.2 * np.sin(9 * at.up + 5 * x),
            "clock": 0.0, "round": 0, "goal": 0.0, "pump": 0.0, "fall": 0.0, "hush": 0.0, "stab": [0.0, 0.0],
            "jab": 9.0, "slam": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(clock=0.0, round=0, hush=0.0, jab=9.0, slam=9.0)
    alive, drive = min(1.0, 3 * f.energy), s.drive
    st["slam"] += b
    st["jab"] += b
    # A gap in the music, and its return: that's when the pain hits
    if drive < 0.45:
        st["hush"] += b
    elif drive > 0.7:
        if st["hush"] > 2.5:
            st["clock"], st["slam"] = float(SIP), 0.0
        st["hush"] = 0.0
    waiting = st["hush"] > 1.0
    if not waiting:
        st["clock"] += b
    if st["clock"] >= SIP + FREEZE + THAW:
        st["clock"], st["round"] = 0.0, st["round"] + 1
    k, way = st["clock"], st["round"] % 2
    slush = c["mango"] if st["round"] % 3 == 1 else c["raspberry"]
    if ear.beat:
        st["goal"] += 0.5
        st["stab"][0] = 1.0
    if ear.snap:
        st["stab"][1] = 1.0
        if st["jab"] > 0.8:
            st["jab"] = 0.0
    st["pump"] += (st["goal"] - st["pump"]) * (1 - np.exp(-b / 0.22))
    st["fall"] += b * 0.55
    for i in (0, 1):
        st["stab"][i] *= np.exp(-b / 0.55)

    pink, ice, hot = (np.zeros(at.n, np.float32) for _ in range(3))
    if waiting:
        cup, creep = 0.09, min(1.9, 0.15 * st["hush"])
        d = st["spike"][1 - way]
        ice += (d < creep) * 0.6
        hot += (np.abs(d - creep) < 0.12) * (0.5 + 0.5 * h.level)
    elif k < SIP:
        cup = 0.28 - 0.20 * k / SIP
        path = st["straws"][way]
        reach = min(3.1, 1.0 + (np.floor(k) + min(1.0, 3 * (k % 1))) / 5)  # higher with every gulp
        lumps = (3.0 * path - st["pump"]) % 1.0
        fat = 0.40 + 0.20 * h.level
        flow = (path < reach) * (lumps < fat)
        pink += flow * (0.70 + 0.30 * ear.thump)
        hot += flow * (lumps > fat - 0.13) * 0.8  # a chip of ice on the front of each lump
        long = 1.7 * min(1.0, 0.5 + k / 24) * np.exp(-st["jab"] / 0.7)
        d = st["spike"][1 - way]
        ice += (d < long) * 0.9
        hot += (d < long) * (d > long - 0.22)
        pink *= d > long
        if k > SIP - 1.5:  # it stops halfway up: uh-oh
            pink *= 0.25
            ice *= 0.3
            hot *= 0.2
    else:
        frozen = k < SIP + FREEZE
        melt = 0.0 if frozen else (k - SIP - FREEZE) / THAW
        cup = 0.08 + 0.20 * melt
        up, down = st["stab"]
        rest = 0.48 if frozen else 0.48 * (1 - melt)
        tops, bottoms = rest + (0.62 - 0.35 * melt) * up, rest + (0.62 - 0.35 * melt) * down
        if st["slam"] < 2 or k < SIP + 2:
            tops = bottoms = max(tops, 1.15)
        long = np.where(st["top"], tops, bottoms) * st["splinter"] * st["thin"]
        shaft = at.arm < long
        tip = shaft & (at.arm > long - 0.10)
        ice += shaft * (0.70 + 0.25 * at.lane)
        hot += tip * 0.9
        squeezed = (at.arm > 1 - 0.42 * h.level) & st["front"] & ~shaft
        pink += squeezed * 0.95
        if not frozen:
            u = (at.up + st["fall"] * (0.8 + 0.5 * at.lane) + 5.3 * at.lane) % 1.0
            drip = st["tall"] & (u < 0.34) & ~shaft
            pink += drip * 0.75
            hot += (drip & (u < 0.08)) * 0.8
    # The cup: slush lapping round the foot of the cube, jumping with the kick
    lap = cup + 0.025 * np.sin(4 * at.x + 3 * at.z + 2 * st["fall"]) + 0.05 * ear.thump * drive
    full = inside((at.up - lap) * 2.6, 0.03) * st["bowl"] * (ice < 0.05)
    pink = np.maximum(pink, full * st["lump"] * (0.35 if waiting else 0.65 + 0.45 * ear.thump))

    pink *= 0.5 + 0.5 * drive if not waiting else 1.0
    rgb += slush * (pink * alive)[:, None]
    rgb += c["ice"] * (ice * alive)[:, None]
    rgb *= (1 - 0.8 * np.clip(hot, 0, 1))[:, None]
    rgb += c["frost"] * (np.clip(hot, 0, 1) * alive)[:, None]
    rgb *= s.light
