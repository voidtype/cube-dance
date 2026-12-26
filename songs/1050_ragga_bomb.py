"""A bomb made by arithmetic. One gold triangle turns on the front of the cube, bigger than the frame, so only its three
points show. Then it grows a red triangle on every side, those grow bottle green ones, and those grow sparks:
spikes on spikes, one more generation each beat, always in the same small space. When the music holds its breath
so does the cube, black but for one spark. Then it goes off on the first bass note: a white, a red and a green
spiky ring tear out through every face, and more follow, one a kick, sucked back in on the snare. Every shout throws
one white-hot spike of its own. In the quiet part a single spark runs round the frame like a fuse.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Ragga Bomb ft. The Ragga Twins", "artist": "Skrillex", "bpm": 174, "seconds": 262}
SWATCHES = {"gold": "#ffb000", "red": "#ff1420", "bottle": "#00a04a", "hot": "#fff2c8", "ember": "#ff5a00"}
FINE = 1440


def snowflake(level):
    """How far a Koch snowflake reaches in every direction. 1 at its longest points."""
    p = np.exp(1j * (np.pi / 2 + TAU * np.arange(3) / 3))
    for _ in range(level):
        q = np.roll(p, -1)
        third = (q - p) / 3
        p = np.stack((p, p + third, p + third + third * np.exp(-1j * np.pi / 3), p + 2 * third), 1).ravel()
    q = np.roll(p, -1)
    rim = (p[:, None] + (q - p)[:, None] * np.linspace(0, 1, 400)).ravel()
    reach = np.zeros(FINE)
    np.maximum.at(reach, (np.angle(rim) / TAU * FINE).astype(int) % FINE, np.abs(rim))
    seen = np.flatnonzero(reach)
    return np.interp(np.arange(FINE), seen, reach[seen], period=FINE).astype(np.float32)


def setup(cube):
    g = Place(cube)
    front, back = g.z > 0.68, g.z < -0.68
    a = np.where(front, g.x, np.where(back, -g.x, -g.z * np.sign(g.x)))  # each face has its own drawing
    way = np.arctan2(g.y, a) / TAU % 1.0
    return {"hero": Hero("voice", 280, 1700), "score": Score(fade=False),
            "far": np.hypot(a, g.y).astype(np.float32), "way": (way * FINE).astype(np.int32),
            "way01": way.astype(np.float32), "front": front,
            "weight": np.where(front, 1.0, np.where(back, 0.18, 0.55)).astype(np.float32),
            "reach": [snowflake(k) for k in range(4)],
            "level": 0.0, "peak": 0.05, "gap": 9.0, "hush": 99.0, "hole": False, "big": False, "since": 99.0, "n": 0, "booms": 0, "count": 0,
            "turn": 0.0, "goal": 0.0, "kick": 0.0, "snap": 0.0, "bass": 0.0, "rings": [], "shouts": [],
            "fuse": 0.0, "live": 0.0, "slam": 0}


def add(rgb, amount, tone):
    lit = np.flatnonzero(amount)  # most lights are off
    rgb[lit] += amount[lit, None].astype(np.float32) * tone


def spark_at(st):
    off = np.abs((st["way01"] - st["fuse"] - 0.25 + 0.5) % 1.0 - 0.5)
    return np.clip(1.5 - off * 110, 0, 1)


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h, far, w = st["hero"], st["far"], st["weight"]
    s = st["score"].follow(f, h)
    ear, beats, dt = s.ear, f.dt / s.span, f.dt
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["rings"].clear(), st["shouts"].clear()
        st.update(level=0.0, peak=0.05, gap=9.0, hush=99.0, hole=False, big=False, since=99.0, booms=0, count=0, fuse=0.0)

    # --- has it gone off? The song goes nearly silent, then the bass comes back
    wave = a.wave
    now = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean())) if wave is not None and len(wave) else 0.6 * f.energy
    st["level"] += (now - st["level"]) * (1 - np.exp(-dt / 0.12))
    st["peak"] = max(st["level"], st["peak"] * np.exp(-dt / 300))
    weight = ear._loud / ear._full if ear._full > 1e-3 else 0.0
    lately = ear._slow / ear._full if ear._full > 1e-3 else 0.0
    st["since"] += beats
    st["hush"] += dt
    boom = False
    if weight < 0.35:
        if not st["hole"]:
            st.update(hole=True, gap=0.0, hush=99.0)
        st["gap"] += dt
        if st["hush"] > 90 and st["level"] < 0.3 * st["peak"] and st["gap"] < 3:
            st["hush"] = 0.0
    elif weight > 0.68:
        boom = st["hole"] and st["hush"] < 3 and 0.4 < st["gap"] < 3
        st["hole"] = False
        if boom:
            st.update(big=True, since=0.0, n=0, booms=st["booms"] + 1, hush=99.0)
    held = st["hole"] and st["hush"] < 3  # holding its breath
    if st["big"] and st["since"] > 24 and lately < 0.5:
        st["big"] = False
    elif st["booms"] and not st["big"] and lately > 0.85 and ear.beat:
        st.update(big=True, n=32)
    big = st["big"]
    beating = 0.0 if st["level"] < 0.30 * st["peak"] else 1.0
    st["live"] += (beating - st["live"]) * (1 - np.exp(-beats / (0.3 if beating else 2)))
    live = st["live"]
    if ear.beat:
        st["n"] += 1
        st["count"] += 1
        st["goal"] += (1 if st["n"] // 8 % 2 else -1) * (1 / 24 if big else 1 / 12)
    n = st["n"]
    st["kick"] = 1.0 if ear.kick or ear.beat else st["kick"] * np.exp(-beats / 0.4)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.4)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-beats / 0.12))
    st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-beats / 0.14)) + beats / 160
    if ear.snap:
        st["slam"] ^= 1

    def flake(level, turn):
        """Distance from the middle, in snowflakes of this generation."""
        return far / st["reach"][level][(st["way"] - int(turn * FINE)) % FINE]

    tones = (c["gold"], c["red"], c["bottle"], c["hot"])
    scene = n // 32 % 3 if big else -1
    if big:
        scene = (scene + st["booms"] - 1) % 3

    # --- it grows: every generation in its own colour, on top of the last
    if scene in (-1, 1):
        if big:
            top = 3
        elif live > 0.5:
            top = min(3, n % 4)
        else:
            top = 0
        size = 1.28 + 0.10 * st["bass"] + (0.30 * st["kick"] + 0.12 * (n % 4)) * live
        level_light = (0.38 + 0.26 * st["kick"]) if not big else (0.60 + 0.40 * st["kick"])
        done = np.zeros(len(far), bool)
        for k in range(top + 1):
            q = flake(k, st["turn"])
            here = q < size
            shown = here & ~done
            if k < top:  # the older ones are only outlines
                shown &= q > size - 0.30
            if big:
                shown &= far > 0.62  # and the frame stays dark between
            add(rgb, shown * w * level_light * alive * (1.0 if k else 0.85), tones[k])
            done |= here
        if big:  # another turns against it, and they cancel where they cross
            other = flake(1, 0.5 - 1.5 * st["turn"]) < 1.45 + 0.35 * st["snap"]
            both = other & done
            rgb[both] *= 0.06
            add(rgb, (other & ~done) * w * alive * (0.45 + 0.5 * st["bass"]), c["red"])

    # --- half time: one enormous triangle thrown over on every snare
    if scene == 2:
        flip = 0.5 * st["slam"]
        q = flake(0, flip)
        size = 1.55 + 0.35 * st["bass"]
        add(rgb, (q < size) * w * alive * (0.45 + 0.45 * st["kick"]), c["gold"] if st["slam"] else c["red"])
        add(rgb, (np.abs(q - size) < 0.10) * w * alive * (0.5 + 0.5 * st["snap"]), c["hot"])
        tip = flake(3, flip + st["turn"])
        add(rgb, ((q >= size + 0.1) & (tip < 1.75)) * w * alive * (0.3 + 0.5 * st["snap"]), c["bottle"])

    # --- it goes off: spiky rings, out on the kick and back in on the snare
    if boom:
        st["shouts"].clear()
        st["rings"] = [[0.0, 3, 1, 3, 0.0], [-0.55, 2, 1, 1, 0.0], [-1.1, 1, 1, 2, 0.0]]
        rgb[:] = 0
    elif st["since"] < 8:  # nothing gets in the way of the explosion, and it keeps coming: white, red, green
        rgb *= 0.10
        if ear.beat and st["since"] > 0.8:
            st["rings"] = st["rings"][-3:] + [[0.0, 3 - st["n"] % 3, 1, (3, 1, 2)[st["n"] % 3], st["n"] / 12]]
    elif scene == 0 and ear.beat:
        st["rings"] = st["rings"][-2:] + [[0.0, 2 if n % 2 else 1, 1, n % 3, n / 12]]
    elif scene == 0 and ear.snap:
        st["rings"] = st["rings"][-2:] + [[0.0, 3, -1, 2, n / 12]]
    if scene == 0 and st["since"] > 8:
        add(rgb, (flake(2, st["turn"]) < 1.12) * w * alive * (0.35 + 0.4 * st["bass"]), c["red"])
    blast = st["since"] < 8
    for ring in st["rings"]:
        ring[0] += beats
        if ring[0] < 0:
            continue
        gone = ring[0] / ((2.6 if blast else 1.6) if ring[2] > 0 else 1.0)
        size = 0.7 + 2.0 * gone if ring[2] > 0 else 2.4 - 1.7 * gone
        q = flake(ring[1], ring[4])
        band = np.abs(q - size) < (0.42 if blast else 0.30 if ring[2] > 0 else 0.13)
        rgb[band] *= 0.15
        add(rgb, band * w * alive * max(0.0, 1.1 - 0.7 * gone), tones[ring[3]])
    st["rings"] = [x for x in st["rings"] if x[0] < ((2.6 if blast else 1.6) if x[2] > 0 else 1.0)]

    # --- nothing but a fuse
    quiet = 1 - live
    st["fuse"] = (st["fuse"] + beats / 24) % 1.0 if quiet > 0.3 else 0.0
    if quiet > 0.05:
        behind = (st["fuse"] - st["way01"] + 0.25) % 1.0
        spark = np.clip(1.5 - np.minimum(behind, 1 - behind) * 70, 0, 1)
        add(rgb, (behind < 0.30) * (1 - behind / 0.30) ** 2 * w * quiet * alive * 0.8, c["ember"])
        add(rgb, spark * w * quiet * alive * (0.7 + 0.3 * st["snap"]), c["hot"])

    if held:  # black, and one spark left on the fuse
        rgb *= np.exp(-st["hush"] / 0.12)
        add(rgb, spark_at(st) * st["front"] * alive, c["hot"])
        return

    # --- the shouts, each one spike thrown from the middle of the front
    if h.note and alive > 0.2:
        st["shouts"] = st["shouts"][-2:] + [[0.0, float(f.cube.rng.integers(12)) / 12]]
    for shout in st["shouts"]:
        shout[0] += beats
        off = np.abs((st["way01"] - shout[1] + 0.5) % 1.0 - 0.5)
        wide = 0.055 * (1 - 0.35 * far) * (1 + 0.6 * h.level)
        spike = st["front"] & (off < np.maximum(wide, 0.018)) & (far < 0.6 + 6 * shout[0])
        edge = st["front"] & (off < 0.085)
        rgb[edge] *= 0.25
        add(rgb, spike * max(0.0, 1.15 - 0.8 * shout[0]) * alive, c["hot"])
    st["shouts"] = [x for x in st["shouts"] if x[0] < 1.0]
