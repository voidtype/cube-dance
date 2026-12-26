"""A wind gauge on a mast in a gale. Three storm-orange cups whirl round the cube on a tilted track that
sweeps the front rail. Left alone they lull and nearly stop, and every time a gust catches them. With the
drums their tails stretch until they almost meet. The drop spins them into one solid hoop, flat on the
ground, that climbs the mast and shakes the posts to pieces, then rears up and rocks front to back.
Later a second hoop crosses it the other way. Snares are gusts: cold streaks torn along the front rails."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score, turned

API = 1
SONG = {"title": "Never Stop (S.P.Y Remix)", "artist": "DC Breaks", "bpm": 174, "seconds": 262}
SWATCHES = {"cup": "#ff5a00", "rim": "#ffa032", "mast": "#3340a8", "gust": "#b8ecff"}


def setup(cube):
    at = Place(cube)
    xyz = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    posts = np.flatnonzero(at.post)
    rails = np.flatnonzero((at.z > 0.7) & ~at.post)
    return {"hero": Hero("bass"), "score": Score(), "xyz": xyz, "posts": posts, "rails": rails,
            "bit": (np.floor((at.y[posts] + 1) * 5).astype(int) + 11 * at.quarter[posts]),
            "near": np.where(at.z[posts] > 0, 1.0, 0.6).astype(np.float32),
            "rx": at.x[rails], "rtop": at.y[rails] > 0, "dice": cube.rng.random((64, 60)).astype(np.float32),
            "slow": 0.0, "full": 0.2, "hits": 0.0, "low": 0.0, "since": 999.0, "launch": 0,
            "turn": 0.0, "spin": 0.1, "gust": 0.0, "blow": 9.0, "blown": 0, "kicks": 0, "tilt": 0.7, "yaw": 0.0, "storm": 0.0}


def weight(st, f):
    """How much of the song's full low end is there now, 0 to 1. Not levelled, so a verse reads lower."""
    wave = f.audio.wave
    now = 0.0
    if wave is not None and len(wave) >= 32:
        total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
        now = float(np.sqrt(np.square((total[12:] - total[:-12]) / 12).mean()))
    st["slow"] += (now - st["slow"]) * (1 - np.exp(-f.dt / 0.35))
    st["full"] = max(st["slow"], st["full"] * np.exp(-f.dt / 400), 0.2)
    return st["slow"] / st["full"]


def over(rgb, amount, tint, which=None):
    k = np.flatnonzero(amount > 0.01)
    a = np.clip(amount[k], 0, 1)[:, None]
    k = k if which is None else which[k]
    rgb[k] = rgb[k] * (1 - a) + a * tint


def hoop(rgb, f, yaw, tilt, height, turn, tail, half, power):
    """Three cups on a track, each dragging a tail. With a tail of 1 they join up."""
    p = turned(f.state["xyz"], yaw, tilt, 0.0, (0.0, height, 0.0))
    off = np.abs(p[:, 1])
    k = np.flatnonzero(off < half + 0.16)
    behind = (turn + np.arctan2(p[k, 2], p[k, 0]) / TAU) * 3 % 1.0
    track = np.clip((half - off[k]) * 30, 0, 1)
    lit = np.clip((tail - behind) * 12, 0, 1) * (1 - (0.75 - 0.35 * tail) * behind / max(tail, 0.05))
    over(rgb, track * lit * power, f.colour["cup"], k)
    head = np.clip((0.09 - np.abs(behind - 0.09)) * 30, 0, 1) * np.clip((half + 0.14 - off[k]) * 30, 0, 1)
    over(rgb, head * power, f.colour["rim"], k)


def render(f, rgb):
    st = f.state
    s = st["score"].follow(f, st["hero"])
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(since=999.0, low=0.0, hits=0.0, gust=0.0, blow=9.0, slow=0.0, storm=0.0)
    w = weight(st, f)
    big = float(np.clip((w - 0.55) / 0.25, 0, 1))
    st["hits"] = st["hits"] * np.exp(-beats / 4) + ear.snap + 0.5 * ear.kick
    busy = max(big, 0.65 * float(np.clip(st["hits"] / 2.2 - 0.25, 0, 1)))

    # The drop: the weight slams back on a kick after a stretch without it
    st["since"] = min(999.0, st["since"] + beats)
    if (s.drop or ear.kick and w > 0.72 and st["low"] > 3) and st["since"] > 16:
        st["since"], st["low"], st["launch"] = 0.0, 0.0, st["launch"] + 1
    st["low"] = st["low"] + beats if w < 0.55 else st["low"] * np.exp(-beats / 6)
    since = st["since"]
    goal = big if st["launch"] else 0.0
    st["storm"] += (goal - st["storm"]) * (1 - np.exp(-beats / (0.3 if goal > st["storm"] else 5.0)))
    storm = st["storm"]
    scene = int(min(since, 998) // 32) + st["launch"]

    # Wind: a lull that nearly dies, then a gust
    if ear.snap or st["hero"].note and busy < 0.3:
        if st["blow"] > 0.9:
            st["blow"], st["blown"] = 0.0, st["blown"] + 1
            st["gust"] = 1.0
    st["blow"] += beats
    st["gust"] *= np.exp(-beats / 1.5)
    goal = 0.015 + 0.10 * st["gust"] + 0.09 * busy + 0.06 * storm
    st["spin"] += (goal - st["spin"]) * (1 - np.exp(-beats / 0.6))
    st["turn"] = (st["turn"] + st["spin"] * beats) % 1000.0
    st["kicks"] += ear.kick

    # The mast: the posts, broken into blocks that jump on every kick
    if busy > 0.05:
        up = st["dice"][st["kicks"] % 64][st["bit"] % 60] < 0.34 + 0.22 * storm
        over(rgb, up * st["near"] * busy * (0.35 + 0.65 * ear.thump), f.colour["mast"], st["posts"])
    # Gusts: a hard streak torn across the front, top then bottom
    if st["blow"] < 2.2:
        head = -1.3 + 2.2 * st["blow"]
        back = head - st["rx"]
        streak = np.clip((back > 0) * (1 - back / 1.1), 0, 1) * (st["rtop"] == (st["blown"] % 2 == 0))
        over(rgb, streak * (0.35 + 0.55 * busy), f.colour["gust"], st["rails"])

    # The gauge itself
    lean = 0.74 if scene % 2 else -0.74                       # front end up, or front end down
    rock = 0.14 * np.sin(st["turn"] * TAU * 0.5)
    climb = since < 10 and storm > 0.2
    height = -0.92 + 1.84 * np.clip((since - 1) / 7, 0, 1) if climb else 0.0
    st["tilt"] += ((0.0 if climb else lean + rock) - st["tilt"]) * (1 - np.exp(-beats / (0.12 if climb else 1.5)))
    st["yaw"] = 0.5 * np.sin(st["turn"] * TAU * 0.21)
    tail = 0.42 + 0.38 * busy + 0.2 * storm
    half = 0.15 + 0.07 * busy + 0.07 * storm * ear.thump
    power = 0.6 + 0.4 * max(busy, st["gust"])
    if climb:
        hoop(rgb, f, 0.0, st["tilt"], height, st["turn"], 1.0, 0.24, 1.0)
        hoop(rgb, f, 0.0, 0.0, -0.92, -st["turn"], 1.0, 0.24, 0.9)     # the one it left on the ground
        y = st["xyz"][st["posts"], 1]                          # and the mast it has climbed, still glowing
        wake = np.clip((height - y) * 20, 0, 1) * np.clip(1 - (height - y) / 1.6, 0.15, 1) * st["near"]
        over(rgb, wake * (0.35 + 0.65 * ear.thump), f.colour["cup"], st["posts"])
    else:
        if storm > 0.4 and scene % 3 == 0:                     # two gauges crossing
            hoop(rgb, f, -st["yaw"], -st["tilt"], 0.0, -st["turn"], tail * 0.6, half * 0.8, storm)
        hoop(rgb, f, st["yaw"], st["tilt"], 0.0, st["turn"], tail, half, power)
