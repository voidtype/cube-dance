"""One candle between two mirrors. The real flame burns up a front post; its reflections step away behind it along
the side of the cube, each thinner, greener and dimmer, down to a scrap of green at the back.

Hero: each note makes the real flame jump, and the jump travels back from copy to copy, because light takes its time.
Intro: one flame, and every few notes uncover one more reflection. Breakdown: the flames gutter low, and a second row
glimmers in the opposite glass.
Drop: the glass bends. The whole front frame is flame, then the row shoots away from it and bows round the tunnel,
stretched tall by the bass and squashed flat without it. Every 16 beats the copies rush forward, swallow the real
flame and leave only the green one at the back. The second drop has a candle at each end, bending opposite
ways, and their greenest copies meet in the middle."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hall of Mirrors", "artist": "Culprate", "bpm": 140, "seconds": 302}
SWATCHES = {"honey": "#ff9a1f", "wick": "#ffe6a8", "moss": "#5fae2a", "deep": "#0a5a3c", "glass": "#a8ffd8"}
COPIES = 8


def setup(cube):
    p = Place(cube)
    # Once round the frame as you look down the tunnel: 0 is the right side, 2 the top, 4 the left, 6 the floor
    big = np.maximum(np.maximum(np.abs(p.x), np.abs(p.y)), 1e-3)
    x, y = p.x / big, p.y / big
    side = np.abs(x) >= np.abs(y)
    round_ = np.where(side, np.where(x > 0, y, 4 - y), np.where(y > 0, 2 - x, 6 + x)) % 8
    order = np.argsort(p.z, kind="stable")
    return {"hero": Hero("lead", 300, 900), "bass": Hero("bass", 45, 260), "score": Score(),
            "order": order, "z": p.z[order].astype(np.float32), "u": round_[order].astype(np.float32),
            "notes": [], "seen": 1.0, "count": 0, "swell": np.zeros(COPIES), "bend": 0.0, "glint": 9.0,
            "wild": 0.0, "low": 0.0}


def place(k):
    """How far down the tunnel the k-th reflection is. Steps shrink with distance."""
    return 1 - 2 * (1 - 0.74 ** k) / (1 - 0.74 ** (COPIES - 1))


def flame(st, out, z, deep, u, reach, tone, power, core):
    """One flame: a hard-sided band across the tunnel, bright at its root and coloured at the tips."""
    u, reach, power, core = float(u), float(reach), float(power), float(core)
    tone = np.asarray(tone, np.float32)
    a, b = np.searchsorted(st["z"], (z - deep, z + deep))
    if b <= a or power < 0.01 or reach < 0.02:
        return
    off = 4 - np.abs(np.abs(st["u"][a:b] - u) - 4)
    on = np.flatnonzero(off < reach)
    off = off[on]
    lit = np.minimum((reach - off) * 20, 1) * power
    hot = np.maximum(1 - off / (reach * 0.55 + 0.01), 0) * core * lit
    out[a + on] += np.outer(lit, tone) + np.outer(hot, st["wick"])


def render(f, rgb):
    st, c = f.state, f.colour
    h, b = st["hero"], st["bass"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    b.hear(f.audio, ear, f.dt, s.span)
    st["wick"] = c["wick"]
    if f.discontinuity:
        st["notes"].clear()
        st.update(seen=1.0, count=0, wild=0.0)
    if h.note:
        st["notes"] = st["notes"][-7:] + [0.0]
        st["count"] += 1
        st["seen"] = min(COPIES, st["seen"] + 0.34)
    st["notes"] = [n + beats for n in st["notes"] if n < 6]
    alive = min(1.0, 3 * f.energy)

    # The jump reaches each reflection a little later than the one before
    late = np.arange(COPIES) * 0.2
    jump = np.zeros(COPIES)
    for n in st["notes"]:
        age = n - late
        jump = np.maximum(jump, np.where(age >= 0, np.exp(-np.maximum(age, 0) / 0.45), 0))
    # So does the bass
    push = 1 - np.exp(-f.dt / (0.07 * s.span)) if f.dt else 0.0
    st["swell"][1:] += (st["swell"][:-1] - st["swell"][1:]) * push
    st["swell"][0] += (b.level - st["swell"][0]) * push
    swell = st["swell"]

    goal = 1.0 if s.storm > 0.33 and s.drops else 0.0
    st["wild"] = 1.0 if s.drop else st["wild"] + (goal - st["wild"]) * (1 - np.exp(-beats / 2))
    wild = st["wild"]
    st["low"] += ((1 - s.drive) * (s.calm > 4) - st["low"]) * (1 - np.exp(-beats / 3))
    st["bend"] += beats * (0.10 + 0.55 * wild)
    flick = 0.06 * np.sin(f.t * 11 + np.arange(COPIES) * 1.7) + 0.05 * np.sin(f.t * 17.3 + np.arange(COPIES))
    out = np.zeros_like(rgb)

    # At rest: a straight row of flames standing on the floor on one side
    calm = (1 - wild) * alive
    if calm > 0.01:
        rows = [(0.0, 1.0)]
        if st["low"] > 0.02:
            rows.append((4.0, 0.7 * st["low"]))  # the other mirror, in a breakdown
        for turn, much in rows:
            for k in range(int(np.ceil(st["seen"]))):
                shown = min(1.0, st["seen"] - k)
                tall = 0.45 + 0.35 * s.drive + 0.95 * jump[k] + flick[k]
                deep = 0.34 if k in (0, COPIES - 1) else 0.17 * 0.8 ** k + 0.02
                tone = c["honey"] + (c["moss"] - c["honey"]) * min(1.0, k / 4)
                tone = tone + (c["deep"] - tone) * max(0.0, (k - 4) / 3) * 0.6
                power = calm * much * shown * 0.86 ** k * (0.55 + 0.6 * jump[k]) * (1 - 0.25 * ear.thump * (k == 0))
                # its root is on the floor, so it grows upwards from there
                root = -1.25 if turn == 0 else 5.25
                middle = root + (1 if turn == 0 else -1) * tall
                flame(st, out, place(k), deep, middle % 8, tall, tone, power, 0.7 * jump[k] * 0.8 ** k)

    if wild > 0.01:
        loop = s.since % 16 if s.since < 900 else 8.0
        rush = max(np.clip((loop - 13) / 2, 0, 1) ** 2, 1 - np.clip(loop / 0.9, 0, 1) ** 0.6)
        gone = loop >= 15
        scene = s.scene % 3
        bow, wave = ((1.9, 0.5), (1.0, 1.1), (3.4, 0.35))[scene]
        # Two candles each keep a short row, and the rows meet in the middle of the tunnel
        ends, last, trim = ((1, -1), 4, 0.72) if s.drops % 2 == 0 else ((1,), COPIES - 1, 1.0)
        for end in ends:
            for k in range(last + 1):
                if gone and k < last:
                    continue
                turn = bow * np.sin(st["bend"] - wave * k) * (1 - rush)
                fat = swell[k]
                if scene == 1:  # flat glass: long low dashes, then a jump to tall
                    tall, wide = 0.55 + 2.1 * fat ** 2, 1.5 - 0.7 * fat
                else:
                    tall, wide = 0.5 + 1.5 * fat, 1.35 - 0.6 * fat
                tall *= trim
                deep = (0.34 if k in (0, COPIES - 1) else (0.17 * 0.8 ** k + 0.02) * wide)
                z = place(k)
                z = z + (1 - z) * rush
                if k == 0:
                    tall = tall + (4.05 - tall) * rush  # swallowed: the whole front frame burns
                elif rush > 0.9 and not gone:
                    continue  # already inside it
                tone = c["honey"] + (c["moss"] - c["honey"]) * min(1.0, k / 4)
                tone = tone + (c["deep"] - tone) * max(0.0, (k - 4) / 3) * 0.5
                power = wild * 0.9 ** k * (0.55 + 0.35 * fat + 0.4 * jump[k])
                if gone:
                    tall, power, tone = 1.2, 1.0, c["moss"]
                middle = turn if end == 1 else 4 - turn
                flame(st, out, z * end, deep, middle % 8, tall, tone, power, (0.35 * fat + 0.6 * jump[k]) * 0.75 ** k)
        # The snare is a glint sliding down the glass
        if ear.snap and st["glint"] > 1.5:
            st["glint"] = 0.0
        st["glint"] += beats * 1.6
        if st["glint"] < 1 and not gone:
            z = 1 - 2 * st["glint"]
            a, e = np.searchsorted(st["z"], (z - 0.035, z + 0.035))
            out[a:e] += c["glass"] * (0.5 * wild * (1 - st["glint"]))

    # The candle is the hero, so it goes last before a drop
    rgb[st["order"]] = out * float(0.35 * s.light + 0.65 * s.hero_light)
