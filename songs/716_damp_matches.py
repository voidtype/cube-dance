"""A book of damp matches. The four posts are matchsticks with dull red heads. One is struck at a time: it
spits sulphur yellow, shivers, gutters to a blue pip and leaves a grey curl creeping along the top rail while
the next one is struck across the gap. The voice is the white heart of the flame and every note spits up it.

At the drop one finally takes. Its flame climbs its post, leans across the front rail and lights the head on
the other side, and then the pair behind. From then on the wind owns all four: every two beats they're blown
flat along the top the other way, while the sticks burn down and the flames get longer. Snares rip along the
striking strip on the floor. The second time the wind goes round and round, a ring of fire; the third time
the tongues lunge at each other from both ends and meet in the middle.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Flicker - TCTS Remix", "artist": "Shivum Sharma/TCTS", "bpm": 174.56, "seconds": 331}
SWATCHES = {"heart": "#fff4cf", "sulphur": "#ffe000", "flame": "#ff8800", "tip": "#c42000", "blue": "#1f5cff",
            "smoke": "#8d97a8", "wood": "#c98f4e"}
# front left, front right, back right, back left
HEADS = ((-1.15, 1.15), (1.15, 1.15), (1.15, -1.15), (-1.15, -1.15))
TOP = 1.15


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T
    sticks = []
    for hx, hz in HEADS:
        by_x, by_z = np.abs(x - hx), np.abs(z - hz)
        post = (by_x < .42) & (by_z < .42)
        along_x, along_z = (by_z < .42) & ~post & (y > .8), (by_x < .42) & ~post & (y > .8)
        parts = []
        for mask, far in ((post, 0 * y), (along_x, by_x - .2), (along_z, by_z - .2)):
            idx = np.flatnonzero(mask)
            parts.append((idx, np.where(mask, np.where(post, y, TOP + far), 0)[idx].astype(np.float32)))
        # how far every light is from the middle of this post, for the light it throws
        throw = np.exp(-np.sqrt(by_x**2 + .6 * (y - .5)**2 + by_z**2) / 1.0).astype(np.float32)
        sticks.append((parts, throw))
    strip = np.flatnonzero((y < -.8) & (np.abs(z) > .85))
    floor = np.clip((-.75 - y) * 8, 0, 1)
    return {"hero": Hero("voice", 330, 800), "score": Score(), "at": Place(cube), "sticks": sticks,
            "strip": strip, "strip_x": x[strip] * np.where(z[strip] > 0, 1, -1), "floor": floor,
            "lit": np.full(4, 99.0), "alive": np.zeros(4), "length": np.zeros((4, 2)), "next": 0, "wait": 0.0,
            "clock": 0.0, "wind": 1.0, "gust": 0.0, "beat": 0, "rip": 9.0, "way": 1, "spits": [], "burn": 0.0,
            "big": False, "ramp": None, "pump": 0.0, "solo": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, warm = s.ear, f.dt / s.span, min(1.0, 3 * f.energy)
    if st["ramp"] is None:   # the colours of a flame from its blue foot to its red tip
        stops = [0, .05, .12, .30, .50, .78, 1.0]
        keys = np.array([c["blue"], c["blue"], c["heart"], c["heart"] * .95, c["sulphur"], c["flame"], c["tip"]])
        st["ramp"] = np.stack([np.interp(np.linspace(0, 1, 128), stops, keys[:, k]) for k in range(3)], 1).astype(np.float32)
    if f.discontinuity:
        st.update(lit=np.full(4, 99.0), alive=np.zeros(4), length=np.zeros((4, 2)), wait=0.0, spits=[], rip=9.0, big=False)
    st["clock"] += beats
    st["lit"] += beats
    st["rip"] += beats
    st["pump"] = 1.0 if ear.kick or ear.beat else st["pump"] * np.exp(-beats / .55)
    clock, lit, pump = st["clock"], st["lit"], st["pump"]
    big = s.storm > .4 and s.togo > 12 and s.drops > 0
    hold = float(np.clip((s.togo - .5) / 7, .12, 1)) if s.togo < 16 else 1.0   # before a drop it shrinks to a pip

    # --- striking -----------------------------------------------------------------------------
    if s.drop or big and not st["big"]:
        lit[:] = (0.0, -1.5, -2.6, -2.2) if s.drop else (0, -.5, -1, -.5)
        st["burn"], st["alive"][:] = 0.0, 0
        st["wind"], st["beat"] = 1.0, 0
    st["big"] = big
    if big:
        st["burn"] = st["burn"] + beats / 32
        if st["burn"] > 1:   # burnt down to the fingers: four new ones
            st["burn"], lit[:] = 0.0, (0, -.5, -1, -.5)
        alive = (lit > 0) * 1.0
        yh = .65 - 1.3 * st["burn"]
    else:
        st["wait"] -= beats
        busy = s.drive > .5 and warm > .4
        if st["wait"] <= 0 and warm > .1 and (h.note or ear.beat or ear.kick or st["wait"] < -2) and s.togo > 1:
            st["solo"] ^= 1
            lit[st["solo"]] = 0.0
            if busy:
                lit[st["solo"] + 2] = 0.0   # its twin, across the cube
            st["wait"], st["life"] = (3.9, 4.0) if busy else (7.9, 7.0)
            st["rip"], st["way"] = 0.0, -st["way"]
        life = st.get("life", 7.0)
        alive = np.clip((life - lit) / 1.2, 0, 1) * (lit >= 0)
        yh = .15 if busy else .45
    st["alive"] = alive
    shiver = np.sin(clock * 7.1 + np.arange(4) * 2) * .5 + np.sin(clock * 11.7 + np.arange(4)) * .5
    flare = np.exp(-np.maximum(lit, 0) / .5) * (lit >= 0)

    # --- the wind -----------------------------------------------------------------------------
    if ear.beat:
        st["beat"] += 1
        if st["beat"] % 2 == 0:
            st["wind"] = -st["wind"]
    st["gust"] += (st["wind"] - st["gust"]) * (1 - np.exp(-beats / .22))
    gust = st["gust"]
    want = np.zeros((4, 2))
    inward = np.array([1, -1, -1, 1])   # which way along x each head finds its neighbour
    if big:
        act = (s.drops - 1 + s.scene // 2) % 3
        if act == 0:      # blown flat, left to right and back
            blow = np.clip(inward * gust, -.35, 1)
            want[:, 0], want[:, 1] = blow * 2.0, np.clip(np.array([1, 1, -1, -1]) * gust, -.2, 1) * .5
        elif act == 1:    # round and round: each one licks the next
            to_x = np.array([1, 0, 1, 0])
            blow = to_x if gust > 0 else 1 - to_x
            want[:, 0], want[:, 1] = blow * abs(gust) * 2.1, (1 - blow) * abs(gust) * 2.1
        else:             # they lunge at each other on the kick
            want[:] = (.35 + 1.0 * pump) * np.array([1, .45])
        first = float(np.clip(1 - s.since / 5, 0, 1)) if s.drops else 0
        if first > 0:     # the one that takes leans all the way over
            want[0] = max(want[0, 0], 2.6 * min(1, .35 + s.since / .9)), max(want[0, 1], 2.4 * np.clip(s.since / 2.4, 0, 1))
        lee = np.clip(want.max(axis=1), 0, 1) if act < 2 else np.ones(4)   # in the lee they cower
        full = ((TOP - yh) * (.30 + .70 * lee) + .25 * pump + .18 * shiver)[:, None] + want
        full *= (np.clip(lit * 2.5, 0, 1))[:, None]
    else:
        size = (.75 + .65 * h.level + .5 * pump * s.drive + .15 * shiver + 1.0 * flare) * (1 + .75 * s.drive)
        full = (size * alive * hold)[:, None] * np.array([1.0, .75])
    st["length"] += (full - st["length"]) * (1 - np.exp(-beats / np.where(full > st["length"], .10, .30)))
    length = st["length"]

    # --- the light they throw on the rest of the book ----------------------------------------------
    power = np.clip(length[:, 0] / 1.6, 0, 1.2) * (.55 + .45 * pump)
    thrown = sum(t * p for (_, t), p in zip(st["sticks"], power))
    rgb += np.float32(np.clip(thrown - .42, 0, .5) * (.08 if big else .36) * warm)[:, None] * (c["flame"] * .7 + c["tip"] * .3)

    # The striking strip: an ember line for the kick, a rip of sparks for the snare
    if ear.snap and st["rip"] > .7 and s.drive > .4:
        st["rip"], st["way"] = 0.0, -st["way"]
    floor_hit = pump * s.drive * hold   # under whichever side is burning
    side = np.clip(.5 - st["at"].x * 5 * ((1 if gust > 0 else -1) if big else (1 if st["solo"] == 0 else -1)), 0, 1)
    side = np.maximum(side, np.exp(-s.since / 1.5))
    rgb += (st["floor"] * side * floor_hit * .75)[:, None] * c["tip"]
    if st["rip"] < 1.6:
        behind = st["rip"] / .55 * 2.8 - 1.4 - st["strip_x"] * st["way"]
        spark = (behind > 0) * np.exp(-np.maximum(behind, 0) / .8) * np.clip(1.6 - st["rip"], 0, 1)
        spark = spark * (.35 + .65 * (st["at"].grain[st["strip"]] > .35)) + 1.1 * (np.abs(behind - .07) < .1)
        rgb[st["strip"]] += (spark * warm * (.5 + .5 * hold))[:, None] * (c["sulphur"] * 1.1)

    # --- sticks, heads, flames and smoke -----------------------------------------------------
    if h.note:
        st["spits"] = st["spits"][-2:] + [0.0]
    st["spits"] = [a + beats for a in st["spits"] if a < 1.4]
    rgb *= s.light
    for i, (parts, _) in enumerate(st["sticks"]):
        idx, post_y = parts[0]
        below = post_y < yh
        rgb[idx] += (below * (.02 + (.03 if big else .24) * alive[i]) * warm * s.light)[:, None] * c["wood"]
        head = np.abs(post_y - yh) < .13
        rgb[idx] += (head * (.75 if lit[i] > 20 or lit[i] < 0 else .5) * warm * s.hero_light)[:, None] * c["tip"]
        for k, (idx, way) in enumerate(parts):
            up = way - yh
            long = float(length[i].max() if k == 0 else length[i, k - 1])
            if long > .08 and up.min() < long + .1:
                all_idx, all_up = idx, up
                near = (up > -.02) & (up < long + .1)
                idx, up = idx[near], up[near]
                ragged = up + .09 * np.sin(up * 9 - clock * 5 + i)
                u = ragged / long
                inside = u < 1
                lick = np.clip(.50 + (.62 + .3 * u) * np.sin(up * 7.5 - clock * 6.283 + i), .03, 1)
                heart = np.clip(1.35 - u * 1.2, 0, 1) * h.level * .35
                tone = st["ramp"][np.clip(u * 127, 0, 127).astype(int)]
                rgb[idx] += (inside * (lick * (.8 + .2 * pump) + heart) * warm * s.hero_light)[:, None] * tone
                for a in st["spits"]:   # each note spits up the flame and off the end of it
                    blob = np.clip(1.5 - np.abs(up - a * 2.6) / .11, 0, 1) * (1.4 - a) * (up > 0)
                    rgb[idx] += (blob * alive[i] * warm * s.hero_light)[:, None] * c["heart"]
                idx, up = all_idx, all_up
            since_out = float(lit[i]) - st.get("life", 7.0) + .8
            if not big and 0 < since_out < 7:   # a curl of grey
                front = since_out * .55
                back = np.clip(front - 1.7, 0, None)
                curl = (up > back) & (up < front) & (np.sin(up * 11 - clock * 2.2) > -.35)
                rgb[idx] += (curl * np.clip((7 - since_out) / 3, 0, 1) * .42 * warm * s.hero_light)[:, None] * c["smoke"]
    np.clip(rgb, 0, 1, out=rgb)
