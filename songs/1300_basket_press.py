"""A basket press after harvest. The four posts are oak slats round a dark heap of grapes, and a lid
winds down them a quarter turn at a time, with the bar swinging round on the roof. Purple beads swell
in the gaps and run, and each note of the lead bursts one. In a breakdown the wine is swirled in a
tilted glass. The drop puts everybody's weight on the bar: the lid slams to the floor, and on each
kick juice jets sideways out of every slat until the floor ring stands full of rose. Then it's bottled.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Waiheke Wine Club", "artist": "Foreign Concept, Halogenix", "bpm": 174.0, "seconds": 321}
SWATCHES = {"oak": "#b0561a", "grape": "#5a14e0", "juice": "#ff1450", "rose": "#ff5f86", "foam": "#ffe2e8",
            "bottle": "#06904a"}
KNOBS = {"juice": Knob(1.0, 0.2, 1.5), "oak": Knob(0.8, 0.0, 1.4)}
PADS = {"press": Pad("fire", "juice")}


def lap(p, q):
    m = np.maximum(np.maximum(np.abs(p), np.abs(q)), 1e-3)
    a, b = p / m, q / m
    top, right, low = b >= np.abs(a), a >= np.abs(b), -b >= np.abs(a)
    return np.where(top, (a + 1) / 2, np.where(right, 1 + (1 - b) / 2, np.where(low, 2 + (1 - a) / 2, 3 + (b + 1) / 2)))


def setup(cube):
    x, y, z = cube.xyz.T
    heart = np.sort(np.abs(cube.xyz), axis=1)[:, 1] > 1.2
    ground, roof = np.flatnonzero(y < -0.95), np.flatnonzero(y > 0.95)
    wall = np.concatenate([cube.route(foot, foot ^ 2)[0] for foot in (1, 5, 4, 0)])
    post = np.repeat(np.arange(4), [len(cube.route(foot, foot ^ 2)[0]) for foot in (1, 5, 4, 0)])
    around = lap(x, z).astype(np.float32)
    return {
        "hero": Hero("lead", 300, 900), "score": Score(),
        "wall": wall, "post": post, "up": cube.xyz01[wall, 1].astype(np.float32), "slat": heart[wall],
        "ground": ground, "pool": around[ground], "rim": heart[ground],
        "spill": (0.5 - np.abs(around[ground] % 1 - 0.5)).astype(np.float32),  # edges from the nearest post
        "roof": roof, "sky": around[roof], "roof_spill": (0.5 - np.abs(around[roof] % 1 - 0.5)).astype(np.float32),
        "x": (x / 1.35).astype(np.float32), "z": (z / 1.35).astype(np.float32), "y01": cube.xyz01[:, 1].astype(np.float32),
        "heart": heart, "turns": 0, "count": 0, "bar": 0.0, "lid": 0.95, "fill": 0.0, "run": 0.0, "thunk": 0.0,
        "hit": 99.0, "stomp": 9.0, "swirl": 0.0, "burst": [], "note": 0, "glass": 0.0, "bottled": 0.0,
    }


def render(f, rgb):
    st, c, k, h = f.state, f.colour, f.knob, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = 0.35 + 0.65 * min(1.0, 3 * f.energy)

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    if f.discontinuity:
        st["burst"].clear()
        st.update(hit=99.0, fill=0.0, stomp=9.0)
    if s.drop or f.pad["press"].pressed:
        st.update(hit=0.0, stomp=0.0, fill=0.45, bottled=0.0)
    st["hit"] = min(99.0, st["hit"] + beats)
    st["stomp"] += beats
    if ear.kick and st["stomp"] > 0.9:
        st["stomp"] = 0.0
    big = 1.0 if st["hit"] < 24 else float(np.clip((s.storm - 0.6) / 0.25, 0, 1))
    if ear.beat:
        st["count"] += 1
        if st["count"] % (2 if ear.lift > 0.4 else 4) == 0:  # a quarter turn, faster as it gets near
            st["turns"] += 1
            st["thunk"] = 1.0
    st["thunk"] *= np.exp(-beats / 0.9)
    ease("bar", float(st["turns"]), 0.35)
    small = 1 - big
    resting = s.calm > 12 and s.togo > 32 and s.drops > 0
    ease("glass", float(resting), 3.0)
    glass = st["glass"] * small
    pressing = small * (1 - st["glass"])
    st["run"] += beats * (0.05 + 0.25 * st["thunk"] + 0.3 * big)

    wall, up, slat, post = st["wall"], st["up"], st["slat"], st["post"]
    ground, spill = st["ground"], st["spill"]
    scene = 0 if st["hit"] < 8 else ((0, 1, 2, 3) if s.drops < 2 else (0, 2, 3, 1))[s.scene % 4]
    stamping = big if scene in (0, 3) else 0.0

    # --- the press --------------------------------------------------------------
    if pressing > 0.02 or stamping > 0.02:
        if stamping:  # everybody on the bar: up it comes, and down on the kick
            t = st["stomp"]
            lid = 0.07 + 0.55 * np.clip((t - 0.45) / 1.3, 0, 1) ** 0.8
            lid = min(lid, max(0.07, 0.95 - 2.6 * st["hit"])) if st["hit"] < 1 else lid
            st["lid"] = lid
            much, weight = stamping, float(np.exp(-t / 0.7))
        else:
            turn = st["turns"] % 16
            ease("lid", 0.94 - 0.043 * turn, 0.3 if turn else 1.5)
            lid, much, weight = st["lid"], pressing * alive, st["thunk"]
        below = up < lid
        wood = slat & below & (up % 0.25 > 0.018)  # iron hoops cross the slats
        rgb[wall[wood]] += c["oak"] * ((0.30 + 0.25 * weight + 0.2 * stamping) * much * k["oak"])
        # beads in the gaps, pushed together as the lid comes down
        squeeze = (0.94 - lid) / 0.7
        cell = (up / max(lid, 0.05) * 7 + 0.25 * post + st["run"]) % 1
        bead = ~slat & below & (np.abs(cell - 0.5) < 0.13 + 0.22 * squeeze + 0.10 * weight)
        tone = c["grape"] + (c["juice"] - c["grape"]) * float(np.clip(0.9 * weight * squeeze + stamping * 0.5, 0, 1))
        rgb[wall[bead]] += tone * ((0.42 + 0.30 * ear.rumble + 0.3 * weight + 0.2 * stamping) * much * k["juice"])
        # the lid, hard and pale, and the screw's thread above it
        rgb[wall[np.abs(up - lid) < 0.032]] = (c["foam"] * 0.55 + c["oak"] * 0.45) * (min(1.0, 0.75 + 0.5 * weight) * much)
        thread = slat & (up > lid + 0.05) & ((up * 9 + 0.25 * post + st["bar"] * 0.25) % 1 < 0.16)
        rgb[wall[thread]] += c["oak"] * (0.5 * much * k["oak"])
        # the bar on the roof: two ends, a quarter turn at a time
        spin = st["bar"] + 0.5 if not stamping else 0.5 + st["count"]
        end = np.abs((st["sky"] - spin + 1) % 2 - 1) < 0.24
        rgb[st["roof"][end]] += (c["oak"] + (c["foam"] - c["oak"]) * 0.35 * weight) * ((0.6 + 0.4 * weight) * much)
        # what has run out so far lies on the floor by the posts
        if not stamping:
            wet = (spill < 0.42 * squeeze) & st["rim"]
            rgb[ground[wet]] += c["juice"] * ((0.40 + 0.35 * weight) * much * k["juice"])

    if stamping > 0.02:
        # jets: out of each post both ways, meeting in the middle of every edge
        t = st["stomp"]
        ease("fill", 1.0, 14.0)
        front, tail = 0.10 + 0.62 * t, 0.62 * t - 0.42
        jet = (spill < front) & (spill > tail)
        drops = (spill * 26 - 9 * t) % 1 < 0.86
        rgb[ground[jet & drops]] = c["juice"] * stamping
        rgb[ground[jet & (spill > front - 0.07)]] = c["foam"] * stamping
        # what can't get out of the bottom comes up through the gaps
        head = 0.10 + 0.62 * float(np.exp(-t / 0.8))
        rgb[wall[~slat & (up < head)]] = c["juice"] * (0.95 * stamping)
        rgb[wall[~slat & (np.abs(up - head) < 0.025)]] = c["foam"] * stamping
        pool = (st["rim"] | (st["fill"] > 0.7)) & (spill < 0.5 * st["fill"] + 0.02) & ~jet
        sway = 0.50 + 0.30 * np.sin(6.283 * (st["pool"][pool] * 2 - st["run"] * 1.5))
        rgb[ground[pool]] += c["rose"] * (sway * stamping * k["juice"])[:, None]
        if scene == 3 or s.drops > 1:  # it hits the roof as well
            spill2 = st["roof_spill"]
            high = (spill2 < front) & (spill2 > tail) & ((spill2 * 26 - 9 * t) % 1 < 0.6)
            rgb[st["roof"][high]] = c["rose"] * (0.95 * stamping)

    # --- the glass: a sheet of wine, tilted, going round ---------------------------
    wine = max(glass * alive, big if scene == 1 else 0.0)
    if wine > 0.02:
        st["swirl"] += beats * (0.03 + 0.095 * big)
        a = 6.283 * st["swirl"]
        tilt = 0.12 + 0.20 * big + 0.10 * ear.thump * big
        top = 0.42 + 0.10 * big + tilt * (st["x"] * np.cos(a) + st["z"] * np.sin(a))
        depth = top - st["y01"]
        crest = np.flatnonzero(np.abs(depth) < 0.028 + 0.022 * big)
        legs = np.flatnonzero(st["heart"] & (depth > 0.028) & (depth < 0.13 + 0.35 * big + 0.15 * ear.rumble))
        rgb[legs] += c["juice"] * ((0.32 + 0.5 * big) * wine * k["juice"])
        rgb[crest] = c["rose"] * wine + c["foam"] * (0.25 * wine * (big + h.level * small))

    # --- bottling: four green bottles, filled one after another --------------------
    if big > 0.02 and scene == 2:
        st["bottled"] = (st["bottled"] + beats / 4) % 5
        full = np.clip(st["bottled"] - post, 0, 1)
        shoulder = up < 0.74
        glassy = slat & (shoulder | (up > 0.84))
        rgb[wall[glassy]] += c["bottle"] * ((0.55 + 0.25 * ear.rumble) * big)
        inside = shoulder & (up < 0.74 * full) & (up > 0.03)
        rgb[wall[inside & ~slat]] = c["juice"] * (0.9 * big * k["juice"])
        rgb[wall[(np.abs(up - 0.74 * full) < 0.022) & (full > 0) & (full < 1)]] = c["foam"] * big
        j = int(st["bottled"])
        gone = st["bottled"] - j
        if j >= 1 and gone < 0.4:  # the cork goes, along the roof
            cork = np.abs((st["sky"] - (j - 1) - gone * 2.2 + 2) % 4 - 2) < 0.07
            rgb[st["roof"][cork]] = c["foam"] * big
        belt = (st["pool"] * 5 - st["run"] * 4) % 1 < 0.35
        rgb[ground[belt & st["rim"]]] += c["bottle"] * (0.5 * big)

    rgb *= s.light

    # --- the lead: every note bursts a grape -------------------------------------
    if h.note:
        st["note"] += 1
        n = st["note"]
        st["burst"] = st["burst"][-3:] + [[0.0, (0, 1, 3, 2)[n % 4], 0.12 + 0.62 * float(np.clip(h.pitch, 0, 1))]]
    for note in st["burst"]:
        note[0] += beats
        age = note[0]
        glow = float(np.exp(-age / 0.8)) * 1.3
        if glow < 0.05:
            continue
        off = np.abs(up - note[2] + 0.02 * age * age)
        size = 0.055 + 0.07 * (1 - np.exp(-age / 0.4))
        skin = (post == note[1]) & (off < size) & (off > size - 0.075)
        rgb[wall[skin]] = np.maximum(rgb[wall[skin]], (c["foam"] * 0.6 + c["rose"] * 0.4) * (glow * s.hero_light))
    st["burst"] = [n for n in st["burst"] if n[0] < 4]
    np.minimum(rgb, 1.0, out=rgb)
