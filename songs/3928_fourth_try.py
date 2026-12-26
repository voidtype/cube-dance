"""Three scorch marks and a fourth try. Three floor corners hold burnt rust rings, each with a crooked
stub of mast. At the front, a crane carries ivory sections along the roof beam and lowers them down a
post, one every four bars, until a thin rocket stands there. A slate tower leans away along the front and
thinks again. Every note of the lead is a plate of frost sliding off the hull and away over the floor.
Three times it is lit for a test, hops to the dull ring where an earlier one stopped, and sits down again.

The drop lights the lemon flame for real: fire spreads over the floor and the rocket climbs painfully
slowly, waking a rust ring at each height it passes, and leaves through the roof. Then it circles the
front as one ivory point on a lemon tail, dropping empty stages, and lands on one of the old scorch marks.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Project 4_v4", "artist": "", "bpm": 90.0, "seconds": 249}
SWATCHES = {"ivory": "#fff1d0", "lemon": "#ffe000", "rust": "#b52a00", "slate": "#4d7088", "frost": "#8fdcff"}
PART = 0.112                    # one section, as a share of the post
MARKS = (0.58, 0.71, 0.84)      # where the nose of each earlier try stopped
STACK, TEST = 64, 32            # beats to build it, and to lose their nerve


def bar(v, low, high, side=0.012):
    """1 between two values, with hard ends."""
    return np.clip((v - low) / side + 0.5, 0, 1) * np.clip((high - v) / side + 0.5, 0, 1)


def smooth(v):
    v = min(1.0, max(0.0, v))
    return v * v * (3 - 2 * v)


def setup(cube):
    g = Place(cube)
    sides = []
    for way in (1, -1):         # the pad at the front right, or at the front left
        x = g.x * way
        burnt, depth = np.zeros(cube.n, np.float32), 0.0
        for cx, cz, tall, glow in ((-1, 1, 0.30, 1.0), (-1, -1, 0.2, 0.5), (1, -1, 0.26, 0.5)):
            off = np.hypot(x - cx, g.z - cz)
            ring = bar(off, 0.34, 0.50) + bar(off, 0.66, 0.74)
            stub = (off < 0.3) * (g.up < tall + 0.22 * (x - cx) * -cx - 0.1 * np.abs(g.z - cz)) * (g.up > 0.05)
            burnt = np.maximum(burnt, glow * np.maximum(ring * (g.up < 0.15), 0.75 * stub))
        marks = np.flatnonzero(burnt > 0.01)
        sides.append({
            "x": x, "marks": marks, "burnt": burnt[marks].astype(np.float32),
            "pad": np.flatnonzero((x > 0.70) & (g.z > 0.70)),
            "far": np.flatnonzero((x < -0.70) & (g.z > 0.70)),
            "roof": np.flatnonzero((g.up > 0.85) & (g.z > 0.70)),
            "floor": np.flatnonzero((g.up < 0.15) & (g.z > 0.70)),
            "ground": np.flatnonzero(g.up < 0.15),
            "sky": np.flatnonzero(g.up > 0.85),
            "off": np.hypot(x - 1, g.z - 1),
        })
    front = np.flatnonzero(g.z > 0.70)
    posts = np.flatnonzero((np.abs(g.x) > 0.70) & (np.abs(g.z) > 0.70))
    return {"hero": Hero("lead", 330, 1200), "score": Score(), "at": g, "sides": sides, "side": 0,
            "posts": posts, "tall": g.up[posts], "nearer": np.where(g.z[posts] > 0, 1.0, 0.45),
            "front": front, "lap": np.arctan2(g.y[front], g.x[front]) / TAU % 1.0,
            "clock": 0.0, "air": -1.0, "plates": [], "stars": [], "seen": 0.0, "pump": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear = s.ear
    fast = s.span < 0.42        # a grid at double time still gets the slow count
    beats = f.dt / s.span / (2 if fast else 1)
    if f.discontinuity:
        st.update(clock=0.0, air=-1.0, plates=[], stars=[], side=0)
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    st["pump"] = 1.0 if ear.beat and (not fast or ear.beats % 2) else st["pump"] * np.exp(-beats / 0.45)
    pump = st["pump"] * s.drive
    if f.energy > 0.04:
        st["clock"] += beats
    if s.drop:
        st["air"], st["plates"] = 0.0, []
    elif st["air"] >= 0:
        st["air"] += beats
        if st["air"] >= 60 and st["air"] - beats < 60:
            st["side"] ^= 1     # it comes home to an old scorch mark
        if st["air"] >= 78:
            st["air"], st["clock"] = -1.0, float(STACK)
    air, here = st["air"], st["sides"][st["side"]]
    pad, roof, floor, far = here["pad"], here["roof"], here["floor"], here["far"]
    x, up = here["x"], g.up

    # --- what the rocket is doing ------------------------------------------------
    base, parts, flame, lean, glow = 0.0, 4, 0.0, 0.0, 0.0
    crane = None
    if air < 0:
        cycle, now = divmod(st["clock"], STACK + TEST)
        mark = MARKS[int(cycle) % 3]
        if now < STACK:
            parts, on = int(now // 16), now % 16
            crane = (min(1.0, on / 7), smooth((on - 7) / 7))
            lean = 0.12 * np.sin(TAU * now / 16)
        else:
            q = now - STACK     # lean away, think again, go; up to the mark, and down
            lean = 0.75 * smooth(q / 4) - 0.55 * smooth((q - 5) / 3) + 0.8 * smooth((q - 8) / 4) - smooth((q - 26) / 5)
            base = (mark - 4 * PART) * smooth((q - 11) / 8) * (1 - smooth((q - 20) / 6))
            flame = smooth((q - 9.5) / 1) * (1 - smooth((q - 25) / 1.5)) * 0.7
            glow = 0.45 * flame
            if q > 27:          # taken away again, section by section
                parts = max(0, 4 - int(q - 27))
    elif air < 24:
        base = 1.3 * (air / 24) ** 1.7
        flame, lean, glow = 1.0, min(1.75, 0.6 + 0.8 * air), np.exp(-1.6 * base)
    elif air < 60:
        parts = 0
    else:
        base = 1.05 * (1 - smooth((air - 60) / 14)) ** 1.3
        flame = 0.8 * (1 - smooth((air - 74) / 1.5))
        glow = flame * np.clip(1 - 2 * base, 0, 1)
    nose = base + parts * PART

    # --- the ground, and the ones that didn't make it -----------------------------
    ember = 0.38 + 0.42 * pump
    rgb[here["marks"]] += c["rust"] * (here["burnt"] * ember * alive)[:, None]
    posts = st["posts"]
    tall_at, dull = st["tall"], 0.0
    for i, height in enumerate(MARKS):
        passed = np.clip((nose - height) * 14, 0, 1) if air >= 0 and air < 60 else 0.0
        if 24 <= air < 60:
            passed = 1.0
        ring = bar(tall_at, height - 0.025, height + 0.025 + 0.03 * passed)
        near_it = np.exp(-abs(nose - height) * 14) if flame > 0 else 0.0
        dull = dull + ring * (0.36 + 0.60 * passed + 0.6 * near_it)
    rgb[posts] += c["rust"] * (dull * st["nearer"])[:, None]

    # --- the slate tower: a foot, a head that leans away, and two arms -------------
    if air < 6:
        gone = 1.0 if air < 0 else 1 - air / 6
        head = 0.60 - 1.05 * lean
        slate = c["slate"] * (0.95 * gone * alive)
        rgb[roof] += slate * bar(x[roof], head - 0.13, head + 0.13)[:, None]
        rgb[floor] += slate * (bar(x[floor], 0.42, 0.56) + bar(x[floor], 0.62, 0.70))[:, None]
        if parts:
            hold = np.clip(1 - 4 * abs(lean), 0, 1)
            rgb[pad] += slate * (hold * (bar(up[pad], 0.485, 0.515) + bar(up[pad], 0.90, 0.93)))[:, None]

    # --- fire on the floor ---------------------------------------------------------
    if glow > 0.02:
        ground, off = here["ground"], here["off"][here["ground"]]
        reach = min(3.0, 0.5 + 2.2 * air) if 0 <= air < 24 else 0.6
        roll = (off * 2.6 - 0.75 * st["clock"]) % 1.0
        cloud = (off < reach) * np.where(roll < 0.62, 1.0, 0.08) * glow * (0.7 + 0.4 * pump)
        hot = np.clip(1.15 - off / max(reach, 0.1), 0, 1)[:, None]
        rgb[ground] += (c["rust"] * (1 - hot) + c["lemon"] * hot) * cloud[:, None]
    if flame > 0.02:
        # What the flame lights on the other posts, at its own height
        there = st["posts"]
        dim = np.where(g.z[there] > 0, 0.6, 0.3) * (x[there] < 0)
        rgb[there] += c["lemon"] * (dim * flame * bar(up[there], base - 0.20, base - 0.02))[:, None]
    if 0 <= air < 9:            # the first blast stands up at every foot, and sinks again
        there = st["posts"]
        tall = (0.42 * min(1.0, 2.5 * air) + 0.06 * pump) * (1 - smooth((air - 2) / 7))
        lump = tall * (0.8 + 0.4 * g.lane[there]) * np.where(g.z[there] > 0, 1.0, 0.6)
        v = up[there]
        heat = np.clip(1.2 - v / max(tall, 0.05), 0, 1)[:, None]
        rgb[there] += (c["rust"] * (1 - heat) + c["lemon"] * heat) * ((v < lump) * (x[there] < 0) * 0.95)[:, None]

    # --- out through the roof --------------------------------------------------------
    if 14.5 < air < 24:
        sky, wide = here["sky"], (air - 14.5) * 0.42
        off = here["off"][sky]
        wave = bar(off, wide - 0.30, wide, 0.03) + 0.4 * bar(off, wide - 0.62, wide - 0.45, 0.03)
        rgb[sky] += c["frost"] * (wave * np.clip((24 - air) / 4, 0, 1) * 0.9)[:, None]

    rgb *= (1 - 0.25 * h.shine) * s.light
    lit = s.hero_light * alive

    # --- the crane, with the next section -----------------------------------------------
    white = c["ivory"] * ((0.78 + 0.35 * h.level) * lit)
    if crane is not None:
        along, down = crane
        if down <= 0:
            at = -1.0 + 1.9 * along
            rgb[roof] += white * bar(x[roof], at - 0.15, at + 0.15)[:, None]
        else:
            low = 1.0 - PART + (parts * PART - (1 - PART)) * down
            rgb[pad] += white * bar(up[pad], low + 0.012, low + PART)[:, None]
            rgb[pad] += c["slate"] * (0.5 * lit * (up[pad] > low + PART) * ((up[pad] * 22) % 1 < 0.35))[:, None]

    # --- the rocket --------------------------------------------------------------------
    if parts:
        v = up[pad] - base
        hull = bar(v, 0.0, parts * PART) * ((v / PART) % 1 > 0.10)
        rgb[pad] += white * hull[:, None]
    if flame > 0.02:
        long = (0.13 + 0.05 * min(air, 6) / 6 * (air >= 0) + 0.07 * pump) * (0.5 + 0.5 * flame)
        v = base - up[pad]
        ragged = long * (0.8 + 0.4 * g.grain[pad])
        jet = (v > -0.01) * (v < ragged)
        heart = np.clip(1 - v / (0.45 * long), 0, 1)[:, None]
        # On the pad the flame has no room below, so it burns round the foot
        rgb[pad] += (c["lemon"] + c["ivory"] * 0.5 * heart) * (jet * flame * 1.15 * lit)[:, None]
        foot = np.clip(1 - base / 0.12, 0, 1)
        rgb[floor] += c["lemon"] * (foot * flame * lit * bar(x[floor], 0.62 - 0.1 * pump, 1.1))[:, None]

    # --- round the world, dropping what it doesn't need ----------------------------------
    if 24 <= air < 60:
        front, turn = st["front"], (air - 24) / 8
        behind = (st["lap"] + turn - 0.125) % 1.0 if st["side"] else (0.125 + turn - st["lap"]) % 1.0
        tail = np.clip(1 - behind / 0.20, 0, 1)
        rgb[front] += c["lemon"] * (tail ** 1.4 * (0.75 + 0.35 * pump) * lit)[:, None]
        rgb[front] += c["ivory"] * (1.1 * lit * (behind < 0.035))[:, None]
        for lane, wait in ((far, 0.0), (pad, 4.0)):
            fall = ((air - 24 + wait) % 8) / 6
            low = 1 - 1.15 * fall ** 1.7
            rgb[lane] += c["slate"] * (0.9 * lit * bar(up[lane], low, low + PART))[:, None]

    # --- frost: one plate for every note ---------------------------------------------------
    if h.note:
        if 24 <= air < 60:
            st["stars"] = st["stars"][-6:] + [[0.0, float(f.cube.rng.random())]]
        else:
            top = max(nose, 0.25)
            st["plates"] = st["plates"][-6:] + [[0.0, min(1.0, base + (top - base) * (0.4 + 0.6 * h.pitch))]]
    high, skate = up[pad], x[floor]
    fall = slide = 0.0
    for one in st["plates"]:
        one[0] += beats
        fell = 0.10 * one[0] + 0.32 * one[0] ** 2
        shine = 1.1 * lit * np.clip(3.4 - one[0], 0, 1)
        left = one[1] - fell
        if left > 0:
            fall = np.maximum(fall, min(1.0, shine) * bar(high, left - 0.035, left + 0.02))
        else:                   # it lands and skates off along the front
            at = 0.9 + left * 0.9
            slide = np.maximum(slide, shine * bar(skate, at - 0.09, at + 0.09))
    if np.ndim(fall):
        rgb[pad] += (c["frost"] - rgb[pad]) * fall[:, None]
    if np.ndim(slide):
        rgb[floor] += c["frost"] * slide[:, None]
    st["plates"] = [p for p in st["plates"] if p[0] < 3.4]
    sparkle = 0.0
    for one in st["stars"]:
        one[0] += beats
        gap = np.abs((st["lap"] - one[1] + 0.5) % 1.0 - 0.5)
        sparkle = sparkle + (gap < 0.014) * np.exp(-one[0] / 0.7) * 1.1 * lit
    if np.ndim(sparkle):
        rgb[st["front"]] += c["frost"] * sparkle[:, None]
    st["stars"] = [p for p in st["stars"] if p[0] < 3]
