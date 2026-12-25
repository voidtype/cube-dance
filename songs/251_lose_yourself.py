"""One shot. The cube is a boxing ring with a red corner and a blue corner, and a tunnel leading to it.

The boxer is one short warm block bouncing on one post, alone in the dark, breathing fog. Four dots
come down the tunnel and clunk into a square of light. Every chug of the guitar is a punch: a glove
shoots out of the boxer's corner along an edge and snaps back, high notes to the head and low notes
to the body, and knocks a bead of sweat off round the corner. The first drop is one giant glove
landing on a corner in lamp white, then three more, each sinking to red. Then the ring lights slam
on, one square at a time, cooling like filaments. The second drop is both fighters landing at once: a
red ball and a blue one, white where they cut each other. After it come the charge, the swinging lamp,
the ropes, the referee's count and the clinch, and late in the fight every ring light is answered.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, box, cone, inside, turned

API = 1
SONG = {"title": "Lose Yourself", "artist": "Eminem", "bpm": 171.44, "seconds": 326}
SWATCHES = {"lamp": "#fff0d2", "filament": "#ff5a0a", "red": "#ff1408", "blue": "#1038ff",
            "breath": "#6fa0b8", "tunnel": "#8fd0a0"}
KNOBS = {"punch": Knob(1.0, 0, 1.4), "fog": Knob(1.0, 0, 1.5)}
PADS = {"bell": Pad("fire", "lamp")}
# Ring lights in the order they're thrown: overhead first, then sides that never sit next to it twice
SQUARES = [(1, 1), (2, 1), (0, -1), (1, -1), (0, 1), (2, -1)]
FACING = (3, 5, 4, 0, 2, 1)  # and the square across the ring from each
WALK = (0, 4, 5, 1)  # the four posts, going round (corner numbers with the up bit left out)
# What each eight bars holds: 0 ring lights, 1 charge, 2 ropes, 3 swinging lamp, 4 count, 5 clinch
FIRST = (0, 2, 4, 3)
REST = (1, 0, 3, 2, 4, 0, 5, 1, 3, 2, 0, 4, 5, 1, 0, 5)


def setup(cube):
    p = cube.xyz.astype(np.float32)
    side = float(np.abs(cube.corner_xyz).max())
    posts = [np.hypot(p[:, 0] - cube.corner_xyz[c][0], p[:, 2] - cube.corner_xyz[c][2]) < 0.2 for c in WALK]
    return {
        "hero": Hero("stab", 140, 700), "score": Score(), "at": Place(cube), "p": p, "side": side,
        "posts": posts, "square": [np.abs(p[:, a] - e * side) < 0.13 for a, e in SQUARES],
        "gloves": [], "hand": 0, "home": 0, "lights": [], "thrown": 0, "count": 0.0, "breath": 0.0,
        "bob": 0.0, "swing": 0.0, "wait": 9.0, "quiet": 0.0, "clash": 9.0, "last": 0.0, "bell": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h, p, side = st["hero"], st["p"], st["side"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["gloves"].clear(), st["lights"].clear()
        st.update(count=0.0, clash=9.0, wait=9.0, bell=0.0)
    alive = min(1.0, 4 * f.energy)
    before = st["count"]
    st["count"] = now = before + beats
    if ear.beat:  # stay with the beat that's heard
        st["count"] = now = now + 0.3 * (round(now) - now)
    if s.drop:
        st["count"], before, now = 0.0, -1.0, 0.0
        st["thrown"], st["home"] = 0, 2  # the corner nearest the crowd
        st["lights"].clear()
    tick = int(now // 2) > int(before // 2)  # the true pulse is every other beat
    storm = s.storm
    ring = storm > 0.45
    st["quiet"] += ((0.0 if ring else 1.0) - st["quiet"]) * (1 - np.exp(-beats / 2))
    st["bell"] = 1.0 if f.pad["bell"].pressed else st["bell"] * np.exp(-beats / 1.5)
    if tick and int(now) % 16 < 2 and not s.drop:
        st["home"] = (st["home"] + 1) % 4  # footwork: a new corner every 16
    # Round one is the lights alone. After it the rounds take turns.
    rounds = FIRST if s.drops < 2 else REST
    round_ = rounds[s.scene % len(rounds)] if ring else -1
    late = s.drops > 1 and s.scene > 7
    landing = s.since < 8  # the giant gloves have the first two bars of a drop to themselves
    if landing:
        round_ = -1

    # --- the tunnel: four dots come through the dark and clunk into a square ---------------
    if not ring:
        close = s.opened > 88 and s.drops == 0  # near the ring now: both fighters walk, twice as fast
        way = now / (4 if close else 8) % 1.0
        z = -side + 2 * side * min(1.0, way / 0.72)
        if way < 0.72:
            thin = np.abs(p[:, 2] - z) < 0.09
            rgb += c["red" if close else "tunnel"] * (0.65 * alive * (thin & ~st["square"][1]))[:, None]
            if close:
                rgb += c["blue"] * (0.8 * alive * (np.abs(p[:, 2] + z) < 0.09))[:, None]
        on = 1.0 if way >= 0.72 else 0.0
        if on:
            rgb += c["tunnel"] * (0.55 * alive * np.exp(-(way - 0.72) * 5) * st["square"][1])[:, None]
        # breath: a ball of fog leaves the boxer's mouth, swells, rises and thins
        st["breath"] = (st["breath"] + beats / 8) % 1.0
        b, corner = st["breath"], f.cube.corner_xyz[WALK[st["home"]]]
        mouth = np.array([corner[0], 0.15 + 0.9 * b, corner[2]]) * (1 - 0.25 * b, 1, 1 - 0.25 * b)
        cloud = inside(ball(turned(p, at=mouth), 0.15 + 1.25 * b**0.6), 0.02)
        wisps = np.sin(9 * p[:, 1] - 7 * b + 5 * p[:, 0]) > 0.1  # torn into strips
        rgb += c["breath"] * (cloud * wisps * (0.75 * f.knob["fog"] * alive * (1 - b) ** 1.4 * min(1, 10 * b)))[:, None]

    # --- the ring lights --------------------------------------------------------------------
    if round_ == 0 and tick:
        st["lights"] = st["lights"][-2:] + [[0.0, st["thrown"] % 6]]
        st["thrown"] += 1
    elif s.drive > 0.6 and s.opened > 48 and not ring and int(now // 8) > int(before // 8):
        st["lights"] = st["lights"][-1:] + [[0.0, st["thrown"] % 6]]
        st["thrown"] += 1
    for one in st["lights"]:
        one[0] += beats
        age = one[0]
        hot = np.exp(-age / 5) if age < 1.85 else 0.0
        cool = 0.28 * np.exp(-(age - 1.85) / 0.8) if age >= 1.85 else 0.0
        if hot + cool > 0.01:
            tone = c["lamp"] * (hot * (0.95 if ring else 0.55)) + c["filament"] * cool
            rgb[st["square"][one[1]]] += tone
            if late and hot > 0.01:  # the light across the ring answers, half a pulse behind
                rgb[st["square"][FACING[one[1]]]] += c["red" if one[1] % 2 else "blue"] * (0.8 * (age > 0.9))

    # --- the drop: a giant glove lands on a corner; from the second drop both fighters land at once ---
    if landing:
        n, age = int(s.since // 2), s.since % 2
        hold = 1.0 if n == 0 else 0.45
        size = 2.05 - 1.5 * max(0.0, (age - hold) / (2 - hold)) ** 1.5
        a = WALK[(st["home"] + (2 * n if s.drops < 2 else n)) % 4] | (0 if n % 2 else 2)
        red = ball(p - f.cube.corner_xyz[a].astype(np.float32), size)
        if s.drops < 2:
            core = red < (0 if age < hold else -9)
            rgb[red < 0] += c["red"]
            rgb[core] = c["lamp"]
            rgb[np.abs(red) < 0.07] = c["lamp"]  # a hard white rim as it sinks
            if n == 0 and age < 1.6:
                rgb[st["square"][0]] = c["lamp"]
        else:
            b = WALK[(st["home"] + n + 1) % 4] | (a & 2)
            blue = ball(p - f.cube.corner_xyz[b].astype(np.float32), size)
            rgb[red < 0] += c["red"]
            rgb[blue < 0] = c["blue"]
            rgb[(red < 0) & (blue < 0)] = c["lamp"]
            if n == 0 and age < hold:  # the first blow is white to within a hand of its edge
                rgb[np.minimum(red, blue) < -0.2] = c["lamp"]

    # --- the charge: red square and blue square meet in the middle ----------------------------
    if round_ == 1:
        beat8 = now % 8
        axis = 0 if now % 64 < 32 else 2
        # wind up, charge, collide on the fourth beat, thrown back to their own sides
        out = 1 - (beat8 / 4) ** 2.2 if beat8 < 4 else min(1.0, 1 - (1 - (beat8 - 4) / 2.5) ** 3 if beat8 < 6.5 else 1.0)
        if beat8 >= 4 and before % 8 < 4:
            st["clash"] = 0.0
        for way, name in ((-1, "red"), (1, "blue")):
            gap = way * p[:, axis] - (side * out)
            body = np.abs(gap) < 0.13
            tail = (gap > 0) & (gap < 0.75 * (1 - out) * (beat8 < 4))
            rgb += c[name] * (1.0 * body + 0.22 * tail)[:, None]
        st["clash"] += beats
        k = st["clash"]
        if k < 2:  # the hit: two hard edges fly out from the middle
            rgb += c["lamp"] * ((np.abs(np.abs(p[:, axis]) - 1.1 * k) < 0.10) * (1 - k / 2) ** 1.5)[:, None]

    # --- the ropes: three strung round the posts, bouncing when someone's thrown on them ----
    if round_ == 2:
        push = np.exp(-(now % 4) / 1.6) * np.sin(np.pi * (now % 4))
        for i, post in enumerate(st["posts"]):
            for j, y in enumerate((-0.7, 0.0, 0.7)):
                lift = y + 0.28 * push * (1 if i % 2 else -1)
                rope = post & (np.abs(p[:, 1] - lift) < 0.15)
                rgb[rope] += c[("red", "lamp", "blue")[j]] * 0.9
        # and someone runs them, corner to corner
        lap = now / 4 % 4
        a, b = WALK[int(lap)], WALK[(int(lap) + 1) % 4]
        for up, name in ((2, "red"), (0, "blue")):
            idx, along = f.cube.route(a | up, b | up) if name == "red" else f.cube.route(b | up, a | up)
            behind = lap % 1 - along
            rgb[idx] += c[name] * ((behind > 0) * (behind < 0.7))[:, None]
            rgb[idx[(behind > 0) & (behind < 0.09)]] = c["lamp"]

    # --- the lamp swinging over an empty ring ---------------------------------------------------
    if round_ == 3:
        angle = 0.75 * np.sin(np.pi * now / 8)
        q = turned(p, yaw=np.pi / 4 * (now // 32), roll=np.pi + angle, at=(0, 2.0, 0))
        lit = inside(cone(q, 0.42), 0.02)
        rgb += c["lamp"] * (0.8 * lit)[:, None]
        rgb += c["red"] * (0.75 * inside(np.abs(cone(q, 0.42) - 0.16) - 0.07, 0.02))[:, None]

    # --- the count: one edge a pulse, up to eight, then up off the floor -------------------------
    if round_ == 4:
        n = int(now // 2) % 8
        for j in range(8):
            if j > n:
                break
            mine = st["at"].edge == (j * 5) % 12
            rgb[mine] += c["lamp"] * 0.95 if j == n else c["red"] * 0.42

    # --- the clinch: a red ball and a blue box circle opposite ways, white where they're in each other
    if round_ == 5:
        turn = np.pi * now / 8
        red = ball(p - np.array([1.35 * np.cos(turn), 0.9 * np.sin(turn / 2), 1.35 * np.sin(turn)], np.float32), 1.15)
        there = (1.35 * np.cos(turn), 0.9 * np.cos(turn / 2), -1.35 * np.sin(turn))
        blue = box(turned(p, yaw=turn, at=there), 0.85, 0.85, 0.85)
        rgb[red < 0] += c["red"]
        rgb[blue < 0] = c["blue"]
        rgb[(red < 0) & (blue < 0)] = c["lamp"]

    # --- the red and the blue corner, small and always there once the fight's on ------------------
    if ring and not landing:
        pad = np.abs(p[:, 1]) < 0.18 + 0.12 * ear.thump
        for i, name in ((st["home"], "red"), ((st["home"] + 2) % 4, "blue")):
            if round_ not in (2, 5):
                rgb[st["posts"][i] & pad] = c[name] * (0.55 + 0.45 * ear.thump)
    rgb += c["lamp"] * (0.9 * st["bell"] * st["square"][0])[:, None]
    # The lights go out two beats before a drop. Only the boxer is left.
    rgb *= s.light * (1 if landing else 1 - 0.35 * h.shine) * (0.0 if s.togo < 2 else 1.0)

    # --- the boxer and his hands ------------------------------------------------------------------
    st["wait"] += beats
    home = WALK[st["home"]]
    if not ring or s.togo < 2:
        y = -0.25 + 0.13 * abs(np.sin(np.pi * now / 2))
        man = st["posts"][st["home"]] & (np.abs(p[:, 1] - y) < 0.30)
        rgb[man] = c["filament"] * 0.75 * alive * s.hero_light
    if h.note and st["wait"] > 0.45 and alive > 0.2:
        st["wait"] = 0.0
        st["hand"] ^= 1
        start = home | (2 if h.pitch > 0.42 else 0)
        st["gloves"] = st["gloves"][-3:] + [[0.0, start, start ^ (4 if st["hand"] else 1)]]
    for one in st["gloves"]:
        one[0] += beats
        age = one[0]
        if age > 1.5:
            continue
        reach = 0.86 * (min(1.0, (age + 0.08) / 0.22) if age < 0.45 else max(0.0, 1 - (age - 0.45) / 0.9) ** 1.5)
        idx, along = f.cube.route(one[1], one[2])
        glove = (np.abs(along - reach) < 0.085 * f.size)
        arm = (along < reach - 0.085)
        power = f.knob["punch"] * s.hero_light * (1 if age < 0.45 else 0.6)
        rgb[idx] *= (1 - 0.8 * (glove | arm))[:, None]
        rgb[idx] += (c["lamp"] * (1.3 * glove)[:, None] + c["red"] * (0.75 * arm)[:, None]) * power
        if ring and 0.22 < age < 1.3:  # sweat flies off the punch and on round the corner
            idx, along = f.cube.route(one[2], one[2] ^ (1 if one[1] ^ one[2] == 4 else 2))
            rgb[idx[np.abs(along - 0.9 * (1 - (1 - (age - 0.22) / 1.08) ** 2)) < 0.045]] = c["lamp"] * s.hero_light
    f.light("bell", c["lamp"], 0.2 + 0.8 * ear.thump)
