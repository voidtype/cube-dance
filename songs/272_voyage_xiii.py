"""A small ship leaves a planet, stretches the stars into lines, and arrives somewhere odd.

Intro: the copper rim of a huge planet curves through the frame and sinks away; a lone white ship hops
between the thirteen marks of its chart, one hop for each bass note. Breakdown: engines off, only the
chart, and one slow ship. Drop: the jump. Four hard lines draw themselves along the direction of travel,
then tear into streaks whose length is the bass, white-blue at the nose and red-shifted at the tail,
while kicks send square gates back past the ship. Every eight bars the course swings to another axis,
and one leg is a slingshot round a dead star that bends the light. Then every other drop is
a landing: an acid green striped world sits in one corner, with a pink ring that cuts the frame at a
tilt and two moons going round it, and gravity keeps changing which corner is down. The landing after that has the colours the wrong way round.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin, turned

API = 1
SONG = {"title": "Voyage XIII", "artist": "", "bpm": 0, "seconds": 190}
SWATCHES = {"copper": "#ff6a1c", "hull": "#e8f6ff", "ion": "#2f7dff", "redshift": "#ff1e2c",
            "acid": "#8dff1a", "pink": "#ff2f9c", "deep": "#1a1466"}
COURSE = (2, 0, 2, 1, 0)  # which way we travel in each scene; scene 2 is the dead star


def setup(cube):
    at, rng = Place(cube), cube.rng
    p = np.asarray(cube.xyz, np.float32)
    n = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    # The edges that run along each axis: both of the other coordinates are out at the side
    ways = [np.minimum(np.abs(n[:, (a + 1) % 3]), np.abs(n[:, (a + 2) % 3])) > 0.72 for a in range(3)]
    side = [2 * (n[:, (a + 1) % 3] > 0) + (n[:, (a + 2) % 3] > 0) for a in range(3)]
    # Thirteen marks spread over the frame, each as far as it can be from the ones before
    marks = [int(rng.integers(cube.n))]
    gap = np.linalg.norm(p - p[marks[0]], axis=1)
    for _ in range(12):
        marks.append(int(gap.argmax()))
        gap = np.minimum(gap, np.linalg.norm(p - p[marks[-1]], axis=1))
    where = p[marks]
    # Fly to the nearest mark not yet visited, so the hops read as a course
    course, left = [0], set(range(1, 13))
    while left:
        nxt = min(left, key=lambda j: float(np.linalg.norm(where[j] - where[course[-1]])))
        course.append(nxt)
        left.discard(nxt)
    where = where[course]
    near = np.linalg.norm(p[:, None] - where[None], axis=2)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "p": p, "cols": [p[:, k].copy() for k in range(3)], "n": n, "ways": ways,
            "side": side, "marks": np.clip(1.5 - near / 0.10, 0, 1).astype(np.float32), "chart": where, "mark": 0, "ship": where[0].copy(),
            "trail": [], "climb": 0.0, "fly": 0.0, "gates": [], "long": 0.2, "turn": 0.0, "home": 0, "hop": 9.0}


def reach(cols, spot, r=0.0):
    """Metres from every light to a ball of this size, column by column because that's quicker."""
    x, y, z = (c - np.float32(v) for c, v in zip(cols, spot))
    return np.sqrt(x * x + y * y + z * z) - np.float32(r)


def render(f, rgb):
    m, c = f.state, f.colour
    h, p, n, cols = m["hero"], m["p"], m["n"], m["cols"]
    s = m["score"].follow(f, h)
    ear = s.ear
    beats = 0.0 if f.freeze else f.dt / s.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        m["trail"], m["gates"], m["climb"], m["hop"] = [], [], 0.0, 9.0
    storm, calm = s.storm, 1 - s.storm
    # Jumps and landings take turns: two jumps to get away, then every other drop is a landing
    arrived = s.drops >= 3 and s.drops % 2 == 1
    m["turn"] += way * beats
    m["long"] += (h.level - m["long"]) * (1 - np.exp(-beats / 0.12))
    if h.note:
        m["mark"] = (m["mark"] + way) % 13

    # --- leaving: the limb of the home planet, sinking below the frame -------------------
    m["climb"] = min(1.0, m["climb"] + beats / 110)
    if s.drops < 2 and calm > 0.02:
        sink = m["climb"]
        lean = 0.5 * np.sin(m["turn"] / 40)
        away = reach(cols, (2.0 * np.sin(lean), -2.6 - 1.7 * sink, 1.2 * np.cos(lean)), 3.4)
        rim = skin(away, 0.10 + 0.05 * ear.thump)
        crust = inside(away, 0.02) * np.clip(1 + away * 1.3, 0, 1) ** 2
        rgb += c["copper"] * ((1.0 * rim + 0.16 * crust) * calm * alive)[:, None]

    # --- the chart: thirteen marks, those already passed are brighter ----------------------
    if calm > 0.02:
        done = np.where(np.arange(13) <= m["mark"], 0.9, 0.22)
        rgb += c["ion"] * ((m["marks"] @ done.astype(np.float32)) * calm * alive)[:, None]

    # --- the voyage: light pulled into lines ------------------------------------------------
    # Between jumps one engine idles on a single edge, as strong as the bass
    push = max(storm, 0.75 * ear.rumble * alive)
    if push > 0.02 and (not arrived or storm < 0.3):
        leg = s.scene % 5
        a = COURSE[leg]
        heading = 1 if s.scene % 2 == 0 else -1
        u = (n[:, a] * heading + 1) / 2
        lane = m["side"][a]
        m["fly"] += way * beats * (0.35 + 0.55 * m["long"])
        launch = s.drops == 0 or storm < 0.4  # until the drop only one engine is lit, and nothing comes at us
        if s.since < 4 and not arrived:  # the jump: from points to whole lines, one after the other
            front = np.clip(s.since * 1.5 - 0.35 * lane, 0, 1.05)
            line = m["ways"][a] * (u < front) * (1.0 if s.since < 3 else 4 - s.since)
            nose = m["ways"][a] * (np.abs(u - front) < 0.05)
            rgb += c["ion"] * (1.2 * line)[:, None] + c["hull"] * (1.2 * nose)[:, None]
        else:
            if leg == 3:  # climbing: the lines wind round the frame as they go
                behind = (m["fly"] + 0.25 * lane - u * 0.8) % 1.0
            else:  # opposite edges together, the other pair half a length later
                behind = (m["fly"] + 0.5 * (lane % 3 == 0) - u * 0.7) % 1.0
            length = 0.10 + 0.62 * m["long"]
            streak = m["ways"][a] * (behind < length)
            if launch:
                streak = streak * (lane == s.scene % 4)
            old = np.clip(behind / length, 0, 1)[:, None]
            tint = c["hull"] * np.clip(1 - 5 * old, 0, 1) + c["ion"] * np.clip(1.1 - 1.5 * old, 0, 1) \
                + c["redshift"] * np.clip(2.0 * old - 0.7, 0, 1)
            if leg == 2:  # the dead star swallows what comes too close, and wears a bent ring
                hole = np.array([1.3 * np.sin(m["turn"] / 5), 0.9 * np.cos(m["turn"] / 7), 1.3 * np.cos(m["turn"] / 5)])
                gap = reach(cols, hole, 0.75 + 0.2 * m["long"])
                streak = streak * (gap > 0.12)
                rgb += c["copper"] * (skin(gap, 0.11) * storm * (0.6 + 0.6 * m["long"]))[:, None]
            rgb += tint * (streak * push * (0.8 + 0.7 * m["long"]))[:, None]
        # Gates: a square across our path, thrown back by a kick
        if ear.kick and s.since > 3 and not launch and (not m["gates"] or m["gates"][-1] > 0.45):
            m["gates"] = m["gates"][-1:] + [0.0]
        m["gates"] = [g + beats / 1.6 for g in m["gates"] if g < 1.05]
        for g in m["gates"]:
            gate = (np.abs(1 - g - u) < 0.06) * (1 - 0.5 * g)
            rgb += c["deep"] * (gate * storm * 2.0)[:, None] + c["ion"] * (gate * storm * 0.9)[:, None]

    # --- somewhere odd ---------------------------------------------------------------------
    if arrived:
        if s.drop or ear.beat and ear.beats % 16 == 0 and storm > 0.3:
            m["home"] = (m["home"] + 7 if ear.beats % 32 else m["home"] ^ 5) % 8
            m["hop"] = 0.0
        m["hop"] += beats
        grow = 1 - np.exp(-m["hop"] * 2.5)
        here = np.asarray(f.cube.corner_xyz[m["home"]], np.float32)
        size = (0.6 + 0.6 * m["long"] * storm + 0.35 * storm) * grow
        far = reach(cols, here)
        world = far - size
        land, halo = (c["acid"], c["pink"]) if s.drops % 4 == 3 else (c["pink"], c["acid"])
        # Stripes that slide the wrong way round
        stripe = ((far * 3.2 + m["turn"] * 0.25) % 1.0) < 0.62
        lit = inside(world, 0.015) * (0.10 + 0.75 * stripe)
        rgb += land * (lit * alive * (0.25 + 0.75 * storm))[:, None]
        rgb += c["hull"] * (skin(world, 0.05) * storm * 0.8)[:, None]
        # Its ring: a tilted sheet, hidden where the world is in front of it
        q = turned(p, m["turn"] / 9, 0.75 + 0.35 * np.sin(m["turn"] / 16), 0.0)
        ring = np.abs(q[:, 1]) < 0.07 + 0.09 * ear.thump * storm
        rgb += halo * (ring * (world > 0.05) * alive * (0.35 + 0.75 * storm))[:, None]
        if s.scene % 2 == 1 and storm > 0.3:  # a second ring crosses the first
            q2 = turned(p, -m["turn"] / 7, -0.9, 0.4)
            rgb += halo * ((np.abs(q2[:, 1]) < 0.06) * (world > 0.05) * storm * 0.8)[:, None]
        for k in range(2):  # moons, one each way, squared off so they ride the frame
            v = (m["turn"] / (8 + 4 * k)) * (1 - 2 * k) * 2 * np.pi / 2 + k * 2
            o = np.array([np.cos(v), 0.75 * np.sin(v * 0.5 + k), np.sin(v)])
            o = o / np.sort(np.abs(o))[1] * 1.25
            o = np.clip(o, -1.25, 1.25).astype(np.float32)
            rgb += c["hull"] * (inside(reach(cols, o, 0.26)) * alive * (0.5 + 0.4 * storm))[:, None]

    rgb *= s.light

    # --- the ship: hops to the next mark on every note, with a thin burning wake --------------
    goal = m["chart"][m["mark"]]
    m["ship"] = m["ship"] + (goal - m["ship"]) * (1 - np.exp(-beats / 0.10))
    if beats > 0:
        m["trail"] = m["trail"][-13:] + [m["ship"].copy()]
    show = (1 - 0.85 * storm) * s.hero_light * alive
    if show > 0.02 and m["trail"]:
        size = 0.26 + 0.16 * h.level
        wake = np.zeros(len(p), np.float32)
        for i, spot in enumerate(m["trail"][:-1:3]):
            wake = np.maximum(wake, inside(reach(cols, spot, 0.12)) * (i + 1) / 6)
        body = inside(reach(cols, m["ship"], size))
        rgb *= (1 - body * show)[:, None]
        rgb += c["redshift"] * (wake * show)[:, None] + c["hull"] * (body * show * (0.8 + 0.4 * h.level))[:, None]
