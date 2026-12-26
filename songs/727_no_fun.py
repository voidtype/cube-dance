"""The dropped ice cream. One mint scoop slides off its cone in slow, sulky steps, down a single grey edge,
while a flat white tube buzzes overhead: the synth, a bright block that jumps along it with every note.

The drop is the splat: pistachio bursts out over the floor with a ragged edge and a crown of tongues up the
posts. Then another scoop falls down another post, cold pink this time, and another, each one covering what was
there. Later they fall in pairs, the sticky floor stretches up in strings and snaps back, and gravity gives up
so the mess is on the ceiling. A breakdown leaves a thin film and one more scoop having no fun at all.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "No Fun", "artist": "The Presets", "bpm": 125, "seconds": 347}
SWATCHES = {"mint": "#6dff9c", "pink": "#ff4f9a", "vanilla": "#fff0c4", "waffle": "#b8621a", "grey": "#59616b",
            "tube": "#f2f8ff"}
POSTS = np.array([(1, 1), (-1, -1), (1, -1), (-1, 1)], np.float32)  # x and z, each one across from the last or beside it


def setup(cube):
    g = Place(cube)
    flat = [np.hypot(g.x - x, g.z - z).astype(np.float32) for x, z in POSTS]
    # A ragged edge: coarse lumps, the same along the parallel strips
    lumps = []
    for k, (x, z) in enumerate(POSTS):
        a = np.arctan2(g.z - 1.3 * z, g.x - 1.3 * x)
        lumps.append((0.80 + 0.16 * np.sin(9 * a + k) + 0.14 * np.sin(23 * a + 2 * k) + 0.10 * (g.lane - 0.5)).astype(np.float32))
    side = np.select([g.z > 0.8, g.x > 0.8, g.z < -0.8], [0, 1, 2], 3)
    along = np.where(side % 2 == 0, g.x, g.z)
    rail = ~g.post & (np.abs(along) < 0.82)
    return {"hero": Hero("lead", 300, 1000), "score": Score(), "at": g, "flat": flat, "lumps": lumps,
            "side": side, "along": along, "rail": rail,
            "mess": np.zeros(cube.n, np.float32), "tint": np.zeros(cube.n, int),
            "splats": [], "falls": [], "count": 0, "slide": 0.0, "slid": 0.0, "cone": 0, "tube": 0, "up": 0.0,
            "thin": 9.0, "rage": False}


def splat(st, post, tint, size, start=0.0):
    st["splats"] = st["splats"][-3:] + [[start, post, tint, size]]


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, min(f.dt / s.span, 0.25)
    alive = min(1.0, 3 * f.energy)
    flavours = np.array([c["mint"], c["pink"], c["vanilla"]])
    if f.discontinuity:
        st["mess"][:] = 0
        st["splats"], st["falls"], st["rage"] = [], [], False
        st["slide"] = st["slid"] = st["up"] = 0.0

    # A fill inside the chorus isn't the end of it
    st["thin"] = 0.0 if s.storm > 0.68 else st["thin"] + beats
    raging = st["rage"] = s.storm > 0.7 or st["rage"] and st["thin"] < 6
    scene = (s.scene + (0, 0, 1, 3)[min(s.drops, 3)]) % 4 if raging else -1
    if s.since < 15 and s.drops < 3:
        scene = 0
    st["up"] = float(scene == 3)  # which way is down
    high = 1 - g.y if st["up"] else g.y + 1

    # --- what falls, and when
    if s.drop:
        st["falls"] = []
        splat(st, st["cone"], 0 if s.drops % 2 else 1, 4.0, 0.25)
        st["slide"] = st["slid"] = 0.0
        st["count"] = 0
    if ear.beat and raging and s.since > 2.5:
        st["count"] += 1
        if st["count"] % 4 == 3 and scene != 2:
            st["cone"] = (st["cone"] + 1) % 4
            turn = st["count"] // 4
            st["falls"].append([0.0, st["cone"], 2 if turn % 4 == 3 else (turn + 1) % 2])
            if scene == 1:  # and its twin, across the cube
                st["falls"].append([0.0, st["cone"] ^ 1, turn % 2])
    elif ear.beat and not raging and ear.beats % 2 == 0:
        st["slide"] += 0.10  # another sulky inch
    for one in st["falls"]:
        one[0] += beats
        if one[0] >= 1:
            splat(st, one[1], one[2], 2.3 if scene != 1 else 1.7)
    st["falls"] = [one for one in st["falls"] if one[0] < 1]

    # --- the mess on the floor
    mess = st["mess"]
    mess *= np.exp(-beats / (16.0 if raging else 14.0))
    crown = np.zeros(g.n, np.float32)
    for one in st["splats"]:
        one[0] += beats
        age, post, tint, size = one
        reach = size * (1 - np.exp(-age / 0.45))
        if age < 3:
            wet = st["flat"][post] + 2.4 * high < reach * st["lumps"][post]
            mess[wet] = np.maximum(mess[wet], np.exp(-age / 7) * min(1.0, 0.55 + size / 5))
            st["tint"][wet] = tint
            # tongues thrown up the posts, falling back
            hop = max(0.0, 4 * (age / 2.2) * (1 - age / 2.2)) * 0.5 * min(size, 3.1)
            tongue = high < hop * (0.35 + 0.85 * g.lane) * np.clip(1.25 - st["flat"][post] / (size + 0.2), 0, 1)
            crown = np.maximum(crown, tongue * (1.0 - 0.25 * age))
            st["tint"][tongue & g.post] = tint
    st["splats"] = [one for one in st["splats"] if one[0] < 3]
    paint = flavours[st["tint"]].astype(np.float32)
    film = np.where(mess > 0.06, 0.10 + 0.75 * mess, 0) * (1 + 0.25 * ear.thump * raging)
    quiet = 1.0 if raging else 0.35
    rgb += paint * (np.maximum(film * quiet, crown) * alive)[:, None]

    if scene == 2:  # sticky strings: pulled up for three beats, then they snap
        k = (st["count"] + min(a_beat(f), 0.999)) % 4
        pull = 1.75 * min(1.0, k / 3) ** 0.8 if k < 3 else 1.75 * max(0.0, 1 - (k - 3) * 5)
        reach = pull * (0.45 + 0.65 * g.lane)
        strand = g.post & (high < reach)
        thin = np.clip(1.0 - 0.55 * high / (reach + 0.1), 0.3, 1)
        side = (g.quarter % 2 + st["count"] // 4) % 2
        rgb += flavours[side].astype(np.float32) * (strand * thin * 0.95)[:, None]
        floor = (high < 0.12) & (mess < 0.25)
        rgb += flavours[(st["side"] + st["count"] // 4) % 2].astype(np.float32) * (floor * 0.35)[:, None]
        rgb += c["vanilla"] * (g.post * (np.abs(high - reach) < 0.05) * (pull > 0.1) * 0.9)[:, None]

    # --- scoops on their way down
    for age, post, tint in st["falls"]:
        there = 2 - 2 * age**1.7
        ball = np.hypot(st["flat"][post], high - there) < 0.30
        tail = (st["flat"][post] < 0.3) & (high > there) & (high < there + 0.9 * age)
        rgb += flavours[tint].astype(np.float32) * (ball * 1.2 + tail * 0.35)[:, None]

    # --- outside the drop: one cone, one scoop, one grey edge
    if not raging:
        if st["cone"] == 1:
            st["cone"] = 2
        here = st["flat"][st["cone"]]
        if st["slide"] > 1.75:  # it got there in the end: a small, sad plop, and the next cone
            if st["slid"] > 1.6:
                splat(st, st["cone"], 0, 0.9)
                st["cone"] = {0: 2, 2: 3}.get(st["cone"], 0)  # never the one nobody can see from the front
                st["slide"] = st["slid"] = 0.0
        # It sticks, gives, and sticks again
        st["slid"] += (st["slide"] - st["slid"]) * (1 - np.exp(-beats / 0.55))
        there = 1.62 - st["slid"]
        edge = (here < 0.25) & g.post
        rgb += c["grey"] * (edge * (g.lane > 0.3) * 0.30 * alive)[:, None]
        cone = (here < 0.10 + 0.35 * np.clip((high - 1.62) / 0.38, 0, 1)) & (high > 1.62)
        rgb += c["waffle"] * (cone * 0.85 * alive)[:, None]
        drip = edge & (high > there) & (high < 1.62)
        rgb += c["mint"] * (drip * 0.22 * alive)[:, None]
        sag = 1 + 0.25 * np.clip(st["slide"] - st["slid"], 0, 1)
        scoop = np.hypot(here, (high - there) / sag) < 0.29
        rgb[scoop] = 0
        rgb += c["mint"] * (scoop * (0.90 + 0.15 * ear.thump) * alive)[:, None]

    # --- the tube: the synth itself
    rgb *= s.light if s.since > 1 else 1.0
    if h.note:
        if raging:
            st["tube"] = (st["tube"] + 2) % 4 if scene != 2 else (st["tube"] + 1) % 4
        else:
            st["tube"] = 0
    roof = st["rail"] & (high > 1.8)
    mine = roof & (st["side"] == st["tube"])
    at = -0.55 + 1.1 * h.pitch
    block = np.abs(st["along"] - at) < 0.30
    loud = h.level * (0.4 + 0.6 * h.shine)
    rgb += c["tube"] * (mine * (0.10 + 0.22 * loud + 0.95 * loud * block) * alive * s.hero_light)[:, None]


def a_beat(f):
    return float(f.audio.beat)
