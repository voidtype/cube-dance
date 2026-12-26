"""A sad page with a doodle in the corner. The frame is dull exercise-book grey with a red margin and
a slow drizzle of blue sums, and in the bottom right corner of the front a biro sunflower grows one
petal each time the piano smiles. When the drums come in, more flowers sprout along the bottom and
nod on the kick while the pen scribbles blue strokes on the snare. The drop doesn't light the page:
the flower climbs its margin to the top, sap racing up the stem, leans its head over the top line and
drips yellow paint, and the others climb after it. Before each drop they all wilt back to one doodle.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Minor Happy", "artist": "Fred V & Grafix", "bpm": 174, "seconds": 270}
SWATCHES = {"petal": "#ffc000", "seed": "#8a2a00", "leaf": "#38c01c", "ink": "#2040ff",
            "paper": "#8c98b4", "margin": "#ff2848"}
FEET = ((1, 1), (-1, 1), (1, -1), (-1, -1))             # front right first: that's the doodle


def setup(cube):
    at = Place(cube)
    lane = at.lane.astype(np.float32)
    plots = []
    for i, (a, b) in enumerate(FEET):
        # Everything a head on this post can reach, and how far it is sideways from the post
        side = np.hypot(cube.xyz[:, 0] - 1.25 * a, cube.xyz[:, 2] - 1.25 * b)
        near = np.flatnonzero(side < 1.55)
        turn = np.arctan2(cube.xyz[near, 1] + 1.18, -(cube.xyz[near, 0] - 1.18 * a) * a)
        plots.append({"near": near, "side": side[near].astype(np.float32), "y": cube.xyz[near, 1].astype(np.float32),
                      "petal": (turn / (2 * np.pi) * 8 % 8).astype(int),
                      "stem": np.flatnonzero((at.x * a > 0.6) & (at.z * b > 0.6) & (at.post | at.corner))})
    rail = ~at.post & ~at.corner
    return {"hero": Hero("stab", 300, 1800), "score": Score(), "at": at, "lane": lane, "plots": plots,
            "falling": ((at.y + 1) / 2 + lane).astype(np.float32), "posts": at.post,
            "ruled": np.flatnonzero(rail), "over": rail & (at.y > 0.7),
            "pens": [np.flatnonzero(rail & (at.z > 0.6) & (at.y * u > 0) & (at.x * v > -0.1))
                     for u, v in ((1, -1), (-1, 1), (1, 1), (-1, -1))],
            "red": np.flatnonzero(at.post & (at.x > 0.88) & (at.z > 0.6)),
            "tall": np.zeros(4), "size": np.zeros(4), "count": 2.0, "smile": 0.0, "nod": 0.0, "pen": 0,
            "ink": np.zeros(4), "rain": 0.0, "sap": 0.0, "paint": 0.0}


def render(f, rgb):
    m, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        m["tall"][:], m["size"][:], m["ink"][:] = 0, 0, 0
        m["paint"], m["count"] = 0.0, 2.0
    playing = s.drive > 0.5
    wilt = float(np.clip((13 - s.togo) / 7, 0, 1))
    bloom = playing and s.drops > 0 and wilt == 0       # since the first drop they stand tall

    # --- what each flower wants
    for k in range(4):
        if bloom:
            late = (0, 4, 32, 32)[k] if s.drops < 2 else (0, 1, 2, 3)[k]
            tall, size = (1.0, 0.92) if s.since >= late else (0.1, 0.3)
        elif playing and wilt == 0:                     # a bed of them, one more every four bars
            up = s.opened // 16 >= k
            tall, size = up * (0.28 + 0.09 * min(4, s.opened // 32 - k)), up * 0.55
        else:
            tall, size = 0.0, 0.40 * (k == 0)
        m["tall"][k] += (tall - m["tall"][k]) * (1 - np.exp(-beats / (0.45 if s.since < 40 else 2.0)))
        m["size"][k] += (size - m["size"][k]) * (1 - np.exp(-beats / (0.3 if s.since < 40 else 1.2)))
    if h.note:
        m["smile"] = 1.0
        m["count"] = m["count"] + 1 if m["count"] < 8 else 3.0
    m["smile"] *= np.exp(-beats / 0.9)
    m["nod"] = 1.0 if ear.kick else m["nod"] * np.exp(-beats / 0.45)
    if ear.snap and playing:
        m["pen"] += 1
        m["ink"][m["pen"] % 4] = 1.0
    m["ink"] *= np.exp(-beats / 1.7)

    # --- the page: faint lines, a margin, a drizzle of sums
    grey = 0.10 * alive * (1 - 0.5 * wilt)
    rgb[m["ruled"]] = grey * c["paper"]
    rgb[m["red"]] += 0.28 * alive * (1 - wilt) * (1 - m["tall"][0]) * c["margin"]
    m["rain"] += beats * (0.05 + 0.10 * s.drive)
    sums = (m["falling"] + m["rain"] * (0.7 + 0.6 * m["lane"])) % 0.5 < 0.055 + 0.06 * s.drive
    rgb += (sums & m["posts"])[:, None] * (0.6 * alive * (1 - 0.7 * wilt)) * c["ink"]
    # The pen: a fat stroke on a front line, written from one end
    for k, wet in enumerate(m["ink"]):
        if wet > 0.04:
            part = m["pens"][k]
            along = (g.x[part] + 1) / 2 if k % 2 else (1 - g.x[part]) / 2
            line = (along < 1.4 - wet * 0.9) & (np.sin(34 * along) > -0.55)
            rgb[part] += (line * wet * 0.95 * s.drive * (1 - wilt))[:, None] * c["ink"]

    # --- paint that spills off the head along the top and runs down
    m["paint"] += ((1.0 if bloom and s.since > 8 else 0.0) - m["paint"]) * (1 - np.exp(-beats / (10 if bloom else 1)))
    if m["paint"] > 0.03:
        run = (m["falling"] * 0.8 + m["rain"] * 1.6 + 0.4) % 1.0
        drip = m["posts"] & (run < 0.13) & (m["lane"] < 0.75 * m["paint"])
        rgb[drip] = 0.75 * alive * c["petal"]
        spill = m["over"] & (np.sin(9 * g.around + 40 * m["lane"] + 0.8 * m["rain"]) > 1.5 - m["paint"])
        rgb[spill] = 0.4 * alive * c["petal"]

    # --- flowers
    m["sap"] += beats * (0.25 + 0.45 * s.drive)
    rgb *= s.light
    for k, plot in enumerate(m["plots"]):
        size, tall = m["size"][k], m["tall"][k]
        if size < 0.03:
            continue
        glow = s.hero_light * alive
        stem = plot["stem"]
        y = (g.y[stem] + 1) / 2
        flow = (y * 1.5 - m["sap"] + 0.25 * k) % 0.5 < 0.10 + 0.10 * ear.rumble
        lit = (y < tall) * np.where(flow, 0.55 + 0.45 * ear.rumble, 0.10) * glow * (0.3 + 0.7 * min(1, 4 * tall))
        rgb[stem] = np.where((y < tall)[:, None], lit[:, None] * c["leaf"], rgb[stem])
        # The head hangs a little lower on every kick, and opens with the piano
        nod = m["nod"] * s.drive
        middle = -1.18 + 2.36 * tall - 0.13 * nod * (tall > 0.05)
        reach = size * (1 + 0.16 * nod + 0.14 * m["smile"])
        off = np.sqrt(plot["side"] ** 2 + (plot["y"] - middle) ** 2)
        head = off < reach
        if tall < 0.08:
            head = head & ((plot["petal"] < m["count"]) | (off < 0.16))
        seed = off < 0.30 * reach
        fringe = 0.55 + 0.45 * np.clip((off / reach - 0.3) / 0.7, 0, 1)
        shine = glow * (0.55 + 0.45 * max(m["smile"], nod))
        near = plot["near"]
        flower = np.where(seed[:, None], 0.75 * c["seed"], fringe[:, None] * c["petal"]) * shine
        rgb[near[head]] = flower[head]
    np.clip(rgb, 0, 1, out=rgb)
