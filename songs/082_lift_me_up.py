"""A balloon seller loses the bunch. The voice owns one red balloon, and every syllable of
"lift me up" hoists it another notch up a post until it bursts on the ceiling and the next one starts.

Intro: the red balloon alone, tugging its string at the seller's corner, then a few strays.
Drop: the seller's fist opens. The whole bunch spills out of one bottom corner along the floor and up
the posts, small ones overtaking big ones, and they jam under the roof, shoving round it on the kick.
Later scenes: a giant balloon squeezes up through the frame, then the roof is popped one by one on the snare.
Breakdown: one enormous dusk balloon hangs in the dark and a couple of strays drift by.
Second drop: enough balloons are caught to lift the floor itself. The bright square on the ground breaks into
four basket corners, hauled up the strings with a jerk on every beat until they close into a square at the
roof, then it slips and is caught again.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Lift Me Up", "artist": "Puretone", "bpm": 99.99, "seconds": 262}
SWATCHES = {"red": "#ff1a24", "butter": "#ffb42e", "mint": "#28e08a", "sky": "#2f8cff", "lilac": "#a050ff",
            "peach": "#ff6a5c", "string": "#ffe2b8", "dusk": "#4a2be0"}
KNOBS = {"size": Knob(1.0, 0.6, 1.5), "lift": Knob(1.0, 0.4, 2.0)}
PADS = {"let go": Pad("fire", "butter"), "pop": Pad("fire", "red")}
SOFT = ("butter", "mint", "sky", "lilac", "peach")
H, FLOOR, ROOF = 1.24, -1.24, 1.2
RING = np.array([(1, 1), (-1, 1), (-1, -1), (1, -1)], np.float32) * H  # post 0 is the seller's


def spot(u):
    """x and z, going round the four walls. Whole numbers are posts."""
    i, part = int(np.floor(u)) % 4, u % 1.0
    return RING[i] + (RING[(i + 1) % 4] - RING[i]) * part


def ring_gap(a, b):
    return (a - b + 2) % 4 - 2


def setup(cube):
    p = cube.xyz.astype(np.float32)
    at = Place(cube)
    # what a balloon can touch: near its post, near the floor, near the roof
    zone = [np.flatnonzero(np.hypot(p[:, 0] - c[0], p[:, 2] - c[1]) < 0.8) for c in RING]
    zone += [np.flatnonzero(p[:, 1] < -0.45), np.flatnonzero(p[:, 1] > 0.4)]
    block = np.floor(p / 0.16).astype(int) @ np.array([73, 179, 283])
    legs = [np.hypot(p[:, 0] - c[0], p[:, 2] - c[1]) for c in RING]
    return {"hero": Hero("voice", 300, 1000), "score": Score(), "at": at, "p": p, "zone": [(i, p[i]) for i in zone],
            "scrap": np.sin(block * 12.9898) * 43758.5453 % 1.0, "loose": False, "rng": cube.rng,
            "leg": [np.flatnonzero(d < 0.13) for d in legs],
            "balls": [], "pops": [], "tick": 0, "thump": 0.0,
            "red": {"post": 0, "y": -0.7, "goal": -0.7}, "raise": 0.0, "raise_to": 0.0,
            "giant": 9.0, "hang": 0.0, "last": -1}


def let_go(st, count, spread=True):
    """Untie some balloons at the seller's hand. Each will slide along the floor to its own post."""
    rng = st["rng"]
    for _ in range(count):
        if len(st["balls"]) >= 13:
            return
        st["tick"] += 1
        size = float(rng.uniform(0.27, 0.5))
        # from the hand, out both ways, so the far post gets them from either side
        goal = (0, 1, -1, 2, -2)[st["tick"] % 5] if spread else 0
        st["balls"].append({"u": 0.0, "goal": goal, "y": FLOOR, "r": size, "col": st["tick"] % 5,
                            "v": 0.0, "age": 0.0, "stuck": 0.0, "wob": float(rng.uniform(0, 6.28))})


def spill(st):
    """The whole bunch at once: heaped up the seller's post and along the floor both ways."""
    st["balls"].clear()
    let_go(st, 12)
    for i, b in enumerate(st["balls"]):
        b.update(age=1.0, r=0.32 + 0.045 * (i * 3 % 5))
        if i < 4:
            b.update(goal=0, y=FLOOR + 0.15 + 0.55 * i)
        else:
            way = 1 if i % 2 else -1
            b.update(u=way * (0.22 + 0.24 * ((i - 4) // 2)), goal=way * (2 if i < 6 else 1))
    st["red"].update(post=2, y=-1.5, goal=-0.75)


def pop(st, xyz, col, size=1.0):
    st["pops"].append([np.asarray(xyz, np.float32), col, 0.0, size])
    del st["pops"][:-4]


def draw_ball(p, xyz, r, squash=1.0):
    """How deep each light is in a balloon: 1 in the middle, 0 at the skin, negative outside."""
    dx, dy, dz = p[:, 0] - xyz[0], (p[:, 1] - xyz[1]) / squash, p[:, 2] - xyz[2]
    return 1 - np.sqrt(dx * dx + dy * dy + dz * dz) / r


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g, p = st["hero"], st["at"], st["p"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["balls"].clear(), st["pops"].clear()
        st.update(giant=9.0, raise_to=0.0, last=-1, loose=False)
    st["raise"] = 0.0 if f.discontinuity else st["raise"]
    balls, red = st["balls"], st["red"]
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.35)
    thump = st["thump"]
    calm = s.calm > 4 and s.opened >= 8
    act = s.scene % 4 if s.storm > 0.6 and (s.drops or st["loose"]) else -1
    basket = act in (0, 2) and s.drops >= 2

    # --- who gets untied ---------------------------------------------------------
    first = not s.drops and not st["loose"] and s.storm > 0.6 and s.opened > 16 and ear.beat
    if s.drop or first or f.pad["let go"].pressed:
        spill(st)
        st["loose"] = True
        st.update(raise_to=0.0, giant=9.0)
    elif ear.beat and not calm:
        n = ear.beats
        if act >= 0:
            if s.since > 5:
                let_go(st, 2 if act == 3 else 1 if act != 1 or n % 2 else 0)
        elif s.opened > 12 and n % 4 == 0:
            let_go(st, 1)
    elif calm and int(s.calm / 6) != st["last"]:
        st["last"] = int(s.calm / 6)
        let_go(st, 1)

    # --- they float ----------------------------------------------------------------
    lift = beats * k["lift"] * (0.16 if calm else 0.42 + 0.3 * thump)
    for b in balls:
        b["age"] += beats
        if b["y"] <= FLOOR + 0.01 and abs(b["goal"] - b["u"]) > 0.02:
            step = beats * (0.35 if calm else 0.7)
            b["u"] += float(np.clip(b["goal"] - b["u"], -step, step))
        elif b["y"] < ROOF:
            b["y"] = min(ROOF, b["y"] + lift * (1.75 - 2.4 * b["r"]))  # small ones are quicker
            b["v"] = 0.12 if b["wob"] > 3.1 else -0.12
        else:
            b["stuck"] += beats
            push = 0.0
            for o in balls:
                if o is not b and o["y"] >= ROOF:
                    gap = ring_gap(b["u"], o["u"])
                    touch = (b["r"] + o["r"]) / 2.5 * 1.05 - abs(gap)
                    if touch > 0:
                        push += touch * (1 if gap > 0 or gap == 0 and b["wob"] > o["wob"] else -1)
            if ear.beat:
                b["v"] += 0.35 * np.sign(b["v"] or 1)
            b["v"] = float(np.clip((b["v"] + 6 * push * beats) * np.exp(-beats / 3), -0.9, 0.9))
            b["u"] += b["v"] * beats
    stay = 5 if not basket else 8
    popping = act == 3 and ear.snap or f.pad["pop"].pressed
    for b in sorted(balls, key=lambda b: -b["stuck"]):
        if b["stuck"] > (1 if popping else stay):
            x, z = spot(b["u"])
            pop(st, (x, b["y"], z), c[SOFT[b["col"]]], 1.0 if popping else 0.45)
            balls.remove(b)
            break

    # --- draw them, front ones hiding the ones behind, with a dark seam between ------
    dim = (1.0 if act >= 0 else 0.65) * (1 - 0.4 * h.shine)
    best = np.zeros(g.n, np.float32)
    who = np.full(g.n, -1)
    seam = np.zeros(g.n, np.float32)
    for i, b in enumerate(balls):
        x, z = spot(b["u"])
        roofed = b["y"] >= ROOF
        r = b["r"] * k["size"] * f.size * min(1.0, 0.45 + b["age"])
        zone, near = st["zone"][5 if roofed else 4 if b["y"] <= FLOOR + 0.01 else int(round(b["u"])) % 4]
        d = draw_ball(near, (x, b["y"], z), r, 1 - 0.25 * thump if roofed else 1.15)
        old = best[zone]
        win = d > old
        seam[zone] = np.where(win, old, np.maximum(seam[zone], d))
        best[zone] = np.maximum(old, d)
        who[zone[win]] = i
        if not roofed and b["y"] > FLOOR + 0.02:  # its string, still on the post below
            leg = st["leg"][int(round(b["u"])) % 4]
            y = p[leg, 1]
            rgb[leg] += ((y < b["y"] - r) & (y > b["y"] - r - 0.42))[:, None] * c["string"] * 0.16
    for i, b in enumerate(balls):
        on = np.flatnonzero((who == i) & (best - seam > 0.1))
        if len(on):
            glint = np.clip(1 - np.abs(p[on, 1] - b["y"] - 0.35 * b["r"]) / 0.05, 0, 1) * (best[on] > 0.35)
            shade = (0.35 + 0.65 * np.minimum(1, 1.8 * best[on])) * dim
            rgb[on] += shade[:, None] * c[SOFT[b["col"]]] + 0.35 * dim * glint[:, None]

    # --- the giant: only its skin, squeezing up through the frame ---------------------
    if act == 1 and st["giant"] > 8 and ear.beat:
        st["giant"] = 0.0
    st["giant"] += beats
    if st["giant"] < 8:
        mid = -2.5 + 5.0 * st["giant"] / 8
        d = draw_ball(p, (0, mid, 0), 1.62 + 0.1 * thump)
        rim = np.clip(1.5 - np.abs(d) / 0.055, 0, 1)
        rgb += (rim * (0.95 - 0.35 * h.shine))[:, None] * c["peach" if s.scene % 8 < 4 else "sky"]
    st["hang"] += ((1.0 if calm else 0.0) - st["hang"]) * (1 - np.exp(-beats / 2))
    if st["hang"] > 0.02:  # the breakdown's dusk balloon, breathing in the dark
        turn = f.t / s.span * 0.05
        d = draw_ball(p, (0.7 * np.cos(turn), 0.25 * np.sin(turn * 2.3), 0.7 * np.sin(turn)), 1.55)
        rim = np.clip(1.5 - np.abs(d) / 0.07, 0, 1)
        rgb += (rim * st["hang"] * 0.6)[:, None] * c["dusk"]

    # --- the basket: the floor hauled up its four strings ------------------------------
    if basket:
        if ear.beat and s.since > 3:
            st["raise_to"] = st["raise_to"] + 1 / 7 if st["raise_to"] < 0.99 else 0.0
        st["raise"] += (st["raise_to"] - st["raise"]) * (1 - np.exp(-beats / 0.13))
        y = FLOOR + 2.45 * st["raise"]
        hoop = (np.abs(p[:, 1] - y) < 0.17) & (best - seam <= 0.1)
        rgb[hoop] = c["string"] * (0.45 + 0.4 * thump) * (1 - 0.4 * h.shine)
        for i, leg in enumerate(st["leg"]):
            up = p[leg, 1]
            tug = np.abs((up - y) - (1 - thump) * 2.4) < 0.1  # the jerk runs up each string
            rgb[leg] += ((up > y) * (0.1 + 0.7 * tug))[:, None] * c["string"]
    else:
        st["raise"] = st["raise_to"] = 0.0

    # --- pops: a torn skin flying out in flecks --------------------------------------
    for q in st["pops"]:
        q[2] += beats
        d = np.sqrt(np.square(p - q[0]).sum(axis=1)) - 0.25 - 1.0 * q[3] * (1 - np.exp(-2.5 * q[2]))
        shred = (np.abs(d) < 0.14) & (st["scrap"] > 0.3 + 0.45 * q[2])
        rgb[shred] += q[1] * max(0.0, 1 - q[2] / 1.3)
    st["pops"] = [q for q in st["pops"] if q[2] < 1.3]
    rgb *= s.light

    # --- the red balloon belongs to the voice ------------------------------------------
    if h.note:
        red["goal"] += 0.3
    red["goal"] = max(-0.75, red["goal"] - 0.05 * beats * (1 - h.shine))
    red["y"] += (red["goal"] - red["y"]) * (1 - np.exp(-beats / 0.16))
    if red["y"] > 1.12:
        pop(st, (*RING[red["post"]][:1], 1.2, RING[red["post"]][1]), c["red"], 1.3)
        red.update(post=(red["post"] + 1) % 4, y=-1.5, goal=-0.75)
    x, z = RING[red["post"]]
    r = (0.4 + 0.08 * h.level) * k["size"]
    y = red["y"] + 0.05 * thump
    d = draw_ball(p, (x, y, z), r, 1.2)
    alive = min(1.0, 3 * f.energy)
    glow = (0.3 + 0.2 * alive + 0.5 * h.shine) * s.hero_light
    near = (d > -0.22) & (d <= 0)  # a black gap all round, so it never melts into the others
    rgb[near] *= 0.05
    on = np.flatnonzero(d > 0)
    hot = np.clip(1 - np.abs(p[on, 1] - y - 0.15) / 0.07, 0, 1) * h.level
    rgb[on] = (c["red"] * (0.5 + 0.5 * np.minimum(1, 2 * d[on]))[:, None] + 0.8 * hot[:, None]) * glow
    leg = st["leg"][red["post"]]
    low = p[leg, 1]
    rope = leg[(low < y - 1.2 * r - 0.06)]
    rgb[rope] = np.maximum(rgb[rope], c["string"] * 0.28 * glow)
