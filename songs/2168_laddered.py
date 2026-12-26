"""Two legs in fishnets, standing at the front of the cube. Warm rose skin glows through black diamonds,
a scarlet welt marks how far up each stocking has been drawn, and a thin seam runs the length of it.
The kick is a scarlet heel stamped left, then right, and the light skids out along the floor. The skirt's
pleats swing overhead. The snare catches a snag: a few bright rungs that slip lower with every hit.
In the breakdown it's one leg, one stocking, one seam, until the other leg steps up beside it. The drop runs the ladder from ankle to thigh,
rung after bright rung, the skirt flies open, and the bare legs blush."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "05. Mr G - Naughty Girl (Cloud Club Remix)", "artist": "", "bpm": 128, "seconds": 334}
SWATCHES = {"skin": "#ff5a30", "scarlet": "#ff0014", "blush": "#ff1f6e", "rung": "#ffe2cc", "satin": "#a00038"}
FEET = np.array([[-1.17, 1.17], [1.17, 1.17], [1.17, -1.17], [-1.17, -1.17]], np.float32)  # front two first


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T
    leg = np.zeros(cube.n, int) - 1  # which post, corners included
    for i, (a, b) in enumerate(FEET):
        leg[(at.post | at.corner) & (x * a > 0) & (z * b > 0)] = i
    post = leg >= 0
    # Every truss is a limb: how far along it, and the angle round it
    turn, along = np.zeros(cube.n, np.float32), np.zeros(cube.n, np.float32)
    turn[post] = np.arctan2(z[post] - FEET[leg[post], 1], x[post] - FEET[leg[post], 0]) / TAU
    along[post] = y[post]
    side = ~post & (np.abs(x) > 0.96) & (np.abs(z) < 0.96)
    rail = ~post & ~side
    turn[side] = np.arctan2(y[side] - 1.15 * np.sign(y[side]), x[side] - 1.15 * np.sign(x[side])) / TAU
    along[side] = z[side]
    turn[rail] = np.arctan2(y[rail] - 1.15 * np.sign(y[rail]), z[rail] - 1.15 * np.sign(z[rail])) / TAU
    along[rail] = x[rail]
    front = np.where(z > 0.9, 1.0, 0.42).astype(np.float32)
    seam = np.zeros(cube.n, bool)  # a single strip up each leg, on the side the crowd sees
    for i, (a, b) in enumerate(FEET):
        gap = [np.abs(x[r] - a * 0.88).mean() + np.abs(z[r] - 1.33 * np.sign(b)).mean() if at.post[r].all() and leg[r.start] == i
               else 9.0 for r in cube.runs]
        seam[cube.runs[int(np.argmin(gap))]] = True
    return {"hero": Hero("bass", 45, 220), "score": Score(), "at": at, "leg": leg, "post": post, "turn": turn,
            "along": along, "front": front, "seam": seam, "top": ~post & (y > 0.9), "floor": y < -0.95,
            "foot": np.hypot(x[:, None] - FEET[:, 0], z[:, None] - FEET[:, 1]).astype(np.float32),
            "h": ((y + 1.35) / 2.7).astype(np.float32), "toe": np.zeros(4), "sway": 0.0, "stretch": 0.0,
            "snag": 0.9, "snagged": 0, "slip": 0.0, "wait": 0.0, "rise": np.array([0.4, 0.4, 0.4, 0.4]),
            "clock": 0.0, "climb": 9.0, "open": 0.0}


def fishnet(turn, along, cell):
    """1 on bare skin, 0 on a thread. Two families of threads wound opposite ways make diamonds."""
    a = np.abs((turn + along / cell) % 1.0 - 0.5)
    b = np.abs((turn - along / cell) % 1.0 - 0.5)
    return np.clip((0.41 - np.maximum(a, b)) * 14, 0, 1)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    y, leg, post, front = st["h"], st["leg"], st["post"], st["front"]
    if f.discontinuity:
        st["toe"][:] = 0
        st.update(slip=0.0, climb=9.0, open=0.0)
    drive, alive = s.drive, min(1.0, 0.15 + 3 * f.energy)
    going = float(np.clip((drive - 0.3) / 0.4, 0, 1))
    scene = (ear.beats // 32) % 4 if s.since > 900 else (s.scene + 3) % 4
    st["clock"] += beats

    ink = np.zeros((f.cube.n, 5), np.float32)  # how much of each colour, mixed once at the end
    skin, scarlet, blushing, white, satin = range(5)

    def add(amount, colour):
        ink[:, colour] += amount

    # --- what each hit does
    st["toe"] *= np.exp(-beats / 0.55)
    if ear.beat and going > 0.4:
        lead = ear.beats % 2
        st["toe"][[lead, 2 + lead]] = 1.0  # one front foot and the back one across from it
    st["sway"] += ((1 if ear.beats % 2 else -1) * going - st["sway"]) * (1 - np.exp(-beats / 0.22))
    st["wait"] -= beats
    if ear.snap and st["wait"] < 0 and going > 0.4:
        st["wait"], st["slip"] = 0.8, 1.0
        st["snag"] -= 0.17
        if st["snag"] < 0.15:
            st["snag"], st["snagged"] = 0.85, st["snagged"] + 1
    st["slip"] *= np.exp(-beats / 0.9)
    if s.drop:
        st["climb"], st["open"] = 0.0, 1.0
    elif ear.beat and going > 0.5 and scene in (1, 3) and ear.beats % 8 == 0 and st["climb"] > 7:
        st["climb"] = 0.0
    st["climb"] += beats
    st["open"] *= np.exp(-beats / 12)
    st["stretch"] += (h.level * going - st["stretch"]) * (1 - np.exp(-beats / 0.12))

    # --- the legs. Which are on show, and how far up each stocking is
    bar = ear.beats // 4 % 2
    show = np.array([1.0, 1.0, 0.7, 0.7])
    if scene == 1:  # weight on one leg, then the other
        show = np.array([1.0, 0.35, 0.7, 0.2]) if bar else np.array([0.35, 1.0, 0.2, 0.7])
    one = np.array([1.0, np.clip((s.calm - 13) / 6, 0, 1), 0.0, 0.0])  # the breakdown is a single leg, until the other steps up
    swell = going + (1 - going) * min(1.3, 0.25 + 1.3 * ear.air + 2.0 * f.energy)  # the lone leg brightens as the build does
    show = show * going + one * (1 - going)
    inch = (ear.beats // 8) % 7 / 6 if going > 0.5 else min(1.0, s.calm / 40)
    want = 0.30 + 0.58 * np.array([inch, (inch + 0.35) % 1.0, inch, inch])
    st["rise"] += (want - st["rise"]) * (1 - np.exp(-beats / 0.8))
    on, rise = np.where(post, show[leg], 0).astype(np.float32), st["rise"][leg]
    net = fishnet(st["turn"], st["along"] + 0.05 * st["sway"], 0.42 + 0.16 * st["stretch"])
    calf = 0.72 + 0.28 * np.cos(TAU * 1.5 * (y - 0.32))
    stamp = st["toe"][leg] * np.clip(1.15 - y, 0.2, 1)
    glow = (0.45 + 0.30 * h.level * going + 0.45 * stamp) * calf * swell
    worn = y < rise
    blush = float(np.clip(1.0 - (s.since - 4) / 24, 0, 1)) if s.since < 60 else 0.0
    run = min(1.0, st["climb"] / 4)  # the ladder's head, ankle to thigh in a bar
    torn = (y < run) & (st["climb"] < 7.5)
    add(on * front * glow * np.where(worn & ~torn, net, 0.16 + 0.64 * torn), skin)
    add(on * front * (torn * 0.35 + 0.35 * blush * (s.since > 3)), blushing)
    welt = (np.abs(y - rise) < 0.028) & ~torn
    add(on * front * welt * (0.7 + 0.3 * ear.thump), scarlet)
    add(st["seam"] * on * (0.45 + 0.35 * (1 - going)) * swell, scarlet)

    # --- the heel, skidding out along the floor
    if going > 0.02:
        reach = 0.25 + 1.45 * (1 - st["toe"]) ** 0.6
        skid = ((st["foot"] < reach) & (st["foot"] > reach - 0.95)) * st["toe"]
        add(st["floor"] * front * skid.max(axis=1) * going * 1.1, scarlet)

    # --- the skirt: pleats that swing with the beat, and fly open on the drop
    pleat = (st["along"] + 0.16 * st["sway"]) / 0.62 % 1.0
    wide = 0.36 + 0.12 * (scene == 3) + 0.12 * st["stretch"] + 0.40 * st["open"]
    hem = st["top"] * (pleat < wide) * front * going
    flown = min(1.0, 1.6 * st["open"])
    add(hem * (0.50 + 0.40 * ear.thump) * (1 - flown), satin)
    add(hem * (0.60 + 0.40 * ear.thump) * flown, blushing)
    add(st["top"] * front * going * (np.abs(pleat - wide) < 0.05) * (0.35 + 0.5 * ear.air), white)
    if scene == 2 and going > 0:  # she lies back: the net is drawn across the front, side to side
        reach = ((st["clock"] / 8) % 2.0) * 2.7 - 1.35
        drawn = st["along"] < reach if reach < 1.35 else st["along"] > reach - 2.7
        lying = ~post & (front > 0.9)
        ink[lying] *= 0.25
        add(lying * drawn * net * going * (0.45 + 0.4 * ear.thump), skin)

    ink *= s.light * alive
    # --- the ladder and the snag, on top of everything
    rung = (y * 13.5 % 1.0) < 0.45
    if st["climb"] < 8:
        lit = np.floor(run * 13.5) / 13.5
        fresh = np.exp(-np.clip(lit - y, 0, 2) / 0.30) * (y <= lit)
        fade = np.clip((8 - st["climb"]) / 4, 0, 1)
        legs = np.maximum(on, 0.8 * post) if s.since < 8 else on
        ink *= (1 - 0.6 * (rung & post) * fresh * fade)[:, None]
        add(rung * post * legs * front * fresh * fade * 1.15 * s.hero_light, white)
    if st["slip"] > 0.03:
        near = (np.abs(y - st["snag"]) < 0.13) & rung & post
        near &= (leg % 2 == st["snagged"] % 2)
        ink *= (1 - 0.7 * near * st["slip"])[:, None]
        add(near * front * st["slip"] * 1.1 * s.hero_light * going, white)
    rgb += ink @ np.stack((c["skin"], c["scarlet"], c["blush"], c["rung"], c["satin"]))
