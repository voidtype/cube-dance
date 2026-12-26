"""A rain dance on a drum of hide. In the dark, heels strike the floor square in turquoise pairs, and every strike
throws a dry ring of ochre dust that runs out along the floor and a little way up the posts. The steps are
remembered. When it goes quiet, slate clouds gather in blocks along the top. At the drop the sky answers with
thick silver rods that fall just where the heels danced, in the same order and time: whole posts, or a flash on
the top rail and then on the floor below it. The ground is wet by then, so the rings turn to water. Later the
rods come in opposite pairs, chase the dancers round the square, and bounce back up."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Rock Your Body Rock (Mat Zo Extended Remix)", "artist": "Ferry Corsten", "bpm": 128, "seconds": 322}
SWATCHES = {"heel": "#00E0C0", "dust": "#C8741E", "silver": "#DCE8F4", "water": "#1E8FB0", "slate": "#4A5A8C", "hide": "#7A2410"}
DANCE = (0, 7, 3, 4, 6, 1, 9, 10, 0, 5, 3, 8, 6, 11, 9, 2)  # places round the square; 0, 3, 6, 9 are corners


def ground(q):
    """A point on the floor square, q in edges from one corner."""
    k, u = int(q % 4), q % 1
    a = ((-1, 1), (1, 1), (1, -1), (-1, -1))
    p, r = np.array(a[k], float), np.array(a[(k + 1) % 4], float)
    return 1.2 * (p + (r - p) * u)


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    heels, far, rods = [], [], []
    for place in range(12):
        q = place / 3
        foot = np.zeros(cube.n, bool)
        for side in (-0.15, 0.15):
            x, z = ground(q + side)
            foot |= (np.abs(xyz[:, 0] - x) < 0.28) & (np.abs(xyz[:, 2] - z) < 0.28) & (xyz[:, 1] < -0.95)
        heels.append(np.flatnonzero(foot))
        x, z = ground(q)
        far.append(np.sqrt((xyz[:, 0] - x) ** 2 + (xyz[:, 2] - z) ** 2 + (1.5 * (xyz[:, 1] + 1.2)) ** 2).astype(np.float32))
        wide = 0.24 if place % 3 == 0 else 0.44
        rods.append(np.flatnonzero((np.abs(xyz[:, 0] - x) < wide) & (np.abs(xyz[:, 2] - z) < wide)))
    return {"hero": Hero("lead", 280, 900), "score": Score(), "at": at, "y": xyz[:, 1], "heels": heels, "far": far,
            "rods": rods, "stamp": np.zeros(12), "rings": [], "rain": [], "step": 0, "wait": 9.0,
            "danced": {}, "clock": 0.0, "last": -1, "cloud": 0.0, "drift": 0.0, "boom": 0.0,
            "skin": (xyz[:, 1] < -1.0) & (np.hypot(xyz[:, 0], xyz[:, 2]) < 1.5)}


def render(f, rgb):
    st, at, c, y = f.state, f.state["at"], f.colour, f.state["y"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    if f.discontinuity:
        st["rings"], st["rain"], st["danced"] = [], [], {}
        st["stamp"][:] = 0
    raging, scene = s.storm > 0.5, s.scene % 4
    quiet = s.drive < 0.4 and not raging

    # Sixteen beats of dance, in half beats
    st["clock"] += beats
    if ear.beat:
        st["clock"] = np.round(st["clock"])
    if s.drop:
        st["clock"] = 0.0
    slot = int(st["clock"] * 2 + 0.2) % 32
    fresh = slot != st["last"]
    st["last"] = slot
    st["wait"] += beats
    places = len(DANCE)

    def strike(place, loud=1.0):
        st["stamp"][place] = loud
        st["rings"] = st["rings"][-5:] + [[place, 0.0, loud]]

    if not raging:
        hit = h.note or ear.beat and (s.drive > 0.4)
        if hit and st["wait"] > (0.9 if quiet else 0.42):
            st["wait"] = 0.0
            place = DANCE[st["step"] % places]
            st["step"] += 1
            strike(place, 1.0 if not quiet else 0.7)
            st["danced"][slot] = place
        elif fresh and st["wait"] > 1:
            st["danced"].pop(slot, None)
    else:
        steps = st["danced"] if len(st["danced"]) > 5 else {2 * k: p for k, p in enumerate(DANCE)}
        turn = 1 if scene == 2 else 0
        if s.drop:
            st["rain"] = [[k, 0.30, False] for k in (0, 3, 6, 9)]
        elif fresh and (slot in steps or slot % 4 == 0):
            place = steps.get(slot, DANCE[slot // 2 % places])
            if turn:  # chased right round the square, a corner a beat
                place = (slot // 2 * 3) % 12
                st["stamp"][(place + 3) % 12] = 1.0
            up = scene == 3 and slot % 4 == 2
            drops = [place] + ([(place + 6) % 12] if scene != 0 or slot % 4 == 0 else [])
            if s.drops >= 2 and slot % 8 == 0:  # the second storm: all four sides at once on the bar
                drops = [(place + 3 * k) % 12 for k in range(4)]
            st["rain"] = st["rain"][-12:] + [[p, 0.0, up] for p in drops]
        if h.note and st["wait"] > 0.42 and not turn:  # the heels go on underneath
            st["wait"] = 0.0
            st["stamp"][DANCE[st["step"] % places]] = 1.0
            st["step"] += 1

    # Clouds: hard blocks along the top that thicken as the rain comes near
    near = np.clip(1 - s.togo / 32, 0, 1) if s.togo < 90 else 0.0
    st["cloud"] += ((max(0.45, near) if quiet else 0.8 * near if not raging else 0.55) - st["cloud"]) * (1 - np.exp(-beats / 2))
    if st["cloud"] > 0.02:
        st["drift"] += beats / 48
        a = at.around + st["drift"]
        lump = np.sin(6 * np.pi * a) + 0.7 * np.sin(10 * np.pi * a - 5 * st["drift"])
        base = 1.02 - 0.55 * st["cloud"] * np.clip(lump, 0, 1.2)
        block = (at.y > base) * (lump > 0.25)
        lined = block * (at.y < base + 0.10)
        rgb += c["slate"] * (block * (0.30 + 0.35 * h.level) * min(1, 2 * st["cloud"]))[:, None]
        rgb += c["silver"] * (lined * 0.35 * st["cloud"])[:, None]

    # The hide: the floor square booms dull red under each beat
    st["boom"] = 1.0 if ear.beat or ear.kick else st["boom"] * np.exp(-beats / 0.45)
    if not raging:
        rgb += c["hide"] * (st["skin"] * (0.22 + 0.5 * st["boom"]) * min(1, 0.3 + s.drive))[:, None]

    # Rings: dust while it's dry, water once it rains
    alive = []
    for ring in st["rings"]:
        ring[1] += beats
        place, age, loud = ring
        if age > 2:
            continue
        alive.append(ring)
        size = 2.5 * (1 - np.exp(-age / 0.75))
        thick = 0.46 * (1 - 0.35 * age)
        d = st["far"][place]
        shell = (d < size) & (d > size - thick)
        rgb[shell] += c["water" if raging else "dust"] * (loud * (1 - age / 2) ** 0.7 * (1.0 if not raging else 0.9))
    st["rings"] = alive

    # Rods of rain. They fall in under a beat, their tails follow, and a ring where each one lands.
    falling = []
    for rod in st["rain"]:
        was = rod[1]
        rod[1] += beats
        place, age, up = rod
        if was < 0.62 <= age:
            strike(place, 0.8)
        if age > 1.9:
            continue
        falling.append(rod)
        idx = st["rods"][place]
        high = (-y[idx] if up else y[idx])
        head = 1.45 - 2.9 * age / 0.7
        tail = head + (4.2 if place % 3 == 0 else 3.4)
        gap = high - head
        lit = (gap > 0) & (high < tail)
        glow = (0.55 + 0.45 * (gap < 0.6)) * min(1, 1.6 - 0.8 * age)
        rgb[idx] = np.maximum(rgb[idx], c["silver"] * (lit * glow)[:, None])
    st["rain"] = falling
    rgb *= s.light

    # The heels
    st["stamp"] *= np.exp(-beats / 0.9)
    for place in np.flatnonzero(st["stamp"] > 0.04):
        k = st["stamp"][place]
        idx = st["heels"][place]
        rgb[idx] *= 1 - k
        rgb[idx] += c["heel"] * (k * (0.85 + 0.35 * h.level) * s.hero_light)
    rgb *= np.clip(f.energy * 6, 0, 1)
