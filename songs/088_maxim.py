"""Maxim, the belt-fed, water-cooled gun. Gold rounds ride a zigzag belt of six edges, lurching one round
at a time and stopping dead. They vanish into the breech, one corner of the cube, and come out as fire.

Feed    each beat hauls the belt on by one round. Behind the breech are only the empty links.
Fire    each bass note (the hero) and snare sends a white bolt down the barrel, the edge that leaves the
        belt at the breech, and a hard shell of muzzle blast opens from its far corner. The belt recoils.
Eject   the spent case is thrown over to the opposite post, tumbles down it, and stacks up at the foot.
Intro   one round, then two, then four on a dark frame. Breakdown: the belt hangs still, the hot barrel
        cools from orange to dull red and round puffs of steam climb off it, cut out by the frame.
Drops   One beat before, the gun clicks on an empty chamber: black, but for one red breech. Then
        1: a white-hot fireball bursts from the muzzle and hollows out as it goes. 2: two guns, two
        fireballs, red where they run into each other. 3: the machine opens up into two flat belts
        running against each other, and all four posts fire at once, then in turn. 4: a thick sheet of
        fire cuts through corner to corner, and they fire in pairs. Last, three guns share the belt
        and all three barrels meet in one corner.
Sweep   every other 8 bars the gun traverses: a hard wedge of red fire pivots on the breech, one notch a
        shot, and the rounds it passes over glow white; the open machine nods a tilted sheet up and
        down its posts with the bass. In a verse the belt runs low, round by round.
        One round in eight is a red tracer, so you can watch it march.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside

API = 1
SONG = {"title": "Maxim", "artist": "Need For Mirrors", "bpm": 170, "seconds": 295}
SWATCHES = {"brass": "#ffa610", "nose": "#ff3a08", "flash": "#fff0c0", "heat": "#ff2200", "case": "#e06414",
            "steam": "#5c9ccc", "link": "#5a3208"}
KNOBS = {"blast": Knob(1.0, 0.3, 1.6), "steam": Knob(1.0, 0.0, 2.0)}
PADS = {"shoot": Pad("fire", "flash"), "belt": Pad("hold", "brass")}

ZIGZAG = (1, 3, 2, 6, 4, 5)          # the six edges that miss two opposite corners
RINGS = ((2, 6, 7, 3), (0, 1, 5, 4))  # top, and bottom the other way
PER = 4                              # rounds on an edge


def _loop(cube, corners):
    edges = [cube.route(a, b) for a, b in zip(corners, corners[1:] + corners[:1])]
    return np.concatenate([i for i, _ in edges]), np.concatenate([k + a for k, (_, a) in enumerate(edges)]).astype(np.float32)


def setup(cube):
    posts = {c: cube.route(c & 5, c | 2) for c in range(8)}
    return {"hero": Hero("bass", 60, 260), "tone": Hero("lead", 300, 560), "score": Score(), "xyz": cube.xyz.astype(np.float32),
            "far": (Place(cube).gaps.T * 2.6).astype(np.float32).copy(),
            "zig": _loop(cube, ZIGZAG), "rings": [_loop(cube, r) for r in RINGS], "posts": posts,
            "goal": 0.0, "pos": 0.0, "kick": 0.0, "shots": [], "cases": [], "puffs": [], "count": 0,
            "heat": np.zeros(8), "muzzle": np.zeros(8, int), "fired": 9.0, "stack": np.zeros(8), "scene": (0, 0), "boom": 99.0, "low": 0.0, "angle": 0.0, "aim": 0.0, "lift": 0.0,
            "breech": np.zeros(8)}


def _barrel(b, rings):
    """The corner a gun with its breech at b points to."""
    return b ^ 2 if rings else (0 if b in (1, 2, 4) else 7)


def _burst(st, kind, boom, muzzle, breech):
    """The first beats of a drop: a hard solid of fire, its hot part and its red part."""
    if kind == 2:  # every barrel at once, twice, and the second time from the other end
        y = st["xyz"][:, 1] * (1 if boom < 1 else -1)
        q = boom % 1.0
        posts = np.abs(st["xyz"][:, 0::2]).min(axis=1) > 1.0
        hot = posts & (y < -1.0 + 5.5 * q) & (y > -1.45 + 2.6 * max(0.0, q - 0.45))
        if boom >= 2:
            hot = posts & (np.abs(np.abs(y) - 1.3 * (boom - 2) / 2) < 0.12)
        return hot, np.zeros_like(hot)
    if kind == 3:  # a sheet, thick at first, from the breech right through the cube
        d = (st["far"][breech] ** 2 - st["far"][breech ^ 7] ** 2) / 9.0 + 2.25  # along the diagonal, 0 to 4.5
        head, thick = 1.7 + 1.0 * boom, max(0.25, 1.5 - 0.4 * boom)
        return (d < head) & (d > head - thick), (d <= head - thick) & (d > head - thick - 0.4)
    reach, hollow = 1.75 + 0.8 * boom, 1.25 * max(0.0, boom - 0.5)
    if kind == 1:
        a, b = st["far"][muzzle], st["far"][muzzle ^ 7]
        reach, hollow = 1.65 + 0.65 * boom, 0.95 * max(0.0, boom - 0.5)
        one, two = (a < reach) & (a > hollow), (b < reach) & (b > hollow)
        return one ^ two, one & two
    d = st["far"][muzzle]
    return (d < reach) & (d > hollow), (d <= hollow) & (d > hollow - 0.35)


def _put(rgb, idx, amount, colour):
    on = np.flatnonzero(amount)
    idx = idx[on]
    rgb[idx] = np.maximum(rgb[idx], amount[on, None] * colour)


def _belt(rgb, loop, breeches, pos, ammo, links, c, level):
    """Rounds queue up behind each breech, and only links come out of it."""
    idx, u = loop
    size = round(float(u.max()))
    back = ((breeches[0] - u) % (size / len(breeches))) * PER  # rounds still to go, two guns sit opposite
    slot = u * PER - pos
    part = slot % 1.0
    # A whole round is there or it isn't
    loaded = back + part < ammo
    body = (part < 0.50) & loaded
    nose = (part >= 0.55) & (part < 0.74) & loaded
    tracer = np.floor(slot + 1e-4) % 8 == 0
    _put(rgb, idx, (body & ~tracer) * level, c["brass"])
    _put(rgb, idx, (body & tracer) * level, c["heat"])
    _put(rgb, idx, nose * level, c["nose"])
    _put(rgb, idx, ((part > 0.2) & (part < 0.3) & ~loaded) * links, c["link"])


def render(f, rgb):
    st, c, xyz = f.state, f.colour, f.state["xyz"]
    hero = st["hero"]
    s = st["score"].follow(f, hero)
    ear, step = s.ear, f.dt / s.span
    st["tone"].hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        for name in ("shots", "cases", "puffs"):
            st[name].clear()
        st["heat"][:] = st["stack"][:] = st["breech"][:] = 0
        st["goal"] = st["pos"]
        st["boom"] = 99.0
    alive = min(1.0, 4 * f.energy)
    working = max(s.drive, s.storm) > 0.35

    # --- which machine this is, and where its breeches are
    act = max(0, s.drops - 1)
    act = act if act < 2 else min(4, act + s.scene // 3)  # the last chorus is long, and keeps growing
    rings = act in (2, 3) and s.storm > 0.3
    verse = s.drops > 0 and working and s.storm < 0.75
    st["low"] = st["low"] + step if verse else 0.0
    click = s.togo < 1.4 and s.since > 19  # the dark beat before a drop
    if (s.drops, s.scene) != st["scene"]:
        st["scene"] = (s.drops, s.scene)
        st["stack"][:] = 0
    at = int(s.scene * 2 + 1 + (s.drops == 0)) % 6
    if rings:
        spots, turn = (s.scene % 4, (s.scene + 2) % 4), None
        guns = [2, 5, 6, 1, 7, 4, 3, 0]
    elif act == 4 and s.storm > 0.3:
        spots = tuple((s.scene + k) % 6 for k in (0, 2, 4))  # their barrels all end in the same corner
        guns = [ZIGZAG[k] for k in spots]
    else:
        spots = (at, (at + 3) % 6) if act == 1 and s.storm > 0.3 else (at,)
        guns = [ZIGZAG[k] for k in spots]

    # --- feed: haul on by whole rounds, stop dead
    if s.drop:
        st["goal"] = np.ceil(st["pos"]) + 7
        st["boom"], st["kick"] = 0.0, 0.0
    elif ear.beat and working and not click and alive > 0.3:
        st["goal"] = min(st["goal"] + 1, np.ceil(st["pos"]) + 7)
    left = st["goal"] - st["pos"]
    st["pos"] += min(left, step * (3.2 if left < 2 else 5.0))
    if left <= 1e-4:
        st["pos"] = st["goal"] = float(np.round(st["pos"])) % 48  # both loops repeat in this
    st["kick"] *= np.exp(-step / 0.16)
    st["boom"] += step
    st["fired"] += step

    # --- fire
    trigger = hero.note or ear.snap or s.drop
    if f.pad["shoot"].pressed or trigger and working and not click and alive > 0.3 and st["fired"] > (0.7 if s.storm > 0.5 else 1.6):
        b = guns[st["count"] % len(guns)]
        big = 1.0 if ear.snap or s.drop else 0.6 + 0.35 * hero.pitch  # an open bass note flies further
        for one in ((b, b ^ 7) if act == 3 and rings else (b,)):
            st["shots"].append([one, _barrel(one, rings), 0.0, big])
            st["heat"][one] = min(1.0, st["heat"][one] + 0.13)
            st["breech"][one], st["muzzle"][one] = 1.0, _barrel(one, rings)
        st["cases"].append([b ^ 5, -0.35, st["count"] % 2])
        st["count"] += 1
        st["fired"], st["kick"] = 0.0, 0.34 * big
    st["heat"] *= np.exp(-step / (9 if working else 30))
    st["breech"] *= np.exp(-step / 0.4)

    # --- the barrel: bands of the water jacket, as hot as it's been worked
    for b in np.flatnonzero(st["heat"] > 0.08):
        idx, along = f.cube.route(int(b), int(st["muzzle"][b]))  # it cools where it was fired
        h = st["heat"][b]
        if act >= 2 and s.storm > 0.3:
            h = 1.2 * st["breech"][b]  # the bigger machine keeps its posts dark between shots
        bands = (along * 9 % 1.0 < 0.4) & (along > 0.13) & (along < 0.9)
        _put(rgb, idx, bands * h * 0.75, c["heat"] * (1 - 0.3 * h) + 0.3 * h * c["brass"])

    # --- steam off it, when the gun rests
    puffs = st["puffs"]
    rest = 1 - min(1.0, 2 * max(s.storm, s.drive * 0.9))
    if rest > 0.4 and alive > 0.2 and (st["tone"].note or ear.beat) and (not puffs or puffs[-1][1] > 2.5):
        side = f.cube.corner_xyz[guns[len(puffs) % len(guns)]]
        far = f.cube.corner_xyz[_barrel(guns[0], rings)]
        where = side + (far - side) * (0.25 + 0.5 * (st["count"] % 3) / 2)
        puffs.append([np.array([where[0], -1.3, where[2]]), 0.0])
        st["count"] += 1
    cloud = np.zeros(f.cube.n, np.float32)
    for p in puffs:
        p[1] += step
        grow = p[1] / 14
        centre = p[0] * np.array([1 - 0.5 * grow, 1, 1 - 0.5 * grow]) + np.array([0, 3.4 * grow, 0])
        d = ball(xyz - centre.astype(np.float32), 0.35 + 0.95 * grow)
        wall = inside(np.abs(d) - 0.07)
        fade = np.clip(3 * (1 - grow), 0, 1) * rest * f.knob["steam"] * (0.45 + 0.55 * st["tone"].level)
        inner = (d < 0) & (cloud > 0)  # where one puff drifts into another it glows from the barrel
        rgb += (wall * fade)[:, None] * c["steam"] + (inner * 0.6 * fade)[:, None] * c["heat"]
        cloud = np.maximum(cloud, d < 0)
    puffs[:] = [p for p in puffs if p[1] < 14][-4:]

    # --- the belt
    want = 9.0 if s.storm > 0.4 or f.pad["belt"].held else min(8.0, 1 + s.opened // 16) if working else 2.0
    if rings:
        want = 6.0 if act == 2 else 8.0
    if act == 1 and s.storm > 0.4:
        want = 7.0
    if act == 4:
        want = 4.0  # one full edge behind each of the three, and a dark one ahead
    if verse:
        want = max(2.0, min(want, 7 - st["low"] // 7))
    pos = st["pos"] - st["kick"]
    links = (0.12 + 0.6 * ear.air) * (working and alive)
    level = (0.45 + 0.4 * s.storm + 0.15 * ear.thump) * max(0.25, alive)
    if rings:
        for loop, b in zip(st["rings"], spots):
            _belt(rgb, loop, (b,), pos, want, links, c, level)
    else:
        _belt(rgb, st["zig"], spots, pos, want, links, c, level)

    # --- the traverse: a wedge of fire, one notch a shot, and rounds glow where it crosses the belt
    if s.scene % 2 and s.storm > 0.75 and s.since > 20 and alive > 0.3 and not rings:
        notch = st["count"] % 10
        aim = np.radians(9 + 14.4 * min(notch, 10 - notch))
        st["angle"] += (aim - st["angle"]) * (1 - np.exp(-step / 0.06))
        px, _, pz = f.cube.corner_xyz[guns[0]]
        x, z = (px - xyz[:, 0]) * np.sign(px), (pz - xyz[:, 2]) * np.sign(pz)
        a, b = np.cos(st["angle"]), np.sin(st["angle"])
        fan = (np.abs(x * b - z * a) < 0.16 * (x * a + z * b)) & (x * a + z * b > 0.5)
        at_fan = np.flatnonzero(fan)
        lit = rgb[at_fan].max(axis=1, keepdims=True) > 0.3
        rgb[at_fan] = np.where(lit, c["flash"], 0.7 * c["heat"])

    # --- the open machine traverses up and down instead: a tilted sheet, as high as the bass note is open
    if s.scene % 2 and rings and s.storm > 0.75 and s.since > 20 and alive > 0.3:
        if hero.note:
            st["aim"] = -0.85 + 1.7 * hero.pitch
        st["lift"] += (st["aim"] - st["lift"]) * (1 - np.exp(-step / 0.08))
        tilt = 0.28 * (1 if st["count"] // 4 % 2 else -1)
        d = np.abs(xyz[:, 1] - st["lift"] - tilt * xyz[:, 0]) - 0.17
        rgb[(d < 0) & (d > -0.05)] = c["flash"]
        rgb[d <= -0.05] = c["heat"]

    # --- spent cases, tumbling down the far post on to the stack
    for q in st["cases"]:
        q[1] += step
        if q[1] <= 0:
            continue
        idx, up = st["posts"][q[0]]
        high = 1.0 - 0.32 * q[1] ** 2
        floor = 0.07 * st["stack"][q[0]]
        if high < floor + 0.05:
            st["stack"][q[0]] = min(9, st["stack"][q[0]] + 1)
            q[1] = 99.0
            continue
        long = 0.025 + 0.055 * abs(np.cos(q[1] * 4.5 + q[2]))
        _put(rgb, idx, (np.abs(up - high) < long) * 0.95, c["case"])
    st["cases"] = [q for q in st["cases"] if q[1] < 9][-8:]
    for b in np.flatnonzero(st["stack"]):
        idx, up = st["posts"][b]
        pile = (up < 0.07 * st["stack"][b]) & (up / 0.07 % 1.0 < 0.6)
        _put(rgb, idx, pile * 0.42 * max(0.3, alive), c["case"])

    # --- a drop: fire in a hard shape, and the rest of the frame is dark around it
    if st["boom"] < 4:
        hot, red = _burst(st, (s.drops - 1) % 4, st["boom"], _barrel(guns[0], rings), guns[0])
        rgb *= 0.08 if st["boom"] < 2 else 0.08 + 0.46 * (st["boom"] - 2)
        cool = np.clip((st["boom"] - 1.2) / 1.2, 0, 1)
        rgb[hot] = (1 - cool) * c["flash"] + cool * c["nose"]
        rgb[red] = c["heat"]
    if click:
        rgb[:] = 0
        rgb[st["far"][guns[0]] < 0.34] = 0.45 * c["heat"]
    rgb *= s.light

    # --- the hero: breech, bolt, muzzle
    over = np.zeros(f.cube.n, np.float32)
    ember = np.zeros(f.cube.n, np.float32)
    for shot in st["shots"]:
        b, m, age, big = shot
        shot[2] += step
        idx, along = f.cube.route(b, m)
        head = age / 0.28
        bolt = (along < head) & (along > head - 0.45)
        over[idx] = np.maximum(over[idx], bolt * big)
        if age > 0.2:
            q = age - 0.2
            d = st["far"][m] - np.float32((0.25 + 1.0 * (1 - np.exp(-q / 0.35))) * big * f.knob["blast"])
            fade = np.clip(1.25 - q / 0.9, 0, 1)
            np.maximum(ember, inside(np.abs(d) - 0.11) * fade, out=ember)
            np.maximum(over, inside(d + 0.1) * np.clip(1 - q / 0.3, 0, 1) * big * (st["far"][m] < 0.62), out=over)
    st["shots"] = [q for q in st["shots"] if q[2] < 1.4][-5:]
    for b in np.flatnonzero(st["breech"] > 0.05):
        np.maximum(over, (st["far"][b] < 0.34) * st["breech"][b] * 0.8, out=over)
    on = np.flatnonzero((over > 0) | (ember > 0))
    over, ember = over[on, None], ember[on, None]
    rgb[on] = rgb[on] * (1 - (not click) * 0.8 * np.maximum(over, ember)) + s.hero_light * (not click) * (over * c["flash"] + ember * c["nose"])
