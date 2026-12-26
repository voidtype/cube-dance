"""A tommy gun through a tin wall. The frame is a dark sheet of tin. Every brrrap stitches one ragged row of holes along
an edge, white-hot as the rounds go in, cooling through torn orange to nothing. No two holes are the same size.

As the music sucks in before a drop everything goes black for a beat, and then the tin itself slams on: solid cold steel over two whole faces
with its bullet holes black, until it tears loose and slides off one side with its holes still in it. While the guns are
going a new sheet goes up every eight bars, on the other side, and in between each kick rings one of the two front posts
like struck tin. From the second drop the room behind is on fire: the sheets are red hot and the frame smoulders, solid red
from the floor up, with the white-hot rows still stitching over it."""
import numpy as np
from cube_dance.program import Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "03. Tsuruda - Brrrap!!", "artist": "", "bpm": 146.0, "seconds": 218}
SWATCHES = {"hot": "#fff3dc", "torn": "#ff5a00", "steel": "#5c9cf0", "fire": "#ff1a00"}
PADS = {"burst": Pad("fire", "torn"), "new wall": Pad("fire", "steel")}
EACH = 9  # holes along one edge


def setup(cube):
    rng = cube.rng
    xyz = np.asarray(cube.xyz)
    axis = np.abs(xyz).argmin(axis=1)
    rest = np.array([(1, 2), (0, 2), (0, 1)])[axis]
    row = np.arange(cube.n)
    along = xyz[row, axis]
    one, two = xyz[row, rest[:, 0]], xyz[row, rest[:, 1]]
    edge = axis * 4 + (one > 0) * 2 + (two > 0)
    across = (np.abs(one) - 1.15 + np.abs(two) - 1.15) / 0.36
    # ragged: some gaps are four times others, and so are the holes
    gaps = rng.uniform(0.35, 1.5, (12, EACH + 1)).cumsum(axis=1)
    spots = -1.25 + 2.5 * gaps[:, :EACH] / gaps[:, EACH:]
    slant = rng.uniform(-0.07, 0.07, (12, EACH))
    gap = np.abs(along[:, None] - spots[edge] - slant[edge] * across[:, None])
    near = gap.argmin(axis=1)
    gap = gap[row, near]
    hole = edge * EACH + near
    lane = np.zeros(cube.n)
    for part in cube.runs:
        lane[part] = rng.random()
    size = rng.uniform(0.04, 0.14, 12 * EACH)[hole] * (0.75 + 0.5 * lane)
    # the holes in order from every corner, along every edge that leaves it
    ways = np.zeros((8, 3, EACH), int)
    for c in range(8):
        up = [bool(c & b) for b in (4, 2, 1)]
        for a in range(3):
            o = [k for k in range(3) if k != a]
            ids = (a * 4 + up[o[0]] * 2 + up[o[1]]) * EACH + np.arange(EACH)
            ways[c, a] = ids[::-1] if up[a] else ids
    far = np.linalg.norm(xyz[:, None] - np.asarray(cube.corner_xyz)[None] * 1.15 / 1.3, axis=2)
    spikes = np.stack([np.clip(1.5 - 1.5 * far[:, c] / (0.25 + 0.75 * lane ** 2), 0, 1) for c in range(8)])
    # bullet holes in a loose sheet: a ragged strip of tin 12 m long, read off at 2 cm steps
    strip = np.ones(600, np.float32)
    at = 6
    while at < 590:
        wide = int(rng.integers(4, 13))
        strip[at:at + wide] = 0
        at += wide + int(rng.integers(22, 62))
    x, y, z = xyz.T.astype(np.float32)
    post = np.flatnonzero((np.abs(x) > 0.94) & (np.abs(z) > 0.94))
    return {
        "hero": Hero("stab", 250, 2000), "score": Score(), "rng": rng, "x": x, "y": y, "z": z,
        "hole": hole, "cut": np.clip(1.5 - gap / size, 0, 1).astype(np.float32),
        "lip": (np.clip(1.6 - gap / (size + 0.04), 0, 1) * (gap > size)).astype(np.float32),
        "ways": ways, "spikes": spikes.astype(np.float32), "strip": strip, "off": (lane * 0.05).astype(np.float32),
        "front": np.flatnonzero(z > 0.94), "sides": (np.flatnonzero((x < -0.94) & (z <= 0.94)), np.flatnonzero((x > 0.94) & (z <= 0.94))),
        "wing": (np.flatnonzero((z > 0.94) & (x < -0.94)), np.flatnonzero((z > 0.94) & (x > 0.94))),
        "coals": np.flatnonzero(((np.abs(x) > 0.94) & (np.abs(z) > 0.94)) | ((y < -0.94) & (z > 0.94))), "post": post,
        "open": np.zeros(12 * EACH), "heat": np.zeros(12 * EACH), "queue": [], "wait": 9.0, "idle": 9.0,
        "sheet": 99.0, "side": 1, "flash": np.zeros(8), "walls": 0, "fire": False, "old": 0.0, "peak": 0.0, "test": False, "most": 1e-4, "bare": 0.0, "age": 0.0,
        "fast": 0.0, "slow": 0.0, "loud": 1e-4, "shots": 0, "clang": 0.0, "ring": [0.0, 0.0],
        "kicks": 0, "creep": 0.0,
    }


def shoot(s, length, wide=False):
    """Queue one row: out of a corner along one edge, then on round the next corner. Mostly across the front."""
    rng = s["rng"]
    s["shots"] += 1
    start = (5, 3, 1, 7)[s["shots"] % 4]
    first = s["shots"] // 4 % 2
    turn = 1 - first
    if wide:
        start, turn = int(rng.integers(0, 8)), 2
    far = start ^ (4, 2, 1)[first]
    path = np.concatenate((s["ways"][start, first], s["ways"][far, turn]))
    skip = int(rng.integers(0, 3))
    s["queue"].append([0.0, 0, path[skip:skip + length]])
    s["queue"] = s["queue"][-6:]
    s["flash"][start] = 1.0


def listen(st, f, beats):
    """The very low end is what makes a drop here. Returns True as it lands, and how far the lights stay up."""
    a = f.audio
    st["age"] += f.dt
    st["bare"] += beats
    low = loud = float(a.bass)
    if a.wave is not None and len(a.wave) >= 64:
        mono = np.asarray(a.wave).mean(axis=1)
        low = float(np.sqrt(np.square(np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)[7:32])).sum())) / len(mono)
        loud = float(np.sqrt(np.square(mono).mean()))
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-beats / 0.15))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-beats / 2.5))
    st["loud"] = max(st["slow"], st["loud"] * np.exp(-f.dt / 200))
    before = st["most"]
    st["most"] = max(low, st["most"] * np.exp(-f.dt / 200))
    st["peak"] = max(st["peak"], low)
    lands, lamp = False, 1.0
    if st["bare"] > 12 and st["age"] > 10 and st["slow"] > 0.3 * st["loud"]:  # it's sucking in: a gap means black
        lamp = float(np.clip((st["fast"] / st["slow"] - 0.60) / 0.2, 0, 1))
    if low > 0.42 * st["most"] and low > 1e-3:
        lands = st["bare"] > 12 and st["age"] > 10 and f.energy > 0.1
        if lands and st["bare"] > 24:
            st.update(test=True, old=before, peak=low)
        st["bare"] = 0.0
    return lands, lamp


def tin(st, idx, along, moved):
    """A loose sheet's own holes, which go with it."""
    where = ((along - moved + st["off"][idx]) * 50 + 250).astype(np.int32)
    return st["strip"][np.clip(where, 0, 599)]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["open"][:] = st["heat"][:] = 0
        st["flash"][:] = 0
        st.update(queue=[], sheet=99.0, clang=0.0, idle=9.0, ring=[0.0, 0.0], walls=0, fire=False, test=False, bare=0.0, age=0.0, fast=0.0, slow=0.0, most=1e-4, loud=1e-4)
    lands, lamp = listen(st, f, beats)
    alive = 0.4 + 0.6 * min(1.0, 3 * f.energy)
    busy = s.drive > 0.5
    storm = st["walls"] > 0 and busy
    late = bool(f.track and (f.track.progress or 0) > 0.66)  # joined after the second drop
    # The first big drop brings a kick heavier than anything before it. When a long wait ends in one we already know,
    # that's the second drop, and the room is on fire
    if st["test"] and st["sheet"] + beats > 0.15 and not lands:
        st.update(test=False, fire=st["fire"] or st["peak"] < 1.7 * st["old"])
    burning = st["fire"] or late
    st["heat"] *= np.exp(-beats / (0.6 if st["fire"] else 1.3))
    st["open"] *= np.exp(-beats / (2.6 if busy else 1.6))
    st["flash"] *= np.exp(-beats / 0.35)
    st["wait"] += beats
    st["idle"] += beats

    # --- a sheet: slammed on, held, then off it slides. Another every eight bars
    st["sheet"] = age = min(99.0, st["sheet"] + beats)
    if lands or storm and age >= 32 and ear.beat or f.pad["new wall"].pressed:
        st.update(sheet=0.0, side=1 - st["side"], walls=st["walls"] + 1, queue=[])
        st["open"][:] = st["heat"][:] = 0
        age, lamp = 0.0, 1.0
    if age - beats < 7.6 <= age:
        st["clang"] = 1.0

    # --- the gun: one row at a time in the verses, two at once when it's going off
    if f.pad["burst"].pressed or (h.note or ear.snap) and st["wait"] > (1.4 if storm else 1.9):
        st.update(wait=0.0, idle=0.0)
        shoot(st, 15 if storm else 9)
        if storm:
            shoot(st, 14, wide=st["shots"] % 3 == 0)
    elif st["idle"] > 4:  # somebody is always in there
        st.update(wait=0.0, idle=0.0)
        shoot(st, 9)
    for row in st["queue"]:
        row[0] += beats * 8  # eight rounds a beat
        upto = min(int(row[0]) + 1, len(row[2]))
        new = row[2][row[1]:upto]
        st["open"][new] = 1.0
        st["heat"][new] = 1.0
        row[1] = upto
    st["queue"] = [row for row in st["queue"] if row[1] < len(row[2])]

    # --- the room is on fire: solid red from the floor up, breathing with the bass
    if burning and busy:
        idx = st["coals"]
        st["creep"] = (st["creep"] + beats / 16) % 1
        x, y, z = st["x"][idx], st["y"][idx], st["z"][idx]
        top = 0.10 + 0.45 * ear.rumble + 0.45 * np.sin(2 * np.pi * (st["creep"] + 0.21 * x - 0.13 * z))
        coal = np.clip((top - y) / 0.05, 0, 1) * (0.62 + 0.34 * ear.thump) * np.where(z > 0, 1.0, 0.6)
        rgb[idx] += c["fire"] * (coal * alive)[:, None].astype(np.float32)

    # --- each kick rings one of the two front posts like struck tin
    if ear.kick and busy:
        st["kicks"] += 1
        st["ring"][st["kicks"] % 2] = 1.0
    for k in (0, 1):
        st["ring"][k] *= float(np.exp(-beats / 0.9))
        if st["ring"][k] > 0.05 and age > 4 and not burning:
            idx = st["wing"][k]
            rgb[idx] += c["steel"] * ((0.75 if storm else 0.42) * st["ring"][k] * tin(st, idx, st["y"][idx], 0.0) * alive)[:, None]

    # --- the holes, cooling
    hole, heat = st["hole"], st["heat"]
    glow = (st["open"] * (0.62 + 0.25 * ear.thump * s.drive) * (1 - heat))[hole] * st["cut"]
    rgb += (glow * alive * (0.3 if burning else 1.0))[:, None] * c["torn"]

    # --- the sheet itself, over everything
    if age < 7.6:
        slid = max(0.0, age - 4.0) / 3.6
        moved = 3.6 * slid * slid
        way = 1 if st["side"] else -1
        metal, rim = (c["fire"], c["torn"]) if burning else (c["steel"], c["hot"])
        if age < 0.2:  # white hot as it hits
            metal = c["hot"]
        slam = 0.72 + 0.28 * np.exp(-age / 0.6) + 0.10 * ear.thump
        for idx, across in ((st["front"], st["x"][st["front"]] * way), (st["sides"][st["side"]], -st["z"][st["sides"][st["side"]]])):
            y = st["y"][idx]
            inside = across - (0.30 * min(1.0, 4 * slid)) * y + 1.62 - moved - (0.32 if slid == 0 else 0)
            if slid == 0:
                inside = np.full(len(idx), 1.0, np.float32)
            posts = np.abs(across) > 0.94
            holes = np.where(posts, tin(st, idx, y, -0.3 * moved), tin(st, idx, across, moved))
            on = inside > 0
            rgb[idx[on]] = metal * (slam * alive * holes[on])[:, None].astype(np.float32)
            torn = on & (inside < 0.10) & (slid > 0)
            rgb[idx[torn]] = rim
    st["clang"] *= np.exp(-beats / 0.6)
    if st["clang"] > 0.03:  # and it lands beside the cube
        rgb[st["sides"][st["side"]]] += (c["fire"] if burning else c["steel"]) * float(0.5 * st["clang"])

    # --- the rounds going in, and the muzzle
    hot = heat[hole]
    rgb += (hot * st["cut"])[:, None] * c["hot"] + (0.8 * hot * hot * st["lip"])[:, None] * c["torn"]
    if st["flash"].max() > 0.03:
        burst = (st["flash"] * (0.9 if storm else 0.5)) @ st["spikes"]
        rgb += burst[:, None] * c["torn"] + (0.5 * burst * burst)[:, None] * c["hot"]
    rgb *= lamp
    np.clip(rgb, 0, 1, out=rgb)
