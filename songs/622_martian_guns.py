"""A pressurised hut on Jupiter, shot at from Mars. Thick cream and ochre storm belts slide past the
windows, each at its own height and against its neighbour, with black sky between them. Every stab of the
synth is a rust-red bolt that crosses the room in a straight line and punches a clean round hole in the
weather where it goes in and where it comes out; the hole glows at the rim and slowly closes. In the
quiet part the belts thin to threads and a small moon crosses. At the drop the Great Red Spot rolls into
the wall: a hard red oval that pushes the belts apart as it goes round, while they shear in opposite
directions. The second drop brings its twin, rolling the other way."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob

API = 1
SONG = {"title": "Jupiter Room - Martian Assault Mix", "artist": "Digitalism", "bpm": 124.98, "seconds": 303}
SWATCHES = {"cream": "#ffd9a0", "ochre": "#e0700c", "rust": "#ff2408", "spot": "#d01004", "moon": "#9fd8ff"}
KNOBS = {"wind": Knob(1.0, 0.2, 2.5), "bolts": Knob(1.0, 0, 1.5)}
BELTS = 5


def setup(cube):
    g = Place(cube)
    rng = cube.rng
    belt = np.clip(((g.y + 1) / 2 * BELTS).astype(int), 0, BELTS - 1)
    # each belt is a loop of long clouds with hard ends: 256 cells round the cube
    loops = np.zeros((BELTS, 256), np.float32)
    for row in loops:
        at = int(rng.integers(256))
        for _ in range(3):
            long = int(rng.integers(38, 58))
            row[(at + np.arange(long)) % 256] = rng.uniform(0.7, 1.0)
            at += long + int(rng.integers(30, 46))
    return {"hero": Hero("stab", 350, 2000), "score": Score(), "at": g, "axes": tuple(np.array(cube.xyz.T, np.float32)), "xyz": np.asarray(cube.xyz, np.float32),
            "belt": belt, "loops": loops, "slide": np.zeros(BELTS), "pace": rng.uniform(0.7, 1.4, BELTS) * np.where(np.arange(BELTS) % 2, 1, -1),
            "side": np.where(belt % 2, 1.0, 0.0).astype(np.float32),
            "bolts": [], "holes": [], "roll": 0.1, "came": 0.0, "hit": 0.0, "thin": 0.0, "shot": 0}




def render(f, rgb):
    st, c, g, k = f.state, f.colour, f.state["at"], f.knob
    h, xyz = st["hero"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["bolts"].clear(), st["holes"].clear()
    st["hit"] = 1.0 if ear.beat else st["hit"] * np.exp(-step / 0.35)
    storm = s.storm if s.drops else 0.0
    st["thin"] += (float(s.drive < 0.5) - st["thin"]) * (1 - np.exp(-step / 2))
    if s.drop:
        st["came"], st["roll"] = 0.5, 0.17
    st["came"] = min(1.0, st["came"] + step / 0.8) if storm > 0.3 else max(0.0, st["came"] - step / 4)

    # --- the belts: two of the five at a time in the intro, three in the storm
    shear = 1 + 3.2 * storm + 2.5 * np.exp(-s.since / 3)
    st["slide"] += step * st["pace"] * 0.020 * shear * k["wind"]
    act = s.scene % 3
    seen = np.zeros(BELTS, np.float32)
    order = [3, 1, 4, 0, 2]
    many = 2 if storm < 0.3 else 3
    seen[[order[(j + (0 if storm > 0.3 else ear.beats // 32)) % BELTS] for j in range(many)]] = 1
    if storm > 0.3 and act == 1:
        seen[:] = [1, 0, 1, 0, 1]
    yy = (g.y + 1) / 2 * BELTS
    spots = []
    if st["came"] > 0:
        st["roll"] += step / 16
        spots = [(st["roll"], 0.05)]
        if s.drops > 1:
            spots.append((0.5 - st["roll"] * 1.0, -0.15 if act else 0.05))
    # the spot shoulders the weather aside
    red = np.zeros(f.cube.n, np.float32)
    lip = np.zeros(f.cube.n, np.float32)
    for at, high in spots:
        off = (g.around - at + 0.5) % 1.0 - 0.5
        size = st["came"] * (1 + 0.10 * st["hit"])
        far = np.sqrt(np.square(off / (0.165 * size + 1e-3)) + np.square((g.y - high) / (0.80 * size + 1e-3)))
        red = np.maximum(red, (far < 1).astype(np.float32) * np.where((far > 0.30) & (far < 0.52), 0.12, 1.0))
        lip = np.maximum(lip, (np.abs(far - 1.13) < 0.10).astype(np.float32))
        yy = yy + np.clip(1.9 - far, 0, 1) * np.sign(g.y - high) * -1.2
    belt = np.clip(yy.astype(int), 0, BELTS - 1)
    cell = ((g.around + st["slide"][belt]) * 256).astype(int) % 256
    cloud = st["loops"][belt, cell] * seen[belt]
    inner = np.abs(yy % 1 - 0.5)
    cloud = cloud * (inner < 0.38 - 0.23 * st["thin"])
    # --- holes shot in it
    x, y, z = st["axes"]
    keep = np.ones(f.cube.n, np.float32)
    rim = np.zeros(f.cube.n, np.float32)
    for hole in st["holes"]:
        hole[1] += step
    st["holes"] = [q for q in st["holes"][-4:] if q[1] < 6]
    for where, age, wide in st["holes"]:
        gap = np.sqrt((x - where[0]) ** 2 + (y - where[1]) ** 2 + (z - where[2]) ** 2)
        r = wide * min(1.0, age / 0.15) * (1 - max(0.0, age - 3) / 3)
        keep *= gap > r
        rim = np.maximum(rim, (np.abs(gap - r) < 0.055) * np.exp(-age / 1.3))
    cloud = cloud * keep * (1 - (red > 0)) * (1 - lip)
    push = (0.42 + 0.30 * st["hit"] * s.drive) * (1 - 0.35 * h.shine) * alive
    odd = belt % 2 > 0
    rgb += c["cream"] * (cloud * odd * push)[:, None] + c["ochre"] * (cloud * ~odd * push * 1.25)[:, None]
    if spots:
        rgb += c["spot"] * (red * keep * (0.75 + 0.5 * st["hit"]))[:, None]
        rgb += c["cream"] * (lip * keep * 0.85)[:, None]
    # a small cold moon crosses the roof in the quiet
    if st["thin"] > 0.05 and s.calm > 4:
        t = (s.calm % 32) / 32 * 2 - 1
        moon = np.square(xyz[:, 0] - 1.7 * t) + np.square(xyz[:, 1] - 1.2) + np.square(xyz[:, 2] - 1.2 + 0.8 * t * t) < 0.30 ** 2
        rgb[moon] = c["moon"] * (0.9 * st["thin"] * alive)
    rgb[rgb.max(axis=1) < 0.02] = 0
    rgb *= s.light

    # --- the guns of Mars: they fire from one red corner of the sky at a time
    if h.note and (not st["bolts"] or h.since == 0):
        rng = f.cube.rng
        a = int(rng.integers(8)) if not st["shot"] % 4 else st.get("gun", 5)
        st["gun"] = a
        st["shot"] += 1
        # aimed so that it leaves through a truss and not through a window
        axis, far = int(rng.integers(3)), -f.cube.corner_xyz[a].astype(float)
        start = f.cube.corner_xyz[a].astype(float)
        far[axis] *= rng.uniform(-0.7, 0.7)
        st["bolts"] = st["bolts"][-1:] + [[0.0, start, far, False]]
        st["holes"].append([start.astype(np.float32), 0.0, 0.34])
    alive_bolts = []
    for bolt in st["bolts"]:
        bolt[0] += step / 0.4
        t, a, b = bolt[0], bolt[1], bolt[2]
        if t < 1.0:
            # the shot: a thick streak along the frame, nearest edge to the straight line
            way = (b - a) / np.linalg.norm(b - a)
            rel = xyz - a.astype(np.float32)
            on = rel @ way.astype(np.float32)
            wide = np.sqrt(np.maximum(np.square(rel).sum(axis=1) - on * on, 0))
            head = t * np.linalg.norm(b - a)
            streak = (wide < 0.42) & (on < head) & (on > head - 1.1)
            rgb += c["rust"] * (streak * 1.3 * k["bolts"] * s.hero_light)[:, None]
        elif not bolt[3]:
            bolt[3] = True
            st["holes"].append([b.astype(np.float32), 0.0, 0.52])
        if t < 4:
            # the impact burns white-hot, then red
            near = np.square(xyz - b.astype(np.float32)).sum(axis=1)
            burn = (near < 0.40 ** 2) * (np.exp(-(t - 1) / 0.8) if t > 1 else 0)
            rgb += (c["rust"] + c["cream"] * (0.8 * (t < 1.6))) * (burn * 1.2 * k["bolts"] * s.hero_light)[:, None]
            alive_bolts.append(bolt)
    st["bolts"] = alive_bolts
    rgb += c["rust"] * (rim * 1.2 * s.hero_light)[:, None]
