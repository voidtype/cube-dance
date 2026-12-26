"""Maxwell's demon in a wire box. Ember specks and ice specks run about mixed up, and a small white
gate in the middle sorts them: every bass note opens it and one bolt shoots home, forking at each corner.
At the drop the gate is blown out. Everything pours to the wrong side and mixes until the whole box is
lukewarm grey and nearly still, and then the sorting starts again. The second time the box lies on its
side: heat above, cold below, and the gates are on the posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Entropy", "artist": "Disphonia", "bpm": 174, "seconds": 299}
SWATCHES = {"ember": "#ff2a00", "ice": "#18a8ff", "warm": "#7a6248", "gate": "#ffffff"}
N = 34


def setup(cube):
    p = (cube.xyz / np.abs(cube.xyz).max(axis=0)).astype(np.float32)
    at, rng = Place(cube), cube.rng
    routes = {}
    for a in range(3):
        bit = (4, 2, 1)[a]
        for c in range(8):
            if not c & bit:
                routes[a, c] = cube.route(c, c | bit)
    # The way from each gate to every light, along the frame. A gate is halfway along an edge.
    gates = np.zeros((2, 4, 3), np.float32)
    for ax in (0, 1):
        for k, (u, v) in enumerate(((1, 1), (-1, -1), (1, -1), (-1, 1))):
            gates[ax, k, [j for j in range(3) if j != ax]] = u, v
    way = np.abs(p[None, None] - gates[:, :, None]).sum(axis=3)
    flat = np.abs(p).argmin(axis=1)
    along = p[np.arange(cube.n), flat]
    hot = np.arange(N) % 2 == 0
    return {"hero": Hero("bass", 60, 300), "score": Score(), "at": at, "p": p, "routes": routes, "way": way,
            "along": along, "lane": at.edge, "flow": np.where(rng.random(12) < 0.5, 1.0, -1.0)[at.edge] * (0.7 + 0.6 * rng.random(12))[at.edge],
            "dice": rng.random(1024).astype(np.float32), "dice2": rng.random(1024).astype(np.float32),
            "hot": hot, "sign": np.where(rng.random((N, 3)) < 0.5, -1, 1), "axis": rng.integers(0, 3, N),
            "c": rng.uniform(-1, 1, N), "dir": np.where(rng.random(N) < 0.5, -1, 1), "pace": rng.uniform(0.7, 1.3, N),
            "rng": rng, "bolts": [], "shots": 0, "open": np.zeros(4), "mix": 0.0, "kick": 0.0, "slide": 0.0, "tips": 0}


def run_about(st, step, ax, sorting):
    """Specks go along the edges and turn at corners. The gate sends back those already at home."""
    was = st["c"].copy()
    st["c"] = was + st["dir"] * step
    home = np.where(st["hot"], -1, 1) * (1 if ax == 0 else -1)  # hot is left, or above
    if sorting:
        # Away from home a speck is let through, at home it bounces off the shut gate
        back = (st["axis"] == ax) & (np.sign(was) == home) & (np.sign(st["c"]) != home)
        st["dir"][back] *= -1
        st["c"][back] = was[back]
    for i in np.flatnonzero(np.abs(st["c"]) >= 1):
        a, end = st["axis"][i], int(np.sign(st["c"][i]))
        st["sign"][i, a] = end
        lost = sorting and st["sign"][i, ax] != home[i] and a != ax
        b = ax if lost else (a + st["rng"].integers(1, 3)) % 3
        st["axis"][i], st["c"][i], st["dir"][i] = b, st["sign"][i, b], -st["sign"][i, b]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, p, beats = s.ear, st["p"], f.dt / s.span
    if f.discontinuity:
        st["bolts"].clear()
        st["mix"] = 0.0
    alive = min(1.0, 3 * f.energy)
    st["tips"] += s.drop  # each drop after the first lays the box on another side
    ax = 1 if st["tips"] > 0 and st["tips"] % 2 == 0 else 0
    storm = s.storm if s.drops else 0.0
    part = s.scene % 4 if storm > 0.4 else 3
    blown = storm > 0.4 and part < 3
    # Disorder: a sheer cliff at the drop, mixed after 8 bars, one grey warmth after 16, then sorted again
    goal = (0.35, 0.75, 1.0, 0.0)[part] if storm > 0.4 else 0.0
    st["mix"] += (goal - st["mix"]) * (1 - np.exp(-beats / (9.0 if goal else 5.0)))
    if s.drop:
        st["mix"] = 0.0
    mix = st["mix"]
    grey = float(np.clip((mix - 0.6) / 0.35, 0, 1))
    side = p[:, ax] * (1 if ax == 0 else -1)  # below 0 is the hot half
    ember, ice, warm = c["ember"], c["ice"], c["warm"]
    hot, cold = ember + (warm - ember) * grey, ice + (warm - ice) * grey
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.3)
    kick = st["kick"] * s.drive

    # The gas: hard blocks sliding along the edges, each hot or cold
    heat = 1 - 0.72 * grey
    st["slide"] += beats * (0.35 + 1.5 * h.level) * heat
    if storm > 0.03:
        cell = np.floor(st["along"] * 6.5 + st["slide"] * st["flow"]).astype(int) + st["lane"] * 83
        full = st["dice"][cell % 1024] < (0.09 + 0.05 * kick) * (1 - 0.35 * grey)
        is_hot = st["dice2"][cell % 1024] < 0.5 - 0.5 * np.sign(side) * (1 - min(1.0, 1.25 * mix))
        glow = full * storm * alive * (0.62 + 0.3 * kick) * (1 - 0.5 * grey)
        rgb += np.where(is_hot[:, None], hot, cold) * glow[:, None]

    # The specks. Hot ones are quick and short, cold ones slow and long, until they're all the same
    quick = np.where(st["hot"], 1.0 - 0.45 * grey, 0.42 + 0.13 * grey) * st["pace"]
    run_about(st, quick * beats * (0.22 + 0.5 * s.drive * heat + 0.5 * storm * heat), ax, not blown)
    many = int(N * min(1.0, 0.36 + s.opened / 300 + 0.3 * storm))
    if s.drive < 0.5:
        many = int(N * 0.7)
    push = (0.5 + 0.35 * kick + 0.15 * s.storm) * alive * (1 - 0.35 * h.shine * (1 - storm)) * (1 - 0.4 * grey)
    corner = (st["sign"] > 0) @ np.array([4, 2, 1])
    for i in range(many):
        a = st["axis"][i]
        way, far = st["routes"][a, corner[i] & ~(4, 2, 1)[a]]
        half = (0.030 if st["hot"][i] else 0.055) * (1 + 0.5 * kick)
        x = (st["c"][i] + 1) / 2
        lo, hi = np.searchsorted(far, (x - half, x + half))
        rgb[way[lo:hi]] += (hot if st["hot"][i] else cold) * push * 1.3

    # Before a drop the difference piles up: heat and cold fill their own ends towards the gate
    lift = ear.lift * (1 - storm)
    if lift > 0.02:
        filled = (np.abs(side) > 1.02 - 0.5 * lift)
        stripe = np.floor(st["along"] * 6.5).astype(int) % 2 == 0
        rgb += np.where(side[:, None] < 0, ember, ice) * (filled * stripe * lift * 0.42 * alive)[:, None]
    rgb *= s.light

    # The hero: a note opens one gate and a bolt goes through, forking at every corner
    if h.note:
        k = st["shots"] % 4
        st["shots"] += 1
        st["open"][k] = 1.0
        st["bolts"] = st["bolts"][-2:] + [[0.0, k, st["shots"] % 2 == 0, blown, ax]]
    keep = []
    for bolt in st["bolts"]:
        head, k, is_hot, wrong, gate_ax = bolt
        bolt[0] = head = head + beats * ((3.6 if storm > 0.4 else 2.6) * heat)
        if head < 3.7:
            keep.append(bolt)
        for red in ((True, False) if wrong else (is_hot,)):
            path = st["way"][gate_ax, k if red else k ^ 1]
            s2 = p[:, gate_ax] * (1 if gate_ax == 0 else -1)
            there = (s2 > 0) if red == wrong else (s2 < 0)
            tail = 0.34 + 0.32 * h.level
            lit = (path < head) & (path > head - tail) & there
            fade = min(1.0, (3.7 - head) / 1.5)
            col = ((hot if red else cold) * 0.85 + 0.15) * (1 - 0.35 * grey)
            rgb[lit] = np.maximum(rgb[lit], col * max(0.0, fade) * s.hero_light * alive)
    st["bolts"] = keep
    # The gates: two white jaws on each of the four edges, thrown apart by a note, gone while it's blown
    st["open"] *= np.exp(-beats / 0.6)
    shut = 0.0 if blown else 1.0
    for k in range(4):
        gap = 0.02 + 0.16 * st["open"][k]
        path = st["way"][ax, k]
        jaws = (path > gap) & (path < gap + 0.055)
        rgb[jaws] = np.maximum(rgb[jaws], c["gate"] * (0.45 + 0.55 * st["open"][k]) * shut * s.hero_light * alive)
    # The drop itself: the gate goes off as a white sheet each way, with the dark behind it
    if s.since < 1.6:
        r = s.since / 1.5
        wake = np.abs(side) < r - 0.12
        rgb[wake & (s.since < 0.9)] *= 0.25
        sheet = np.abs(np.abs(side) - r) < 0.10
        rgb[sheet] = c["gate"] * (1.0 - 0.3 * r)
