"""A bead curtain across the back-room doorway: hard separate dots of lime and hot tangerine, a string
down every strip of the frame and a dot wherever a string crosses a rail. At first it hangs dead still.
Each 808 leans on it from behind and it bellies out in one big round dent, low down, left, right, where
the beads swell, blaze and spread, then ring back to rest. The snare clacks the tops of the strings pale.
When the bass thins out, strings go missing one by one until little is left hanging. The drop is the hip
that comes through: everything is flung apart round one wide black curve with a hot rim, which swings
from post to post while the beads whip in behind it and tangle. Later drops bring two hips that cross,
one that rolls as it swings, and at the end two at double pace.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hoochie Mama (Instrumental)", "artist": "Live Crew", "bpm": 131.64, "seconds": 179}
SWATCHES = {"lime": "#8cff00", "tangerine": "#ff4a00", "ivory": "#fff0b0"}
KNOBS = {"beads": Knob(1.0, 0.6, 1.5), "sway": Knob(1.0, 0.3, 1.6)}
APART = 0.27  # metres from bead to bead
DENTS = ((0.0, -1.15), (-1.12, -0.5), (1.12, -0.5))  # low in the middle, left, right: across, up
BINS = 48  # slices across the doorway that remember when the hip last went by


def setup(cube):
    at, p = Place(cube), cube.xyz.astype(np.float32)
    x, y, z = p.T
    upright = np.zeros(cube.n, bool)
    deep = np.zeros(cube.n, bool)
    string = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        reach = np.ptp(p[part], axis=0)
        upright[part] = reach[1] >= 0.5 * reach.max()
        deep[part] = reach[2] > max(reach[0], reach[1])
        string[part] = i
    # Across the doorway, as seen from outside whichever face it is, so all four faces play alike
    u = np.where(deep & ~cube.corners, -z * np.sign(x), x * np.sign(z)).astype(np.float32)
    front = (z > 0.9).astype(np.float32)
    # The order strings go missing in, shared out so that no post is ever bare
    order = at.lane * 1.0
    for side in (x > 0) & (z > 0), (x > 0) & (z <= 0), (x <= 0) & (z > 0), (x <= 0) & (z <= 0):
        here = cube.rng.permutation(np.unique(string[side & cube.posts]))
        outer = [abs(z[string == run].mean()) > 1.25 for run in here]  # the ones the crowd sees best
        for rank, i in enumerate(sorted(range(len(here)), key=lambda i: (not outer[i], i))):
            order[string == here[i]] = (rank if rank % 2 == 0 else rank + len(here)) / (2 * len(here))
    return {
        "hero": Hero("bass", 40, 180), "score": Score(fade=False), "at": at,
        "u": u, "y": y, "upright": upright, "along": np.where(upright, y, u).astype(np.float32),
        "string": string, "lane": at.lane.astype(np.float32), "order": order.astype(np.float32), "front": front,
        "slice": np.clip(((u + 1.35) / 2.7 * BINS).astype(int), 0, BINS - 1),
        "high": np.clip((y - 0.3) / 0.4, 0, 1),
        "hash": cube.rng.permutation(64).astype(np.float32) / 64,
        **fresh(),
    }


def fresh():
    return {"lean": np.zeros(3), "speed": np.zeros(3), "slot": 0, "env": 0.0, "quick": 0.0, "full": 1e-3,
            "thin": 0.0, "since": 999.0, "drops": 0, "party": 0.0, "in": False, "hip": 0.0, "hipspeed": 0.0,
            "side": 1.0, "steps": 0, "fling": 0.0, "clack": 0.0, "clacked": 9.0, "odd": 0,
            "went": np.full(BINS, 9.0), "awake": 0.0, "kicked": 9.0, "sparse": 0.0, "roll": 0.0}


def follow(f, st, s, h, beats):
    """The bass alone says where this song is: it thins for eight bars before each drop."""
    dt, w = f.dt, f.audio.wave
    low = f.audio.bass * 0.3
    if w is not None and len(w) >= 32:
        c = np.cumsum(np.asarray(w).mean(axis=1), dtype=np.float64)
        low = float(np.sqrt(np.square((c[12:] - c[:-12]) / 12).mean()))
    st["env"] += (low - st["env"]) * (1 - np.exp(-dt / 1.6))
    st["quick"] += (low - st["quick"]) * (1 - np.exp(-dt / 0.16))
    st["full"] = max(st["env"], st["full"] * np.exp(-dt / 300), 0.02)
    weight = st["env"] / st["full"]
    st["thin"] = min(st["thin"] + beats, 40.0) if weight < 0.84 else max(0.0, st["thin"] - beats)
    st["since"] += beats
    if st["since"] > 16 and (s.drop or st["thin"] > 8 and st["quick"] > 1.2 * st["full"]):
        st.update(since=0.0, thin=0.0, fling=1.0, hip=0.0, hipspeed=0.0, steps=0)
        st["in"] = True
        st["drops"] += 1
        st["went"][:] = 0.0
    if st["since"] > 16 and weight < 0.7:
        st["in"] = False
    return weight


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(fresh())
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    span = s.span
    while span < 0.33:
        span *= 2
    while span > 0.7:
        span /= 2
    beats = dt / span
    follow(f, st, s, h, beats)
    u, y, along = st["u"], st["y"], st["along"]
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, up, down=None):  # in beats
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    if ear.rumble > 0.35 and st["quick"] > 0.4 * st["full"] and st["full"] > 0.1:
        st["awake"] = 1.0  # the 808 has turned up
    ease("party", float(st["in"]), 0.08, 1.5)
    ease("sparse", np.clip((st["thin"] - 4) / 22, 0, 1), 1.0, 0.3)
    party, sparse, awake = st["party"], st["sparse"], st["awake"]
    st["fling"] *= np.exp(-beats / 1.3)

    # --- the 808 leans on the curtain ---------------------------------------------------------
    st["kicked"] += beats
    if (ear.kick or h.note) and st["kicked"] > 0.6:
        st["kicked"] = 0.0
        st["slot"] = (st["slot"] + 1) % 3
        st["speed"][st["slot"]] += 5.0
    goal = np.zeros(3)
    goal[st["slot"]] = awake * min(1.0, 1.15 * st["quick"] / st["full"])
    for _ in range(2):  # strings have weight: they ring as they settle
        pull = 6.5 ** 2 * (goal - st["lean"]) - 4.2 * st["speed"]
        st["speed"] = st["speed"] + pull * beats / 2
        st["lean"] = np.clip(st["lean"] + st["speed"] * beats / 2, -0.6, 1.3)

    # --- the snare clacks the tops together ---------------------------------------------------
    st["clacked"] += beats
    st["clack"] *= np.exp(-beats / 0.35)
    if ear.snap and st["clacked"] > 0.8:
        st["clacked"], st["clack"] = 0.0, awake
        st["odd"] ^= 1

    # --- the hip ------------------------------------------------------------------------------
    kind = (st["drops"] - 1) % 4 if st["drops"] else 0
    pace = 1 if kind == 3 or st["since"] > 16 and kind != 1 else 2  # beats from post to post
    if ear.beat:
        st["steps"] += 1
        if st["steps"] % pace == 0:
            st["side"] *= -1
    pair = kind in (1, 3)
    swing = st["side"] * (0.86 if pair else 1.08) * f.knob["sway"]
    for _ in range(2):
        st["hipspeed"] += (5.2 ** 2 * (swing - st["hip"]) - 6.0 * st["hipspeed"]) * beats / 2
        st["hip"] += st["hipspeed"] * beats / 2
    st["went"] += beats

    push = np.zeros_like(u)
    glow = np.zeros_like(u)
    for (cu, cy), a in zip(DENTS, st["lean"]):
        if abs(a) < 0.02:
            continue
        a = float(a) * (1 - 0.75 * party)
        du, dy = u - cu, y - cy
        r = np.sqrt(du * du + dy * dy)
        size = (0.98 - 0.36 * sparse) * f.size
        away = np.where(st["upright"], dy, du)
        push += 0.42 * a * away * np.exp(-np.square(r / size))
        glow = np.maximum(glow, np.clip((size * min(1.0, abs(a)) - r) * 14, 0, 1) * min(1.0, 1.4 * abs(a)))

    hole = rim = tangle = 0.0
    if party > 0.02:
        # A waist above, wide hips below, leaning the way it swings
        st["roll"] += beats * np.pi / 2 if kind == 2 else 0.0
        lift = 0.45 * np.sin(st["roll"]) if kind == 2 else 0.0
        wide = 0.26 + 0.36 * np.exp(-np.square((y + 0.75 - lift) / 0.62)) + 0.10 * np.clip(y - 0.6, 0, 1)
        wide = wide * (0.8 if pair else 1.0) * min(1.0, 0.25 + 3 * st["since"])
        bend = -0.10 * st["hipspeed"] / 3 * y
        gap = np.abs(u - st["hip"] - bend) - wide
        lead = u - st["hip"]
        if pair:
            other = np.abs(u + st["hip"] + bend) - wide
            lead = np.where(other < gap, u + st["hip"], lead)
            gap = np.minimum(gap, other)
        middle = (np.arange(BINS) + 0.5) / BINS * 2.7 - 1.35
        near = np.abs(middle - st["hip"]) < 0.35
        if pair:
            near |= np.abs(middle + st["hip"]) < 0.35
        st["went"][near] = 0.0
        hole = np.clip(0.5 - gap * 25, 0, 1) * party
        rim = np.clip((0.30 - gap) * 20, 0, 1) * (1 - np.clip(0.5 - gap * 25, 0, 1)) * party
        tangle = np.exp(-st["went"] / 1.1)[st["slice"]] * party
        aside = np.where(st["upright"], 0.0, np.sign(lead))
        push += party * 0.20 * aside * np.exp(-np.maximum(gap, 0) / 0.3)
        push += tangle * 0.20 * np.sin(6.283 * st["lane"] + 7.0 * st["since"] % 6.283)
        push += st["fling"] * 0.5 * np.where(st["upright"], y, u) * (0.5 + st["lane"])

    # --- the beads ----------------------------------------------------------------------------
    place = (along - push) / APART + np.where(st["upright"], 0.5 * (st["string"] % 2), 0.0)
    count = np.round(place)
    off = np.abs(place - count)
    number = count.astype(int)
    # Each strip of a post is one string. On a rail every dot belongs to a string of its own.
    odd = np.where(st["upright"], st["string"], number) % 2
    order = np.where(st["upright"], st["order"], st["hash"][number % 64] * (1 - 0.25 * st["front"]))
    hangs = order < (1 - 0.62 * sparse) * (0.45 + 0.55 * awake) + 0.02
    clack = st["clack"] * st["high"] * (odd == st["odd"]) * (1 - 0.6 * party)
    fat = 0.125 + 0.02 * awake + 0.20 * glow + 0.10 * clack + party * (0.09 + 0.05 * tangle + 0.08 * st["fling"])
    bead = np.clip((fat * f.knob["beads"] - off) * 14, 0, 1)
    quiet = (0.36 + 0.16 * awake * (1 - sparse)) * (0.6 + 0.4 * st["front"])
    power = quiet + (1.0 - quiet) * glow * (1 - 0.35 * sparse)
    power = power * (1 - party) + party * (0.72 + 0.14 * ear.thump + 0.28 * tangle + 0.25 * glow + 0.3 * st["fling"])
    power = np.where(hangs, power, 0.75 * glow * (glow > 0.5) * (order < 0.8))
    shine = bead * np.minimum(1.0, power + clack) * (1 - hole) * (0.35 + 0.65 * alive)
    swap = (int(st["since"]) // 16 % 2) if party > 0.5 else 0  # halfway, the two colours change strings
    lime = (odd ^ swap) == 0
    pale = np.clip(0.75 * clack, 0, 1) * bead
    for j in range(3):
        tone = np.where(lime, c["lime"][j], c["tangerine"][j])
        tone = tone + (c["ivory"][j] - tone) * pale
        light = tone * shine
        if party > 0.02:  # the rim: beads crushed together against the hip
            edge = c["tangerine"][j] * 0.6 + c["ivory"][j] * 0.4
            light = light * (1 - rim) + edge * rim * alive
        rgb[:, j] += light
