"""The frog-jumping contest, and the stranger who fed one frog a bellyful of lead shot. A moss green lump squats
behind a chalk line and throbs to the boogie, heaving its shoulders on the backbeat and never leaving the floor, with a
dull grey weight glowing in its belly. The swamp brown one takes huge arcs up a post, over the top and down the next. The
guitar is a long pink tongue that darts up the front post after a fly. At the drop the shot rattles out over the floor and
the green one goes off like a cork, up the front and clean over the back rail, and from then on it leaps against the brown."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bullfrog Blues", "artist": "Canned Heat", "bpm": 151.76, "seconds": 137}
SWATCHES = {"moss": "#3fd41c", "pond": "#0a5a2c", "swamp": "#c8580a", "mud": "#6a2503", "lead": "#8f9bb0",
            "chalk": "#fff6e0", "tongue": "#ff2f78"}
RING = (1, 5, 4, 0)  # floor corners: front left, front right, back right, back left
SHOT = 44


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz
    # Four leaps, one for each side: how far along each light is, and how close to the frog's path
    u = np.linspace(0, 1, 33)
    when, near = [], []
    for k in range(4):
        a, b = cube.corner_xyz[RING[k]], cube.corner_xyz[RING[(k + 1) % 4]]
        path = a + (b - a) * ((1 - np.cos(np.pi * u)) / 2)[:, None]
        path[:, 1] = -1.3 + 2.6 * np.minimum(1, 1.35 * np.sin(np.pi * u))
        gap = np.linalg.norm(xyz[:, None] - path[None], axis=2)
        when.append(u[gap.argmin(axis=1)].astype(np.float32))
        near.append(np.clip((0.62 - gap.min(axis=1)) * 8, 0, 1).astype(np.float32))
    up, z01 = at.up, (at.z + 1) / 2
    # The way over the back rail: up the front, along the top, down the back
    over = np.where(at.z > 0.8, up, np.where(up > 0.85, 1 + (1 - z01), np.where(at.z < -0.8, 2 + (1 - up), 3.0)))
    # The tongue goes up the front left post, then along the top. Its twin does the same behind.
    lick = np.full(cube.n, 9.0)
    for sx, sz in ((-1, 1), (1, -1)):
        side = at.z * sz > 0.86
        post = side & (at.x * sx > 0.86)
        rail = side & (up > 0.93) & ~post
        lick[post] = up[post]
        lick[rail] = 1 + (1 - at.x[rail] * sx) / 2
    floor = up < 0.07
    lap = (np.arctan2(at.z, at.x) / (2 * np.pi) % 1.0 * 160).astype(int) % 160
    # Distances from the two squatting corners, flat and upward, and from each floor corner
    c = cube.corner_xyz
    flat = np.minimum(*(np.hypot(xyz[:, 0] - c[i][0], xyz[:, 2] - c[i][2]) for i in (1, 4)))
    pads = [np.minimum(np.linalg.norm(xyz - c[RING[k]], axis=1), np.linalg.norm(xyz - c[RING[(k + 2) % 4]], axis=1)) for k in range(2)]
    small = lambda v: v.astype(np.float32)
    over, lick, flat, pads = small(over), small(lick), small(flat), [small(p) for p in pads]
    return {"hero": Hero("lead", 300, 1150), "score": Score(), "at": at, "when": when, "near": near, "over": over,
            "lick": lick, "floor": floor, "lap": lap, "flat": flat, "high": small(xyz[:, 1] + 1.3), "low": small(np.clip(1.15 - 5 * up, 0, 1)), "dash": floor & (at.z > 0.9) & (np.sin(at.x * 34) > -0.55), "pads": pads,
            "leaps": [], "rings": [], "step": 0, "heave": 0.0, "tongue": 0.0, "reach": 1.0,
            "shot": cube.rng.random(SHOT) * 160, "speed": np.zeros(SHOT), "loose": 0.0, "cork": 9.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, at = s.ear, dt / s.span, st["at"]
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["leaps"], st["rings"], st["cork"], st["loose"] = [], [], 9.0, 0.0
    wild = s.storm > 0.4 and s.drops > 0

    def add(name, v):
        i = np.flatnonzero(v > 0.004)
        rgb[i] += np.multiply.outer(np.asarray(v[i], np.float32), c[name])

    # --- what the frogs do
    if ear.beat and alive > 0.3:
        n = st["step"] = st["step"] + 1
        if n % 2 == 0 and s.drive > 0.25:
            face, back = ((0, True), (0, False), (1, False), (1, True))[n // 2 % 4]
            st["leaps"].append([0.0, face, back, "swamp"])
        elif wild:  # emptied of lead, the green one jumps on the beats between, on the side the brown one isn't
            face, back = ((1, True), (1, False), (0, False), (0, True))[n // 2 % 4]
            st["leaps"].append([0.0, face, back, "moss"])
    if s.drop or wild and s.drops > 1 and ear.beat and st["step"] % 16 == 0:
        st["cork"] = 0.0
    if s.drop or wild and ear.kick:
        st["speed"] = f.cube.rng.normal(0, 26 if s.drop else 15, SHOT)
        st["loose"] = 1.0
    st["cork"] += beats
    st["loose"] *= np.exp(-beats / 6)
    st["speed"] *= np.exp(-beats / 1.6)
    st["shot"] = (st["shot"] + st["speed"] * beats) % 160
    st["heave"] = 1.0 if ear.snap else st["heave"] * np.exp(-beats / 0.8)

    # --- the pond, with a ring from every landing
    low = st["low"]
    add("pond", low * (0.10 + 0.14 * ear.rumble) * alive)
    for ring in st["rings"]:
        ring[0] += beats
        d = st["pads"][ring[1]]
        band = np.clip(1.5 - np.abs(d - 0.3 - 1.05 * ring[0]) / 0.13, 0, 1)
        add("moss", band * low * 0.75 * np.clip(1.3 - ring[0] / 1.5, 0, 1))
    st["rings"] = [r for r in st["rings"] if r[0] < 1.95]

    # --- the green one, squatting. Shoulders go up on the backbeat, the bottom stays put
    wide = 0.72 + 0.20 * ear.thump
    tall = 0.80 + 0.95 * st["heave"] * (0.5 + 0.5 * s.drive)
    lump = np.square(st["flat"] / wide) + np.square(st["high"] / tall)
    body = np.clip((1 - lump) * 6, 0, 1) * alive
    rgb *= (1 - body)[:, None]
    add("moss", body * (0.42 + 0.35 * ear.thump))
    if not wild:  # the lead gets heavier as the phrases go by
        size = 0.26 + 0.05 * min(5, s.opened // 32)
        belly = np.clip((size - np.hypot(st["flat"], st["high"] - 0.22)) * 14, 0, 1) * alive
        rgb *= (1 - belly)[:, None]
        add("lead", belly * (0.65 + 0.2 * ear.rumble))

    # --- leaps
    keep = []
    for leap in st["leaps"]:
        was = leap[0]
        leap[0] += beats / 1.7
        go, face, back, who = leap
        if was < 1 <= go:
            st["rings"] = st["rings"][-3:] + [[0.0, (face + (0 if back else 1)) % 2]]
        for k in (face, face + 2):
            u = 1 - st["when"][k] if back else st["when"][k]
            ago = go - u
            head = np.clip((0.15 - np.abs(ago - 0.02)) * 14, 0, 1)
            tail = (ago > 0) * np.square(np.clip(1 - ago / 0.5, 0, 1))
            on = st["near"][k] * ((k == face or s.drive > 0.5) * alive)
            solid = on * np.maximum(head, tail)
            rgb *= (1 - 0.9 * solid)[:, None]  # a frog in front hides what's behind it
            add(who, on * np.maximum(1.05 * head, 0.5 * tail))
        if go < 1.6:
            keep.append(leap)
    st["leaps"] = keep

    # --- the chalk line along the front
    add("chalk", st["dash"] * 0.55 * alive * (1 - 0.6 * st["loose"]))

    # --- lead shot all over the floor, and up under the roof the second time
    if st["loose"] > 0.03:
        bins = np.bincount(st["shot"].astype(int) % 160, minlength=160) > 0
        where = st["floor"] | (at.up > 0.93) & (s.drops > 1)
        add("chalk", (where & (bins | np.roll(bins, 1))[st["lap"]]) * min(1.0, 1.6 * st["loose"]))

    # --- the cork
    if st["cork"] < 7:
        go = st["cork"] * 1.25
        ago = go - st["over"]
        add("moss", (ago > 0) * np.clip(1.15 - ago / 2.4, 0, 1) * 0.8)
        add("chalk", np.clip((0.13 - np.abs(ago)) * 14, 0, 1) * 0.9)
    # Before a chorus everything crouches
    rgb *= s.light * (1 - 0.6 * ear.lift**3)

    # --- the tongue
    if h.note:
        st["reach"] = 0.75 + 1.2 * float(np.clip(h.pitch, 0, 1))
    goal = st["reach"] if h.on else 0.25
    st["tongue"] += (goal - st["tongue"]) * (1 - np.exp(-beats / (0.12 if goal > st["tongue"] else 0.35)))
    out = st["tongue"]
    if out > 0.36:  # out of the mouth, which is above the belly
        line = np.clip((out - st["lick"]) * 20, 0, 1) * (st["lick"] > 0.30)
        tip = np.clip((0.09 - np.abs(st["lick"] - out)) * 20, 0, 1)
        rgb *= (1 - 0.85 * line * s.hero_light)[:, None]
        add("tongue", line * 1.05 * s.hero_light)
        add("chalk", tip * s.hero_light)
