"""A tin roof in a storm, for a track called Detached.

The top ring is a loose sheet of corrugated rust. Each kick heaves its free corners up, and a wedge
of cold white sky opens underneath and pours down the post. The snare slaps the corner shut and the
bang drops down the post and runs out along the floor. Every eight bars another nail goes, front
corners first. In a breakdown the wind only breathes under it, and it drips. The drop rips the
whole sheet off: it wheels through the cube on its edge, over and over, and what's left is four bare
posts in driving teal rain, splashing on each kick. Later the gale turns the rain sideways, and a second
sheet comes the other way.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score, box, inside, turned

API = 1
SONG = {"title": "Detached - Original Mix", "artist": "Detail", "bpm": 171.94, "seconds": 330}
SWATCHES = {"rust": "#e8330a", "hot": "#ff8a3c", "sky": "#e6f3ff", "rain": "#00c9b0", "deep": "#004a5c"}

LOOSE = (3, 7, 6, 2)  # top corners in the order their nails go: front left, front right, then the back


def setup(cube):
    p = np.array(cube.xyz, np.float32)
    x, y, z = p.T
    at = Place(cube)
    flat = [np.hypot(x - cube.corner_xyz[k][0], z - cube.corner_xyz[k][2]) for k in LOOSE]
    along = np.where(np.abs(x) > np.abs(z), z, x)
    column = (np.abs(x) > 0.92) & (np.abs(z) > 0.92)
    return {
        "hero": Hero("bass"), "score": Score(), "p": p, "y": y, "along": along, "lane": at.lane.astype(np.float32),
        "flat": [d.astype(np.float32) for d in flat],
        "tent": [np.clip(1 - d / 2.1, 0, 1).astype(np.float32) for d in flat],
        "posts": [(d < 0.6) & column & (y < 0.95) for d in flat],
        "roof": (y > 0.93), "floor": (y < -0.93), "column": column, "shaft": column & (np.abs(y) < 0.95),
        "nearest": np.min(flat, axis=0).astype(np.float32),
        "lift": np.zeros(4), "goal": np.zeros(4), "bangs": [], "splash": [], "gone": False,
        "gust": 0.0, "fall": 0.0, "blow": 0.0, "white": 0.0, "shove": 0.0, "torn": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y = s.ear, st["y"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["bangs"], st["splash"], st["gone"] = [], [], False
        st["lift"][:] = st["goal"][:] = 0
    if s.drop:
        st["gone"], st["bangs"], st["torn"] = True, [], 1.0
    elif s.calm > 12:
        st["gone"] = False
    drive = s.drive
    alive = 0.2 + 0.8 * min(1.0, 3 * f.energy)
    hold = min(1.0, max(0.0, s.togo / 8)) if s.togo < 8 else 1.0  # the build holds its breath
    for name, length in (("white", 0.45), ("shove", 0.7), ("torn", 2.5)):
        st[name] *= np.exp(-beats / length)
    if ear.snap:
        st["white"] = 1.0
    if h.note:
        st["shove"] = 1.0
    st["gust"] += beats * (0.05 + 0.5 * st["shove"] * drive)
    st["fall"] += beats * (0.35 + 0.95 * drive)
    st["blow"] += beats * (0.3 + 0.9 * drive)
    if ear.kick and drive > 0.3:
        st["splash"] = st["splash"][-2:] + [0.0]
    st["splash"] = [a + beats for a in st["splash"] if a < 1.3]
    ribs = (st["along"] * 2.3 + st["gust"]) % 1.0 < 0.40  # the corrugations
    pools = (st["along"] * 2.3 + 0.2) % 1.0 < 0.30

    if not st["gone"]:
        # --- the roof is still on ---------------------------------------------------
        nails = min(4, 1 + s.opened // 32) if not s.drops else 4
        if s.calm > 2:  # only the wind breathing under the two front corners
            slow = 0.5 + 0.5 * np.sin(TAU * st["blow"] / 3 + np.array([0, 2.2, 4.0, 1.0]))
            st["goal"][:] = slow * (0.35 + 0.45 * ear.voice) * np.array([1, 1, 0.5, 0.5])
        elif ear.snap:
            if st["lift"][:nails].max() > 0.25:
                st["bangs"] = st["bangs"][-2:] + [[0.0, nails]]
            st["goal"][:] = 0
        elif ear.kick:
            st["goal"][:nails] = 1.0
        else:
            st["goal"] *= np.exp(-beats / 2.5)
        quick = 1 - np.exp(-beats / np.where(st["goal"] > st["lift"], 0.18, 0.07))
        st["lift"] += (st["goal"] - st["lift"]) * quick
        lift = st["lift"] * hold
        gap = sum(0.40 * float(v) * t for v, t in zip(lift, st["tent"]))
        under = st["roof"] & (y < 0.96 + gap) & (gap > 0.03)
        tin = st["roof"] & ribs & ~under
        rgb += c["rust"] * (tin * alive * (0.42 + 0.30 * drive * h.level + 0.35 * st["white"] * drive))[:, None]
        rgb += c["sky"] * (under * 0.85 * alive)[:, None]
        for v, post in zip(lift, st["posts"]):  # sky pouring down the post
            if v > 0.03:
                foot = 0.95 - 1.5 * float(v)
                rgb += c["sky"] * (post * (y > foot) * (0.25 + 0.6 * np.clip((y - foot) / 1.6, 0, 1)) * alive)[:, None]
        for bang in st["bangs"]:
            age = bang[0]
            top = 0.95 - 2.3 * age / 0.5
            for post, away in zip(st["posts"][:bang[1]], st["flat"][:bang[1]]):
                if age < 0.6:
                    rgb += c["hot"] * (post * (np.abs(y - top) < 0.34) * 1.0)[:, None]
                else:
                    ring = np.abs(away - 2.6 * (age - 0.5)) < 0.28
                    rgb += c["hot"] * (st["floor"] * ring * max(0.0, 1.4 - age))[:, None]
            bang[0] += beats
        st["bangs"] = [b for b in st["bangs"] if b[0] < 1.3]
        # puddles tremble with the bass, and drips fall when it's quiet
        rgb += c["rain"] * (st["floor"] * pools * (0.05 + 0.6 * ear.rumble * drive) * alive * hold)[:, None]
        drip = (y * 0.55 + st["fall"] + st["lane"] * 3) % 1.0
        wet = st["column"] & (y < 0.93) & (st["lane"] < 0.55)
        rgb += c["rain"] * (wet * (drip < 0.22) * (1 - 0.6 * drive) * 0.7 * alive * hold)[:, None]
        rgb *= (0.45 + 0.55 * hold) * s.light
        return

    # --- the roof has gone: four posts in the rain -------------------------------------
    look = (s.scene + 2 * (s.drops - 1)) % 4
    power = 0.45 + 0.55 * drive
    run = (y * 0.8 + st["fall"] + st["lane"] * 5) % 1.0
    streak = np.where(run < 0.34, 0.25 + 0.75 * (1 - run / 0.34) ** 2, 0)  # bright at the leading end
    rgb += c["rain"] * (st["shaft"] * streak * (0.55 + 0.35 * h.level) * power * alive)[:, None]
    if look % 2:  # the gale: rain driven along the rails as well
        side = (st["along"] * 0.6 - st["blow"] + st["lane"] * 5) % 1.0
        gale = np.where(side < 0.28, 0.3 + 0.7 * side / 0.28, 0) * ~st["column"]
        rgb += c["rain"] * (gale * 0.6 * power * alive)[:, None]
    # snare: the torn tops of the posts flash as cold sky
    rgb += c["sky"] * (st["column"] * (y > 1.0 - 0.75 * st["white"]) * (st["white"] > 0.2) * st["white"] * 0.9 * drive)[:, None]
    for age in st["splash"]:  # kick: a splash runs from the feet of the posts to the middle of the floor
        reach = 0.25 + 1.25 * age
        front = (st["nearest"] < reach) & (st["nearest"] > reach - 0.42)
        jump = st["column"] & (y < -1.0 + 0.6 * np.sin(np.pi * min(1.0, age / 0.9)))
        rgb += (0.45 * c["rain"] + 0.55 * c["sky"]) * ((st["floor"] & front & ribs | jump) * max(0.0, 1.1 - 0.85 * age) * power)[:, None]
    rgb += c["deep"] * (st["floor"] * pools * (0.10 + 0.65 * ear.rumble) * alive)[:, None]
    rgb *= s.light

    # the sheet itself, wheeling across, last so nothing hides it
    sheet = np.zeros(len(y), np.float32)
    for n in range(2 if look >= 2 else 1):
        way = 1 - 2 * n
        trip = (s.since / 8 + 0.5 + 0.45 * n) % 1.0 - 0.5
        rise = 1.12 if s.since < 1 else 0.25 + 0.55 * np.cos(TAU * trip)
        q = turned(st["p"], pitch=0.35 * np.sin(TAU * s.since / 16), roll=-way * TAU * trip * 1.5,
                   at=(way * 4.6 * trip, rise, 0.25))
        tin = inside(box(q, 1.5, 0.27, 1.7), 0.02)
        wave = (q[:, 0] * 2.3) % 1.0 < 0.56
        np.maximum(sheet, tin * np.where(wave, 1.0, 0.3), out=sheet)
    rgb *= (1 - 0.85 * np.minimum(1, sheet * 3))[:, None]
    tone = c["rust"] + (c["hot"] - c["rust"]) * min(1.0, 0.7 * st["shove"] + st["torn"])
    rgb += tone * (sheet * (0.75 + 0.35 * h.level) * alive * s.hero_light)[:, None]
