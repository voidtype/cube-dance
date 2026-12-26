"""A cloudbuster, the machine on the hill that makes rain. A rack of brass pipes sits in the bottom left corner of
the crowd's face and aims at a heavy lilac cloud lying on the roof. Every word of the vocal cranks the pipes higher
and makes the cloud darker and lower. The kick makes it sag, the snare shakes the first drops out.
At the drop the lid tears open from the middle, lemon sun fills the roof and fat silver rain comes straight down the
posts, splashing along the floor on each kick, while the snare swings the pipes to a new aim. The voice is then a
white-hot gap of sun sliding along the front of the roof. Eight bars on, a gust leans the rain over. In the second
drop a second machine stands in the other corner, the pipes cross, and every other scene pumps the rain back up."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Something Good 08 - High Contrast Remix", "artist": "Utah Saints", "bpm": 173.0, "seconds": 317}
SWATCHES = {"brass": "#ff8a12", "lilac": "#a868ff", "bruise": "#3d18c8", "silver": "#b4d2ff", "lemon": "#ffe312",
            "glare": "#fffbd0"}
AIMS = (0.35, 0.95, 0.6, 1.2)


def setup(cube):
    g = Place(cube)
    front = g.z > 0.6
    low, roof = g.y < -0.75, g.y > 0.75
    # the crank chain: along the floor from the machine, and up the post beside it
    chain = np.where(low, g.x + 1, np.where(g.x < -0.7, g.y + 1, 9.0))
    mirror = np.where(low, 1 - g.x, np.where(g.x > 0.7, g.y + 1, 9.0))
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": g, "front": front, "low": low, "roof": roof,
            "chain": (np.where(front, chain, 9.0), np.where(front, mirror, 9.0)),
            "side": np.where(front, 1.0, np.where(g.z > -0.2, 0.7, 0.05)).astype(np.float32),
            "spare": (g.z > 0) | (g.lane < 0.5),  # half the strips at the back stay dry
            "crank": 0.0, "aim": 0.2, "goal": 0.2, "dark": 0.0, "drift": 0.0, "fall": 0.0, "tear": 0.0, "lean": 0.0,
            "volley": 0, "rings": [], "sun": 0.0}


def pipes(g, front, aim, way):
    """Three fat parallel pipes from a bottom front corner, lit where they cross the front face."""
    a, b = way * g.x + 1, g.y + 1
    off = b * np.cos(aim) - a * np.sin(aim)
    ahead = a * np.cos(aim) + b * np.sin(aim) > 0.1
    near = np.abs((off / 0.32 + 0.5) % 1 - 0.5) < 0.25
    return front & ahead & near & (np.abs(off) < 0.42)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"].clear()
        st.update(tear=0.0, dark=0.0, goal=0.2, fall=0.0)
    alive = min(1.0, 4 * f.energy)
    storm = float(np.clip(1.5 * max(s.storm, s.drive if s.drops else 0.0) - 0.2, 0, 1)) if s.drops else 0.0
    second = s.drops >= 2
    front, low, roof = st["front"], st["low"], st["roof"]

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    def paint(mask, colour, much=1.0):
        rgb[:] += (mask * much)[:, None] * c[colour]

    # --- cranking -------------------------------------------------------------
    if h.note:
        st["goal"] += 0.045
        st["dark"] = min(1.0, st["dark"] + 0.03)
    if storm > 0.5:
        if ear.snap:
            st["volley"] += 1
        st["goal"] = AIMS[st["volley"] % 4]
        st["dark"] = 0.0
    elif st["goal"] > 1.25:
        st["goal"] = 0.25
    ease("aim", st["goal"], 0.22)
    st["crank"] += beats * (0.5 + 0.5 * s.drive) * alive
    st["drift"] += beats * 0.10
    ease("tear", 1.25 * (storm > 0.4), 0.9 if storm > 0.4 else 3.0)
    gust = storm > 0.5 and s.scene % 2 == 1
    ease("lean", 0.75 * (1 if s.scene % 4 == 1 else -1) if gust else 0.0, 1.5)
    up = second and s.scene % 4 == 2
    st["fall"] += beats * (0.35 + 0.65 * storm) * (-1 if up else 1)
    if ear.kick and s.drive > 0.4:
        st["rings"] = st["rings"][-2:] + [0.0]
    st["rings"] = [r + beats for r in st["rings"] if r < 1.8]

    # --- the cloud, torn in the drop --------------------------------------------
    lump = (np.sin(4.2 * g.x + 2.1 * g.z + 2 * st["drift"]) + np.sin(3.1 * g.z - 5.3 * g.x - 3 * st["drift"])) * 0.25 + 0.5
    narrow = float(np.clip(s.togo / 12, 0.0, 1.0)) if s.togo < 12 else 1.0  # it holds its breath before the drop
    sag = 0.22 + 0.40 * st["dark"] + 0.25 * ear.thump * s.drive
    torn = np.abs(g.x) > st["tear"] * (0.75 + 0.5 * lump)
    cloud = (g.y > 0.92 - sag * (0.35 + lump)) & torn
    rag = cloud * (0.07 + 0.83 * (lump > 0.52)) * alive * (0.25 + 0.75 * narrow) * st["side"]
    paint(rag * (1 - 0.75 * st["dark"]), "lilac")
    paint(rag * st["dark"], "bruise")

    # --- rain -------------------------------------------------------------------
    wet = max(storm, 0.45 * s.drive * narrow)
    if wet > 0.02:
        way = -1 if up else 1
        slant = g.y + st["lean"] * g.x
        phase = (way * (slant * 0.75 + st["fall"]) + g.lane * (1 - min(1.0, abs(st["lean"]))) + 0.18 * g.z) % 1.0
        fat = 0.18 + 0.13 * storm
        drop = np.where(phase < fat, 1 - 0.5 * phase / fat, 0.0)
        where = st["spare"] & ((~roof & ~low) if abs(st["lean"]) < 0.1 else ~roof)
        paint(drop * where, "silver", (0.5 + 0.5 * storm) * wet)
    if st["rings"]:
        hit = np.zeros(g.n, np.float32)
        for r in st["rings"]:
            hit = np.maximum(hit, (np.abs(g.arm - 0.75 * r) < 0.17) * (1 - r / 1.8))
        paint(hit * (low & st["spare"]), "silver", 0.85 * wet)

    # --- sun through the tear ----------------------------------------------------
    if storm > 0.02:
        rays = (np.abs(g.x) * 1.6 + 0.5 * g.z - 1.5 * st["drift"]) % 1 < 0.34 + 0.22 * ear.thump
        paint(roof & ~torn & rays, "lemon", storm * (0.70 + 0.30 * ear.thump) * st["side"])

    # --- the machine ----------------------------------------------------------------
    machines = ((1, 0), (-1, 1)) if second and storm > 0.3 else ((1, 0),)
    glow = 0.45 + 0.35 * max(h.level, ear.crack * s.drive)
    for way, k in machines:
        u = st["chain"][k]
        teeth = (u < 0.26) | (u < 0.95) & ((u * 3 - st["crank"]) % 1 < 0.34)
        paint(teeth, "brass", alive * glow * (0.5 + 0.5 * narrow))
    rgb *= 1 - 0.35 * h.shine
    rgb *= s.light

    # --- the voice: the pipes' white tips, then the gap of sun ------------------------
    much = s.hero_light * alive
    for way, k in machines:
        m = pipes(g, front, st["aim"], way)
        bright = (0.55 + 0.45 * max(h.level, ear.crack * storm)) * much
        rgb[m] = rgb[m] * (1 - bright) + bright * (c["brass"] * (1 - 0.2 * h.level) + c["glare"] * 0.2 * h.level)
    if storm > 0.1:
        st["sun"] += ((h.pitch * 1.7 - 0.85) - st["sun"]) * (1 - np.exp(-beats / 0.25))
        gap = roof & front & (np.abs(g.x - st["sun"]) < 0.18 + 0.32 * h.level)
        k = storm * h.shine * much
        rgb[gap] = rgb[gap] * (1 - k) + k * c["glare"]
