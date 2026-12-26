"""Radio Caroline, the pirate ship anchored just outside the law. A stubby red hull rolls along the
bottom of the front of the cube on a bottle-green swell, and one absurdly tall mast, the right-hand
front post, goes up through the roof. The beat sends cream radio rings out from the masthead, and
wherever somebody is singing, bedroom windows light up one by one along the coast on top.

In the chorus the brass is the ship's horn: each blast shoves a fat gold bar out sideways from the
mast, three of them side by side, and the coast flashes its lamps back in reply. The second chorus
blows from both sides at once, and the swell gets up. Before a chorus the coast goes to bed.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sweet Caroline", "artist": "Neil Diamond", "bpm": 124.76, "seconds": 203}
SWATCHES = {"hull": "#e0200f", "sea": "#04593a", "foam": "#5fd69a", "cream": "#ffe9bd", "gold": "#ff8a00", "lamp": "#ffc45c"}
INKS = ("hull", "sea", "foam", "cream", "gold", "lamp")
BARS = (0.62, 0.0, -0.62)  # where each horn blast comes to rest, going out from the mast


def setup(cube):
    g = Place(cube)
    front, top = g.z > 0.72, g.y > 0.72
    # Windows along the coast: twelve to a side, each with a dark wall between it and the next
    along = np.where(np.abs(g.x) > np.abs(g.z), g.z, g.x)
    side = np.where(np.abs(g.x) > np.abs(g.z), 2 + (g.x > 0), g.z > 0).astype(int)
    cell = np.clip(((along + 1) * 4.5).astype(int), 0, 8)
    pane = np.mod((along + 1) * 4.5, 1.0)
    mast = front & (g.x > 0.72)
    return {
        "voice": Hero("voice", 250, 1100), "horn": Hero("stab", 300, 1600), "score": Score(), "at": g,
        "front": front.astype(np.float32), "top": top.astype(np.float32),
        "window": side * 9 + cell, "pane": (top & (pane > 0.16) & (pane < 0.84)).astype(np.float32),
        "frontroom": np.arange(9) + 9, "order": cube.rng.permutation(36), "lit": np.zeros(36),
        "mast": mast.astype(np.float32), "stripe": (np.mod((g.y + 1) * 3, 1.0) < 0.72).astype(np.float32),
        "far": np.sqrt(((g.x - 1) * 0.9) ** 2 + (g.y - 1) ** 2 + ((g.z - 1) * 0.9) ** 2).astype(np.float32),
        "chop": (3.1 * g.x + 2.2 * g.z).astype(np.float32), "shore": (0.12 + 0.88 * np.clip(g.z + 0.35, 0, 1)).astype(np.float32),
        "rings": [], "blasts": [], "count": 0, "next": 0, "roll": 0.0, "sea": 0.0, "pulse": 0.0, "reply": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    g, voice, horn = st["at"], st["voice"], st["horn"]
    s = st["score"].follow(f, voice)
    ear, beats = s.ear, dt / s.span
    horn.hear(f.audio, ear, dt, s.span)
    if f.discontinuity:
        st["rings"].clear(), st["blasts"].clear()
        st["lit"][:] = 0
    alive = float(min(1.0, 3 * f.energy))
    on, storm = float(s.drive), float(s.storm)
    second = s.drops >= 2
    near = float(np.clip(1 - s.togo / 8, 0, 1)) if s.togo < 90 else 0.0
    ink = {k: np.zeros(g.n, np.float32) for k in INKS}
    st["pulse"] = 1.0 if ear.beat else float(st["pulse"] * np.exp(-beats / 0.45))
    st["reply"] *= float(np.exp(-beats / 0.45))

    # The swell and the hull that sits in it, a little late to every wave
    st["sea"] += beats
    st["roll"] = float(0.17 * np.sin(st["sea"] * np.pi / 4) * (0.6 + 0.6 * storm))
    lift = float(0.10 * np.sin(st["sea"] * np.pi / 4 - 0.9))
    height = float(0.12 + 0.10 * storm + 0.14 * ear.rumble * on)
    wave = -0.80 + 0.5 * height + height * np.sin(st["chop"] - float(st["sea"] * np.pi / 2))
    under = np.clip((wave - g.y) * 9, 0, 1)
    crest = np.clip(1.5 - np.abs(wave - g.y) / 0.07, 0, 1) * (g.y < 0.6)
    deck = -0.30 + lift + st["roll"] * g.x + 0.10 * st["pulse"] * on
    hull = np.clip((deck - g.y) * 14, 0, 1) * (1 - under) * st["front"]
    rail = np.clip(1.6 - np.abs(deck - g.y) / 0.06, 0, 1) * st["front"]
    ink["sea"] += under * (0.45 + 0.55 * st["front"]) * (0.55 + 0.45 * ear.rumble) * alive
    ink["foam"] += crest * (0.25 + 0.75 * st["front"]) * (0.45 + 0.4 * st["pulse"] * on) * alive
    ink["hull"] += hull * (0.70 + 0.30 * st["pulse"] * on) * alive
    ink["cream"] += rail * 0.65 * alive

    # The mast, and what it sends
    ink["cream"] += st["mast"] * st["stripe"] * (g.y > deck) * (0.42 + 0.25 * voice.level) * (1 - 0.5 * near) * alive
    if ear.beat and (on > 0.3 or ear.beats % 2 == 0):
        st["rings"] = st["rings"][-3:] + [[0.0, 0.45 + 0.4 * on]]
    if s.drop:
        st["rings"], st["blasts"], st["count"] = [[0.0, 1.2]], [], 0
    for ring in st["rings"]:
        ring[0] += beats * 1.05
        band = np.clip(1.6 - 1.6 * np.abs(st["far"] - ring[0]) / 0.15, 0, 1)
        ink["cream"] += band * st["shore"] * float(ring[1] * np.exp(-ring[0] / 1.9) * (1 - 0.7 * near) * (1 - 0.45 * storm) * alive)
    st["rings"] = [r for r in st["rings"] if r[0] < 2.9]

    # Somebody tunes in with every syllable. The front of the coast first, then round the sides.
    if voice.note:
        for _ in range(2):
            n = st["next"]
            st["next"] = n + 1
            st["lit"][(9 + n * 4 % 9) if n % 3 else st["order"][n % 36]] = 1.0
    st["lit"] *= float(np.exp(-beats / (3.0 + 5.0 * (1 - on)) * (1 + 3 * near)))
    lamps = np.maximum(st["lit"], 0.95 * st["reply"])[st["window"]].astype(np.float32) * st["pane"] * (0.35 + 0.65 * st["front"])
    ink["lamp"] += lamps * (0.65 + 0.35 * voice.level) * alive

    # The horn
    ready = horn.since == 0.0 and storm > 0.45 and (not st["blasts"] or st["blasts"][-1][0] > 0.4)
    if s.drop or ready or (ear.snap and storm > 0.45 and (not st["blasts"] or st["blasts"][-1][0] > 0.95)):
        if st["count"] % 3 == 0:
            st["blasts"] = []
        st["blasts"].append([0.0, st["count"] % 3])
        st["count"] += 1
        if st["count"] % 3 == 0:
            st["reply"] = 1.0
    bars = np.zeros(g.n, np.float32)
    for blast in st["blasts"]:
        blast[0] += beats
        out = 1 - float(np.exp(-blast[0] / 0.16))
        for flip in ((1, -1) if second else (1,)):
            at = float((1.25 + (BARS[blast[1]] - 1.25) * out) * flip)
            slab = np.clip((0.215 - np.abs(g.x - at)) * 22, 0, 1)
            bars = np.maximum(bars, slab * (0.10 + 0.90 * st["front"]) * float(np.exp(-max(0, blast[0] - 0.6) / 2.2)))
        # while it blows, the same blast is a gold band shoved up both front posts
        rung = (-0.05, 0.28, 0.61)[blast[1]]
        band = np.clip((0.13 - np.abs(g.y - rung)) * 22, 0, 1) * (np.abs(g.x) > 0.72) * (0.10 + 0.90 * st["front"])
        bars = np.maximum(bars, band * float(np.exp(-max(0, blast[0] - 0.6) / 2.2)))
    st["blasts"] = [b for b in st["blasts"] if b[0] < 7]
    bars = bars * max(storm, 0.0)

    planes = np.stack([ink[k] for k in INKS], 1)
    planes *= (np.clip(1 - 0.9 * bars, 0, 1) * s.light * (1 - 0.35 * near)).astype(np.float32)[:, None]
    planes[:, 4] += bars * 1.15 * s.hero_light * alive
    planes[:, 3] += np.clip(bars - 0.85, 0, 1) * 0.5 * s.hero_light * alive
    rgb += planes @ np.stack([c[k] for k in INKS]).astype(np.float32)
