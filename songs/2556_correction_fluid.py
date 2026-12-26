"""A typing mistake and the bottle of correction fluid.

The crowd's side of the cube is a sheet in a typewriter. Every syllable knocks a grey-blue letter into the
line along the top front edge, then the line below, and every few letters one comes out wrong, in sore red
and trembling. A fat brush dabs a chalk-white blob over it, and each blob is lumpier than the last.
The drop gives up on tidy: the bottle goes over, white slops along the edge and down the front posts in
drips of different lengths, dries into flakes, and huge red letters come up through it and stay put. Kicks
push another gulp through the white, snares restrike the red. The next spill runs uphill, from the floor.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Nobody's Perfect - Netsky Full Vocal Remix", "artist": "Jessie J, Netsky", "bpm": 173.0,
        "seconds": 295}
SWATCHES = {"ink": "#5f8fd0", "fresh": "#cfe2ff", "wrong": "#ff1626", "fluid": "#f6f0dc"}
SLOTS, BIG = 12, 5
FRONT = (10, 1)  # the two typed lines: top and bottom edge of the crowd's side


def setup(cube):
    g = Place(cube)
    where = np.stack((g.x, g.y, g.z), 1)
    axis = np.abs(where).argmin(axis=1)
    along = np.choose(axis, ((g.x + 1) / 2, g.up, (1 - g.z) / 2))
    others = np.array([[1, 2], [0, 2], [0, 1]])[axis]
    outer = np.abs(np.take_along_axis(where, others, 1)) > 0.885
    strip = outer[:, 0] * 2 + outer[:, 1]  # which of the four strips of an edge
    # Which line of type each rail repeats, and how brightly
    line = np.full(cube.n, -1)
    for row, rails in enumerate(((10, 3, 11, 5), (1, 9, 7, 8))):
        line[np.isin(g.edge, rails)] = row
    rail, post = line >= 0, np.isin(g.edge, (0, 2, 4, 6))
    place = np.clip(along, 0, 0.9999) * SLOTS
    slot = place.astype(int)
    cell = strip * 3 + np.minimum((place % 1 * 1.25 * 3).astype(int), 3).clip(0, 2)
    gap = place % 1 > 0.8
    tall = np.clip(along, 0, 0.9999) * BIG
    big_cell = strip * 3 + np.minimum((tall % 1 * 1.18 * 3).astype(int), 2)
    big_gap = tall % 1 > 0.85
    # How far the fluid has to run to each light, in edges, from the middle of the top front edge or the bottom one
    side, deep = np.abs(g.x), (1 - g.z) / 2
    runs = []
    for fall in (1 - g.up, g.up):
        near = fall < 0.5
        d = np.where(post, 0.5 + fall, 0.0)
        d = np.where(axis == 0, np.where(near, side / 2, 2.0 - side / 2), d)
        d = np.where(axis == 2, np.where(near, 0.5 + deep, 1.5 + deep), d)
        d = np.where((axis != 2) & (g.z < 0), d + 1.0, d)
        runs.append(d.astype(np.float32))
    lane = g.lane.astype(np.float32)
    flake = np.floor(along * 26) * 7.13 + g.edge * 3.7 + strip * 1.9
    flake = (np.sin(flake * 12.9898) * 43758.5453 % 1.0).astype(np.float32)
    # Letters: which of the 4 x 3 blocks of each are inked, never nearly empty
    glyphs = cube.rng.random((24, 12)) < 0.5
    glyphs[:, ::5] = True
    spots = np.zeros((2, SLOTS, 3), np.float32)
    for row, y in enumerate((1.22, -1.22)):
        spots[row] = np.stack(((np.arange(SLOTS) + 0.4) / SLOTS * 2.6 - 1.3, np.full(SLOTS, y), np.full(SLOTS, 1.22)), 1)
    lump = np.sin(cube.xyz @ np.array([23.0, 17.0, 29.0])) * 0.5 + lane - 0.5
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": g, "line": line, "rail": rail, "post": post,
            "slot": slot, "cell": cell, "gap": gap, "tall": tall.astype(int), "big_cell": big_cell, "big_gap": big_gap,
            "runs": runs, "lane": lane, "flake": flake, "glyphs": glyphs, "spots": spots, "lump": lump.astype(np.float32),
            "own": np.where(np.isin(g.edge, FRONT), 1.0, 0.0).astype(np.float32),
            "front": (g.z > 0.5).astype(np.float32), "back": g.z < -0.88, "xyz": cube.xyz.astype(np.float32), "rng": cube.rng,
            "sheet": np.zeros((2, SLOTS), int), "kind": np.zeros((2, SLOTS), int), "age": np.full((2, SLOTS), 99.0),
            "head": 0, "since_wrong": 0, "blobs": [], "count": 0, "flow": 99.0, "way": 0, "gulps": [],
            "red": np.zeros(BIG, int), "hit": 9.0, "half": 0, "go": 0.0}


def wipe(st):
    st["kind"][:] = 0
    st["age"][:] = 99.0
    st["blobs"].clear(), st["gulps"].clear()
    st["head"], st["since_wrong"], st["count"], st["flow"] = 0, 0, 0, 99.0


def strike(st):
    """The next letter. Every sixth or so comes out wrong."""
    row, slot = divmod(st["head"], SLOTS)
    if slot == 0:  # carriage return: this line starts clean
        st["kind"][row] = 0
        st["blobs"] = [b for b in st["blobs"] if b[0] != row]
    st["since_wrong"] += 1
    wrong = st["since_wrong"] > 3 and st["rng"].random() < 0.45
    st["sheet"][row, slot] = st["rng"].integers(24)
    st["kind"][row, slot] = 2 if wrong else 1
    st["age"][row, slot] = 0.0
    if wrong:
        st["since_wrong"] = 0
    st["head"] = (st["head"] + 1) % (2 * SLOTS)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span * (0 if f.freeze else 1)
    if f.discontinuity:
        wipe(st)
    alive = min(1.0, 3 * f.energy)
    goal = max(s.storm, min(1.0, s.drive * 1.2)) if alive > 0.3 else 0.0
    st["go"] += (goal - st["go"]) * (1 - np.exp(-beats / 1.5))
    go = max(st["go"], 1.0 if s.since < 16 else 0.0)
    hush = float(np.clip((8 - s.togo) / 6, 0, 1)) if s.since > 4 else 0.0

    # --- typing ---------------------------------------------------------------------------
    st["age"] += beats
    half = int(f.audio.beat * 2) % 2
    tick, st["half"] = half != st["half"], half
    if alive > 0.12 and hush < 0.6 and (h.note or tick and go > 0.45):
        strike(st)
    late = (st["kind"] == 2) & (st["age"] > (1.0 if go > 0.45 else 2.0))
    for row, slot in np.argwhere(late):
        st["kind"][row, slot] = 3
        st["count"] += 1
        st["blobs"].append([int(row), st["spots"][row, slot], 0.0, min(0.17, 0.03 + 0.015 * st["count"]),
                            0.23 + 0.13 * go])
    st["blobs"] = [b for b in st["blobs"] if b[2] < 14][-6:]

    line, slot = st["line"], st["slot"]
    kind, age = st["kind"][line, slot], st["age"][line, slot]
    inked = st["glyphs"][st["sheet"][line, slot], st["cell"]] & st["rail"] & ~st["gap"]
    press = np.exp(-age / 0.6)
    copies = st["own"] + (1 - st["own"]) * ~st["back"] * 0.7 * go  # the side rails only join in with the drums
    good = (inked & (kind == 1)) * copies * (0.42 + 0.25 * go + 0.2 * h.level)
    fresh = (inked & (kind == 1)) * copies * press * 0.9
    shake = 0.75 + 0.25 * np.sin(age * 9)
    bad = ((kind == 2) & st["rail"] & ~st["gap"]) * copies * shake

    # --- the brush: one dab for each mistake, on the crowd's side -------------------------------
    white = np.zeros(g.n, np.float32)
    for blob in st["blobs"]:
        blob[2] += beats
        _, spot, old, rough, size = blob
        off = st["xyz"] - spot
        far = np.sqrt(np.einsum("ij,ij->i", off, off)) + rough * st["lump"]
        r = size * (1 - np.exp(-old * 3)) * f.size
        dab = np.clip((r - far) * 30, 0, 1) * ((0.6 + 0.6 * np.exp(-old)) * min(1.0, (14 - old) / 4))
        np.maximum(white, dab, out=white)

    # --- the bottle goes over ----------------------------------------------------------------
    if s.drop or (go > 0.8 and s.drops and st["flow"] > 32 and ear.beat and hush == 0):
        st["way"] = (s.drops + 1) % 2 if s.drop else 1 - st["way"]
        st["flow"] = 0.55
        st["gulps"].clear()
        st["red"] = st["rng"].integers(0, 24, BIG)
    st["flow"] = min(99.0, st["flow"] + beats)
    big = np.zeros(g.n, np.float32)
    if st["flow"] < 99:
        run, wet = st["runs"][st["way"]], st["flow"] * 0.72
        there = run / (0.75 + 0.5 * st["lane"])  # some strips run faster
        past = wet - there
        dry = np.clip((past - 0.7) / 2.5, 0, 1)
        coat = (past > 0) * (st["flake"] > 0.8 * dry) * (0.95 - 0.55 * dry)
        bead = np.clip(1 - np.abs(past - 0.05) / 0.07, 0, 1)
        if ear.kick and go > 0.4:
            st["gulps"] = (st["gulps"] + [0.0])[-3:]
        gulp = 0.0
        for i, at in enumerate(st["gulps"]):
            st["gulps"][i] = at + beats * 1.1
            gulp = gulp + np.clip(1.5 - np.abs(run - at) / 0.13, 0, 1) * (at < 3)
        thick = np.minimum(1.0, coat * (0.62 + 0.3 * ear.rumble) + 0.8 * bead + 0.8 * gulp * (past > 0))
        thick *= np.where(st["back"], np.exp(-st["flow"] / 3), 1.0)  # behind, only the first splash shows
        # With the drums gone it's only a stain
        thick *= (0.45 + 0.55 * st["front"]) * (go * 0.92 + 0.08)
        thick *= np.where(st["post"], 1.0, 0.45)  # the lines of type stay readable
        np.maximum(white, thick, out=white)
        # red letters, one after another, up through the white on the posts
        if ear.snap and go > 0.4:
            st["hit"] = 0.0
            st["red"][st["rng"].integers(BIG)] = st["rng"].integers(24)
        st["hit"] += beats
        out = np.clip(st["flow"] * 1.6 - 1.5 - (st["tall"] if st["way"] else BIG - 1 - st["tall"]), 0, 1)
        shape = st["glyphs"][st["red"][st["tall"]], st["big_cell"]] & st["post"] & ~st["big_gap"]
        big = (shape * out * go * (0.72 + 0.55 * np.exp(-st["hit"] / 0.5)) * st["front"]).astype(np.float32)

    white *= 1 - np.minimum(1, big * 1.5)  # red shows through it, never pink
    good, fresh = good * (1 - np.minimum(1, white)), fresh * (1 - np.minimum(1, white))
    calm = alive * (1 - 0.75 * hush)
    paint = np.stack((c["ink"], c["fluid"], c["wrong"])).T.astype(np.float32)
    rgb += (paint @ np.stack((good, white, big)).astype(np.float32)).T * (calm * s.light)
    # what the voice just typed, and what went wrong
    paint = np.stack((c["fresh"], c["wrong"])).T.astype(np.float32)
    rgb += (paint @ np.stack((fresh, bad)).astype(np.float32)).T * (calm * s.hero_light)
