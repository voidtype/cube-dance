"""The liquid that climbs out of its own glass. The cube is the glass, and the liquid in it is so cold that
it has stopped boiling and gone utterly flat: midnight blue under one hard silver line.

Intro: the glass fills. Then, on each bass note, a film with no thickness creeps up the INSIDE strips of the
posts, goes over the lip along the top, runs down the OUTSIDE strips and hangs underneath in slow silver beads
that let go. Nobody has touched it, and it is emptying itself: the line sinks as the chorus goes on.
Drop: a warm light is put on it, and a fountain stands straight up from the surface, thin and amber, as high as the bass
is open, and parts along the lip. It stands in one front post, then the other. Eight bars later it's in both at once, then
Every kick knocks a hard bright slab down through the liquid and every snare splashes a silver crown along the front lip.
Then the whole thing is set spinning and can only turn in quantised vortices, a ring of identical hard dots, then
second sound: heat going through the cold liquid as waves. The second drop starts with the vortices.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Liquid - Original", "artist": "Noisia/Evol Intent", "bpm": 172.0, "seconds": 336}
SWATCHES = {"midnight": "#0a1a9c", "silver": "#dfeaff", "film": "#6f9dff", "lamp": "#ff9a1f", "ember": "#ff5a0a"}

HALF = 1.35


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    post = np.minimum(np.abs(x), np.abs(z)) > 0.95      # posts with their corner pieces
    inner = np.minimum(np.abs(x), np.abs(z)) < 1.10     # the side of a post that faces into the glass
    face = np.maximum(np.abs(x), np.abs(z))
    which = (x > 0) * 2 + (z > 0)
    ring = np.array([0, 1, 3, 2])[which]                # the posts in order going round
    top, low = y > 0.95, y < -0.95
    mid = np.minimum(np.abs(x), np.abs(z))              # 0 halfway along a rail, 1.35 in a corner
    # how far the film has to creep to get here: up the inside, across the lip, down the outside, underneath
    inside_way = y + HALF
    lip_way = 2.4 + 0.5 * np.clip((face - 0.95) / 0.4, 0, 1)
    outside_way = 2.9 + (HALF - y)
    way = np.where(top, lip_way, np.where(inner, inside_way, outside_way))
    under = low & (y < -1.25)
    way = np.where(under & ~post, 5.7 + 0.5 * (1.0 - mid), way)
    thin = np.zeros(cube.n, bool)
    for i, run in enumerate(cube.runs):  # a film is thin: every second strip, and no lacing
        thin[run] = i % 2 == 0
    thin &= ~np.asarray(cube.diagonals)
    around = (np.arctan2(z, x) / (2 * np.pi) % 1.0).astype(np.float32)
    spread = np.zeros((4, cube.n), np.float32)
    for j, (cx, cz) in enumerate(((-1, -1), (-1, 1), (1, 1), (1, -1))):
        spread[j] = np.abs(x - 1.2 * cx) + np.abs(z - 1.2 * cz)  # along the lip from each post
    # beads hang at fixed places under the bottom, each with its own clock
    bead = np.floor((np.where(np.abs(x) < np.abs(z), x, z) + HALF) / 0.27).astype(int) + 11 * (np.abs(x) < np.abs(z)) + 23 * which
    clock = cube.rng.random(200)[bead].astype(np.float32)
    grain = np.abs(((np.where(np.abs(x) < np.abs(z), x, z) + HALF) / 0.27) % 1 - 0.5).astype(np.float32)
    return {"hero": Hero("bass"), "score": Score(), "y": y, "post": post, "ring": ring, "top": top, "low": low, "under": under & ~post, "x": np.abs(x), "crown": top & (z > 0.9), "glass": np.where(z > 0.9, 1.0, 0.38).astype(np.float32),
            "rail": ~post, "way": way.astype(np.float32), "thin": thin, "around": around, "spread": spread, "clock": clock, "grain": grain,
            "level": -1.3, "creep": 0.0, "push": 0.0, "slow": 0.0, "jet": 0.0, "jets": [], "at": 0, "spin": 0.0, "turn": 0.0,
            "heat": [], "lamp": 0.0, "note": 0.0, "count": 0, "calm": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats, y = f.dt / s.span, st["y"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["jets"], st["heat"] = [], []
        st.update(level=-1.3, lamp=0.0, creep=0.0, slow=0.0, count=0, jet=0.0)

    def ease(name, to, up, down=None):
        st[name] = float(st[name] + (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up))))

    storm = s.storm > 0.6
    scene = (int(s.scene) + 2 * (s.drops > 1)) % 4 if storm else -1
    ease("calm", s.drive < 0.5, 3, 0.5)
    ease("lamp", storm, 0.05, 6)
    ease("note", 0.0, 0.5)
    lamp, calm = st["lamp"], st["calm"]
    if h.note and alive > 0.1:
        st["note"], st["count"] = 1.0, st["count"] + 1
        st["push"] += 0.55 if storm else 0.35
        if storm and scene in (0, 1):
            st["jet"] = 1.0
    if s.drop:
        st["level"], st["jet"], st["note"], st["heat"], st["at"] = -0.35, 1.0, 1.0, [], st["at"] + 1
    # it fills when nothing's happening and empties itself while the bass plays
    if storm:
        ease("level", -0.80, 70)
    else:
        ease("level", 0.35 if calm > 0.5 else -0.35, 24)
    level = st["level"]
    shove = st["push"] * (1 - np.exp(-beats / 0.35))
    st["push"] = float(st["push"] - shove)
    st["creep"] = float((st["creep"] + shove + beats * 0.09) % 2.0)

    # --- the liquid: dark, flat, with one hard line on it ---
    body = y < level
    rgb += c["midnight"] * (body * st["glass"] * (0.34 + 0.10 * s.ear.rumble) * (1 - 0.35 * lamp) * alive * s.light)[:, None]
    line = np.clip(1.7 - np.abs(y - level) / 0.035, 0, 1) * st["post"]
    rgb += c["silver"] * (line * (0.75 + 0.35 * st["note"]) * alive * s.hero_light)[:, None]

    # the kick knocks a slab of light down through it, the snare throws a crown along the front lip
    hot = c["film"] + (c["ember"] - c["film"]) * lamp
    deep = (1 - s.ear.thump) * 1.1
    slab = body * np.clip(1.5 - np.abs((level - y) - deep) / 0.16, 0, 1)
    rgb += hot * (slab * s.ear.thump ** 0.5 * (0.35 + 0.65 * s.drive) * 0.9 * alive * s.light)[:, None]
    if s.ear.crack > 0.03:
        reach = 1.45 * (1 - s.ear.crack ** 2)
        crown = st["crown"] * np.clip(1.5 - np.abs(st["x"] - reach) / 0.16, 0, 1)
        rgb += c["silver"] * (crown * s.ear.crack ** 0.5 * s.drive * alive * s.light)[:, None]

    # --- the film: thin, up the inside, over the lip, down the outside ---
    film = 1.0 if not storm else (0.55, 0.45, 0.0, 0.35)[scene]
    if film and (s.opened > 8 or calm > 0.5):
        gone = (st["way"] - st["creep"]) % 2.0      # long fingers of film, one behind another
        finger = np.clip(1 - gone / 0.6, 0, 1) ** 0.7
        head = np.clip(2 - np.abs(gone - 0.04) / 0.035, 0, 1)
        near = (st["glass"] > 0.9) | (lamp < 0.3) & (calm > 0.5)   # all round in the quiet, else on the crowd's side
        dry = near & st["thin"] & (y > level) & ((st["way"] > level + HALF) & (st["way"] < 5.6))
        rgb += c["film"] * (dry * finger * (0.40 + 0.35 * st["note"]) * film * alive * s.light)[:, None]
        rgb += c["silver"] * (dry * head * (0.7 + 0.5 * st["note"]) * film * alive * s.hero_light)[:, None]
    # beads swell underneath, then let go and are gone
    st["slow"] = float(st["slow"] + beats / 16)
    grow = (st["slow"] + st["clock"]) % 1.0
    size = np.where(grow < 0.92, 0.46 * grow, 0.0)
    bead = st["under"] * np.clip((size - st["grain"]) * 12, 0, 1)
    rgb += c["silver"] * (bead * (0.45 + 0.35 * st["note"]) * alive * s.light * (1 - 0.6 * lamp))[:, None]

    if lamp < 0.03:
        return
    lit = lamp * alive * s.light
    warm = c["ember"] + (c["lamp"] - c["ember"]) * np.clip((y - level)[:, None] / 1.8, 0, 1)
    # a warm skin just under the surface, where the lamp shines on it
    rgb += c["ember"] * (body * np.clip(1 - (level - y) / 0.22, 0, 1) * 0.55 * lit)[:, None]

    if scene in (0, 1):
        # --- the fountain: it stands, and its height is the bass ---
        if s.ear.beat and s.ear.beats % (8 if scene == 0 else 4) == 0:
            st["at"] += 1
        ease("jet", 0.62 + 0.38 * h.level if h.level > 0.25 else 0.35, 0.10, 0.9)
        tall = level + st["jet"] * (3.0 - level)       # beyond the lip it parts along the top
        here = st["at"] % 2
        posts = [1 + here] if scene == 0 else [1, 2, (0, 3)[here]]   # 1 and 2 are the crowd's side
        for j in posts:
            mine = (st["ring"] == j) & st["post"]
            up = mine & (y > level) & (y < tall)
            shaft = 0.78 + 0.35 * np.clip(1 - np.abs(tall - y) / 0.25, 0, 1)
            rgb += warm * (up * shaft * (0.8 + 0.4 * st["note"]) * lit)[:, None]
            over = (tall - 1.2) * 1.35
            if over > 0:
                run = st["spread"][j]
                part = st["top"] & (run < over) & (st["glass"] > 0.9)   # it parts along the front lip only
                tip = np.clip(2 - np.abs(run - over) / 0.05, 0, 1) * st["top"]
                rgb += c["lamp"] * ((part * 0.55 * (st["rail"] | (st["ring"] == j)) + tip * 0.9) * lit)[:, None]
    elif scene == 2:
        # --- quantised vortices: every one the same, at the lip and at the foot, never between places ---
        many = 12 + 4 * (int(s.since) // 16 % 2)
        if h.note:
            st["turn"] += 0.5
        step = st["turn"] * (1 - np.exp(-beats / 0.10))
        st["turn"] = float(st["turn"] - step)
        st["spin"] = float((st["spin"] + step + beats * 0.125) % many)
        for band, sign in ((st["top"], 1), (st["low"], -1)):
            cell = np.abs((st["around"] * many - sign * st["spin"]) % 1.0 - 0.5)
            core = band * np.clip((0.17 + 0.10 * st["note"] - cell) * 16, 0, 1)
            rgb += (c["lamp"] if sign > 0 else c["silver"]) * (core * (0.75 + 0.45 * st["note"]) * lit)[:, None]
        # the posts carry the thread of each vortex, twisting
        coil = np.abs((st["around"] * many - st["spin"] * np.clip(-y, -1, 1)) % 1.0 - 0.5)
        thread = st["post"] & ~st["top"] & ~st["low"] & (y > level)
        rgb += c["film"] * (thread * np.clip((0.10 - coil) * 16, 0, 1) * 0.7 * lit)[:, None]
    elif scene == 3:
        # --- second sound: heat crossing the liquid as hard waves, one a note ---
        ease("level", 0.7, 6)
        if h.note or s.ear.kick and not st["heat"]:
            st["heat"] = st["heat"][-5:] + [0.0]
        st["heat"] = [t + beats * 0.75 for t in st["heat"] if t < 3.2]
        for t in st["heat"]:
            band = np.clip(2.4 - np.abs((level - y) - t) / 0.055, 0, 1) * body
            echo = np.clip(2.4 - np.abs((level - y) - t + 0.22) / 0.03, 0, 1) * body
            rgb += c["lamp"] * (band * 1.0 * lit)[:, None] + c["ember"] * (echo * 0.6 * lit)[:, None]
