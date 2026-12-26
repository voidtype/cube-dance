"""Paper pagodas for the ancestors. On the floor, vermilion and gilt towers are folded up a storey at a time,
then a ragged ember line eats each one from the hem up: while the left one burns the right one is being built.
At the drop everything that burnt arrives whole on the ceiling, upside down in cool jade, and each kick lets it
down to the floor and draws it up again. The second drop has both at once, fire climbing to meet jade at a
white-hot seam, and in the third the jade storeys climb round the four posts like a stair. The melody is gilt
joss money, thrown along the front top edge, high notes to the right. The bass rocks a paper boat on the front floor."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ceremony", "artist": "Liquid Stranger/CloZee", "bpm": 180, "seconds": 312}
SWATCHES = {"vermilion": "#ff2408", "gilt": "#ffb52e", "ember": "#ff6a00", "jade": "#00d98b", "mist": "#b8ffe6",
            "ash": "#5a1408"}
TIERS = 6


def setup(cube):
    g = Place(cube)
    rail = np.asarray(cube.rails) & ~g.corner
    along_x = rail & (np.abs(g.z) > 0.8) & (np.abs(g.y) > 0.8)
    along_z = rail & ~along_x
    tower = ~rail
    fold = ((3.0 * g.x + 3.0 * g.z + 5.0 * g.y) % 1.0 > 0.5)  # the two sides of a crease
    ragged = 0.35 * np.sin(17 * g.x + 5 * g.y) + 0.3 * np.sin(23 * g.z + 2) + 0.5 * (g.grain - 0.5)
    front = g.z > 0.6
    return {"hero": Hero("lead", 300, 1000), "score": Score(), "at": g,
            "tower": tower, "which": (g.x > 0) + 2 * (g.z < 0), "ty": (g.y + 1) * 0.5 * TIERS * 0.9999,
            "shade": np.where(fold, 1.0, np.where(front, 0.4, 0.08)).astype(np.float32), "ragged": ragged, "side": along_z,
            "boat": along_x & front & (g.y < 0), "roof": front & (g.y > 0.72), "floor": (g.y < -0.8) & ~g.post & front,
            "ceiling": along_x & (g.y > 0), "near": np.where(front, 1.0, 0.6).astype(np.float32),
            "clock": 0.0, "sky": 0.0, "coins": [], "let": 0.0, "fire": 0.0}


def storeys(ty):
    """Walls, and the bright roof line that caps each one, with a dark gap above."""
    part = ty % 1.0
    return part < 0.48, (part >= 0.48) & (part < 0.68)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["coins"].clear()
        st["sky"] = 0.0
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.5 * (round(st["clock"]) - st["clock"])
    clock, ty, tower, near = st["clock"], st["ty"], st["tower"], st["near"]
    alive = min(1.0, 3 * f.energy)
    busy = float(np.clip(s.drive * 1.5 - 0.2, 0, 1))
    if not s.drops and s.opened < 24:  # the first few bars: low, unfinished houses
        busy *= 0.15 + 0.85 * s.opened / 24
    if s.drop:
        st["let"] = 1.0
    st["let"] = 1.0 if ear.kick and s.drive > 0.4 else st["let"] * np.exp(-beats / 1.7)
    st["fire"] = 1.0 if ear.snap else st["fire"] * np.exp(-beats / 0.7)
    # Heaven for the drop, and every other scene once there's been one
    heaven = s.drops > 0 and busy > 0.3 and (s.since < 64 or s.scene % 4 >= 2)
    st["sky"] = 1.0 if s.drop else st["sky"] + (heaven - st["sky"]) * (1 - np.exp(-beats / 1.5))
    sky, kind = st["sky"], (s.drops - 1) % 3
    # Before a drop the offerings shrink to a last ember
    left = float(np.clip((s.togo - 1) / 15, 0, 1)) if s.togo < 16 else 1.0
    ground = 1 - sky if kind != 1 or sky < 0.05 else 1.0
    wall, roof = storeys(ty)
    red, gold, hot, jade, pale = (np.zeros(f.cube.n, np.float32) for _ in range(5))

    seam = TIERS * (0.5 + 0.22 * np.sin(clock * np.pi / 8) + 0.16 * (ear.rumble - 0.5)) if kind == 1 and sky > 0.05 else None
    # --- the floor: folded, then burnt
    if ground > 0.02:
        for k in range(4):
            mine = tower & (st["which"] == k)
            ph = (clock + 4 * (k in (1, 2))) % 8
            n = np.floor(ph)
            built = TIERS * min(1.0, (n + 1 - (1 - (ph - n)) ** 4) / 4)
            burnt = TIERS * 1.15 * max(0.0, ph - 4) / 4 - 0.4
            tall = (0.34 + 0.66 * busy) * (0.3 + 0.7 * left)
            built, burnt = built * tall, burnt * tall
            if seam is not None:
                built, burnt = seam, seam * ((ph % 4) / 4) - 0.6
            line = burnt + 0.45 * st["ragged"]
            here = mine & (ty < built)
            paper = here & (ty > line)
            red += paper * wall * st["shade"] * 0.72
            gold += paper * roof * (0.5 + 0.5 * ear.thump)
            hot += here * np.clip(1.5 - np.abs(ty - line) / 0.24, 0, 1) * (burnt > -0.3)
            red += mine * (ty < line) * (g.grain > 0.93) * 0.35
        red, gold, hot = red * ground, gold * ground, hot * ground
        rock = 0.55 * np.sin(clock * np.pi / 8)  # the boat, longer the harder the bass pushes
        hull = np.abs(g.x - rock) < 0.16 + 0.34 * ear.rumble * (0.3 + 0.7 * left)
        gold += st["boat"] * hull * (0.35 + 0.65 * ear.rumble) * ground
        # the procession brings more paper down the sides towards the crowd
        walk = (g.z * 1.5 - clock * 0.25) % 1.0
        red += st["side"] * (walk < 0.26) * 0.55 * ground * busy * left
        # the crackle: flames along the floor on each snare
        lick = -1.0 + 0.9 * st["fire"] * (0.6 + 0.4 * np.sin(14 * g.x + 9 * g.z + 3 * clock))
        hot += (g.y < lick) * (g.z > -0.2) * st["fire"] * busy * left * 0.8 * ground
    # --- the ceiling: all of it whole again
    if sky > 0.02:
        down = TIERS * (0.45 + 0.55 * min(1.0, 1.3 * st["let"]))
        if s.since < 8:
            down = TIERS * 1.01
        turn = clock * 0.25 if kind != 2 else clock * 0.5 + 0.5 * np.array([0, 1, 3, 2])[st["which"]]
        w2, r2 = storeys(TIERS - ty + turn + 100)
        hang = tower & (TIERS - ty < down)
        if seam is not None:
            hang = tower & (ty > seam)
            hot += tower * np.clip(1.5 - np.abs(ty - seam) / 0.22, 0, 1) * sky * 0.9
        if kind == 2:  # one storey in two, climbing round the posts
            hang = hang & (np.floor(TIERS - ty + turn + 100) % 2 == 0) | tower & (ty > TIERS * 0.8)
        jade += hang * w2 * st["shade"] * sky * 0.85
        pale += hang * r2 * sky * (0.55 + 0.45 * ear.thump)
        lantern = np.abs((g.x * 2.5 + 0.5) % 1.0 - 0.5) < 0.16 + 0.24 * ear.rumble
        jade += st["ceiling"] * lantern * sky * 0.9
        jade += st["side"] * (g.y > 0) * ((g.z * 1.5 - clock * 0.25) % 1.0 < 0.26) * sky * 0.6
        red += st["floor"] * st["fire"] * sky * 0.8  # what is still burning below
    dim = alive * (0.35 + 0.65 * left) * near
    for v, name in ((red, "vermilion"), (gold, "gilt"), (hot, "ember"), (jade, "jade"), (pale, "mist")):
        rgb += np.multiply.outer((v * dim).astype(np.float32), c[name])
    rgb += np.multiply.outer((np.clip(hot - 0.75, 0, 1) * dim * 0.9).astype(np.float32), c["mist"])
    rgb *= s.light

    # --- joss money
    if h.note:
        st["coins"] = st["coins"][-4:] + [[0.0, 1.7 * h.pitch - 0.85]]
    if st["coins"]:
        rgb[st["roof"]] *= 1 - 0.75 * h.shine
    for coin in st["coins"]:
        coin[0] += 0 if h.on and coin is st["coins"][-1] else beats
        glow = np.exp(-coin[0] / 0.8)
        if glow > 0.04:
            leaf = st["roof"] * (np.abs(g.x - coin[1]) < 0.12 + 0.10 * glow) * glow * s.hero_light * alive
            rgb += np.multiply.outer(leaf.astype(np.float32), c["gilt"] * 1.3 + 0.25)
