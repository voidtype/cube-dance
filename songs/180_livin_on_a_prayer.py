"""A dockside at night. The voice is a welder's arc: one blue-white point that strikes on every
syllable, leaves a seam cooling from orange to red, throws broken sparks and drips metal into the
black harbour along the floor. The intro is only that arc. In the verses a cargo crate swings from
a crane, seen just where the frame cuts it, while Tommy (gold) and Gina (rose) hold up lamps in
opposite corners and, as the chorus nears, reach for each other.

The chorus is people holding hands: six arms in a zigzag round the cube, gold from one corner and
rose from the next, rushing in to clasp on the drop and swaying from then on, with the arc now
welding the hands shut. In the second they take turns, gold arms for a bar and rose the next, the
other only holding out a hand. On the third, the key change, a bar of light is winched from the
water to the roof, everyone's arms go up after it and they link hands along the top at dawn.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, box, inside, skin, turned

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "Livin' On A Prayer", "artist": "Bon Jovi", "bpm": 122.69, "seconds": 249}
SWATCHES = {"arc": "#cfe6ff", "seam": "#ff6a10", "ember": "#8c0a04", "tommy": "#ffa01e",
            "gina": "#ff1f62", "harbour": "#06566e", "steel": "#1f7fa8", "dawn": "#7a3cff"}
KNOBS = {"sparks": Knob(1.0, 0, 1.5), "sway": Knob(1.0, 0, 2)}
PADS = {"strike": Pad("fire", "arc"), "hoist": Pad("fire", "dawn")}


def setup(cube):
    links = []
    for a in range(8):
        for bit in (1, 2, 4):
            if not a & bit:
                b = a | bit
                # gold always starts at a corner of one kind, rose at the other
                ends = (a, b) if bin(a).count("1") % 2 == 0 else (b, a)
                index, along = cube.route(*ends)
                links.append((ends, index, along.astype(np.float32)))
    post = [i for i, (e, _, _) in enumerate(links) if cube.corner_xyz[e[0], 1] != cube.corner_xyz[e[1], 1]]
    roof = [i for i, (e, _, _) in enumerate(links) if min(cube.corner_xyz[e[0], 1], cube.corner_xyz[e[1], 1]) > 0]
    # leave out two opposite corners and the other six make a zigzag ring
    zigzag = [[i for i, (e, _, _) in enumerate(links) if c not in e and 7 - c not in e] for c in (0, 1, 2, 4)]
    rails = cube.xyz01[:, 1] < 0.035
    dust = [i for i in np.array_split(cube.rng.permutation(cube.n), 3)]
    return {"dust": [(i, cube.xyz[i].astype(np.float32)) for i in dust], "rails": rails, "floor": np.flatnonzero(rails), "hero": Hero("voice", 260, 1300), "score": Score(), "at": Place(cube), "links": links,
            "post": post, "roof": roof, "zigzag": zigzag, "torch": Walkers(cube, 1),
            "heat": np.zeros(cube.n, np.float32), "bursts": [], "drips": [], "clock": 0.0,
            "chorus": 0.0, "hand": 0, "arc": 0.0, "point": cube.corner_xyz[0].copy(), "near": 0.0, "hoist": 99.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, xyz = st["hero"], st["at"], f.cube.xyz
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st["bursts"].clear(), st["drips"].clear()
        st["heat"][:] = 0
        st["hoist"], st["chorus"] = 99.0, 0.0
    alive = min(1.0, 4 * f.energy)
    st["clock"] += beats
    clock = st["clock"]
    singing = s.drops > 0 and s.storm > 0.7
    st["chorus"] += (singing - st["chorus"]) * (1 - np.exp(-f.dt / (0.04 if singing else 0.5)))
    chorus = st["chorus"]
    lifted = s.drops >= 3
    if s.drop and lifted or f.pad["hoist"].pressed:
        st["hoist"] = 0.0
    st["hoist"] += beats
    hoist = st["hoist"]
    people = np.stack((c["tommy"], c["gina"]))
    add = np.zeros_like(rgb)

    # --- the harbour: a few broken reflections sliding on the floor rails
    rails, floor = st["rails"], st["floor"]
    x, z = g.x[floor], g.z[floor]
    ripple = np.sin(9 * x + 7 * z + 0.5 * clock) * np.sin(5 * x - 6 * z - 0.31 * clock)
    add[floor[ripple > 0.45]] += (c["dawn"] if lifted else c["harbour"]) * float((0.3 + 0.35 * ear.rumble) * alive)

    # --- verses: the crate on its crane, and two lamps
    verse = (1 - chorus) * min(1.0, s.opened / 6) * alive
    if verse > 0.02:
        swing = np.sin(clock * np.pi / 8)
        side = 1 if s.scene % 2 else -1
        crate = box(turned(xyz, yaw=0.5 * swing, roll=0.22 * swing,
                           at=(1.15 * swing, 0.8 * np.clip(2.2 * np.sin(clock * np.pi / 32), -1, 1), 1.1 * side)), 0.85, 0.6, 0.7)
        add += (skin(crate, 0.09) + inside(crate) * (0.3 + 0.25 * ear.thump))[:, None] * c["steel"] * verse
        for who, corner in enumerate((0, 6)):  # one lamp a beat, across the water from each other
            glow = ear.thump if ear.beats % 2 == who else 0.12
            add += (g.gaps[:, corner] < 0.12 + 0.16 * glow)[:, None] * people[who] * (0.25 + 0.75 * glow) * verse
        reach = np.clip(1 - s.togo / 16, 0, 1)  # the chorus is coming and they've nearly touched
        if reach > 0:
            for k in st["zigzag"][1][:6:2]:
                _, index, along = st["links"][k]
                for who, d in enumerate((along, 1 - along)):
                    add[index] += (d < 0.46 * reach)[:, None] * people[who] * (0.25 + 0.5 * (d > 0.46 * reach - 0.08))[:, None] * verse

    # --- chorus: hands across the frame
    ring = st["zigzag"][(s.scene if s.drops < 2 else s.scene * 2 + 1 + (clock // 16 % 2 > 0)) % 4]
    roof = lifted and s.scene % 2 == 0
    if roof:
        ring = st["roof"]
    middle = 0.5 + 0.17 * f.knob["sway"] * np.sin(clock * np.pi / 2)
    rush = np.clip(0.5 + s.since * 2, 0, 1) if s.since < 1 else 1.0
    level = min(1.0, hoist / 3.5) ** 0.7
    clasp = float(np.exp(-max(0.0, s.since - 1) / 1.5))  # they grab hold with everything, then ease off
    if roof and hoist < 5:  # nobody's up there until the winch arrives
        rush = float(np.clip((hoist - 3) / 1.2, 0, 1))
    clasps = []
    if chorus > 0.02:
        grip = 0.07 * (1 - ear.thump)
        for n, k in enumerate(ring):
            ends, index, along = st["links"][k]
            m = middle if n % 2 else 1 - middle
            a, b = f.cube.corner_xyz[list(ends)]
            clasps.append((a + (b - a) * m).astype(np.float32))
            for who, (d, full) in enumerate(((along, m), (1 - along, 1 - m))):
                # second chorus: he sings, she answers. The one who waits only holds out a hand
                waits = s.drops == 2 and s.since > 4 and int(s.since // 4) % 2 == who
                tip = full * rush - grip
                arm = (d < tip) & (d > (tip - 0.11 if waits else 0.10))
                bright = np.where(d > tip - 0.11, 1.0, min(1.0, 0.34 + 0.25 * ear.thump + 0.66 * clasp)) * arm
                add[index] += bright[:, None] * people[who] * chorus * alive
        if roof and hoist >= 3.5:  # arms in the air, a wave going round
            for n, k in enumerate(st["post"]):
                ends, index, along = st["links"][k]
                low = 0.42 + 0.22 * np.sin(clock * np.pi / 2 + n * np.pi / 2)
                y = g.up[index]
                on = (y > low) & (y < min(low + 0.3, level))
                add[index] += on[:, None] * people[n % 2] * 0.75 * chorus * alive
    if hoist < 5:  # the key change: a bar of dawn winched from the water to the roof
        bar = np.abs(g.up - level) < 0.045
        quay = (g.up < 0.09) * float(np.exp(-hoist / 1.5))  # it breaks the water with the whole harbour alight
        add += np.maximum(bar, quay)[:, None] * (0.45 * c["arc"] + 0.55 * c["dawn"]) * np.clip(5 - hoist, 0, 1)
        for n, k in enumerate(st["post"]):  # and four of them haul it up, hand over hand
            index = st["links"][k][1]
            y = g.up[index]
            haul = (y > max(0.09, level - 0.75)) & (y < level - 0.08)
            add[index] += haul[:, None] * people[n % 2] * float(np.clip(4 - hoist, 0, 1) * alive)

    # --- the arc. It walks the frame alone, or hops from clasp to clasp
    torch = st["torch"]
    torch.move(beats * (0.07 + 0.22 * h.level) * alive)
    if h.note:
        st["hand"] += 1
    if chorus > 0.5 and clasps:
        st["point"] = clasps[(st["hand"] * 2 + st["hand"] // 3) % len(clasps)]
    else:
        st["point"] = torch.at[0].astype(np.float32)
    point = st["point"]
    strike = h.note and alive > 0.3 or f.pad["strike"].pressed
    st["arc"] = 1.0 if strike else st["arc"] * np.exp(-beats / 0.45)
    gap = np.linalg.norm(xyz - point, axis=1)
    burn = max(st["arc"], 0.75 * h.level * h.on) * alive
    heat = st["heat"]
    heat *= np.exp(-beats / (1.2 if chorus > 0.5 else 6.0))
    np.maximum(heat, (gap < 0.2) * burn, out=heat)

    if strike and (not st["bursts"] or st["bursts"][-1][1] > 0.5):
        st["bursts"].append([point.copy(), 0.0, st["hand"] * 0.37 % 1])
        if len(st["drips"]) < 4:
            foot = np.where(point[[0, 2]] >= 0, 1.0, -1.0)
            st["drips"].append([foot, max(0.1, float(point[1] / 2.6 + 0.5)), 0.0])
    if s.drop:
        st["bursts"] += [[p.copy(), 0.0, 0.2 * i] for i, p in enumerate(clasps)]
    sparks = np.zeros(f.cube.n, np.float32)
    for b in st["bursts"]:
        b[1] += beats / 1.6
        some, where = st["dust"][int(b[2] * 10) % 3]
        q = where - b[0]
        q[:, 1] += float(1.1 * b[1] ** 2)  # they fall as they fly
        shell = np.sqrt(np.square(q).sum(1)) - float(1.5 * b[1] ** 0.7)
        sparks[some[np.abs(shell) < 0.09]] += 1 - min(1, b[1])
    st["bursts"] = [b for b in st["bursts"] if b[1] < 1][-5:]
    for d in st["drips"]:
        d[2] += beats
        y = d[1] - 0.16 * d[2] ** 2
        foot = np.maximum(np.abs(g.x - d[0][0]), np.abs(g.z - d[0][1]))
        if y > 0:
            sparks += (foot < 0.14) * (g.up > y) * (g.up < y + 0.07) * 1.0
        else:  # it hits the water and a ring runs out
            out = d[2] - np.sqrt(d[1] / 0.16)
            ring_ = np.hypot(g.x - d[0][0], g.z - d[0][1])
            add += (rails * (np.abs(ring_ - 0.9 * out) < 0.07) * max(0, 1 - out / 2))[:, None] * c["steel"]
    st["drips"] = [d for d in st["drips"] if d[2] < 2 + np.sqrt(d[1] / 0.16)]

    add *= (1 - 0.35 * h.shine * (1 - 0.6 * chorus)) * s.light
    rgb += add
    seam = np.flatnonzero(heat > 0.06)
    warm = heat[seam, None]
    rgb[seam] += warm * (c["ember"] + (c["seam"] - c["ember"]) * np.clip(warm * 1.6 - 0.3, 0, 1)) * s.hero_light
    rgb += np.minimum(sparks, 1)[:, None] * c["seam"] * f.knob["sparks"] * s.hero_light
    core = np.clip(1.5 - gap / (0.14 + 0.24 * burn), 0, 1) * burn * s.hero_light
    rgb *= (1 - core)[:, None]
    rgb += core[:, None] * c["arc"]
