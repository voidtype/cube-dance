"""An absurdly posh tree, and the jelly it turns out to be made of.

One sapling grows out of a single bottom corner: a racing-green trunk up one post, boughs along the
top, tips that droop. Every plucked note gilds one leaf, a hard gold block, and shakes a bead of sap
loose that runs home down the boughs. When the song stops for breath the tree dims and a monocle sits
in one top corner, pearl glass in a gold rim, a chain of beads creeping down from it.

Two beats before the drop everything goes out but the monocle, falling down its post. It lands on the
one and a claret jelly heaves up around it, a slanted pearl and gold wedge at first. It's a real
wobbling mass in a swirled mould: every growl of the bass turns the swirl and shoves it, so it slides
off the table on one side. Later scenes turn the tree itself to jelly, puff topiary balls out of three
corners, spin a gold plate that nearly falls over and hang the jelly from the ceiling. After that the
tree grows back as pudding, claret wood with pearl leaves. The second drop serves two jellies, one
hanging, leaning opposite ways, and pearl wherever they squash into each other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, slab, turned

API = 1
SONG = {"title": "Pish Posh", "artist": "Mr. Bill, Of The Trees", "bpm": 160, "seconds": 245}
SWATCHES = {"green": "#00702c", "gold": "#ffa51c", "claret": "#c80034", "rose": "#ff4a78",
            "pearl": "#e6f2ff", "lime": "#7dff3c"}
KNOBS = {"wobble": Knob(1.0, 0.2, 1.8)}
PADS = {"poke": Pad("fire", "rose"), "monocle": Pad("hold", "pearl")}
ROOTS = (5, 0, 4, 1)  # bottom corners, crossing the lawn each time
FULL = 3.5            # how long a grown tree is, in edges


def plant(cube, root):
    """How far each light is from the root along the boughs (99 if there's no bough), and its leaves."""
    far = np.full(cube.n, 99.0, np.float32)
    top = root ^ 2
    boughs = [(root, top, 0, 1), (top, top ^ 4, 1, 1), (top, top ^ 1, 1, 1),
              (top ^ 4, root ^ 4, 2, 0.62), (top ^ 1, top ^ 5, 2, 1), (top ^ 5, root ^ 5, 3, 0.4)]
    leaves = []
    for a, b, start, length in boughs:
        idx, along = cube.route(a, b)
        on = along <= length
        far[idx[on]] = np.minimum(far[idx[on]], start + along[on])
        for place in (0.34, 0.56, 0.78):
            if place < length:
                leaves.append((start + place, idx[np.abs(along - place) < 0.055]))
    leaves.sort(key=lambda leaf: leaf[0])
    return far, leaves


def setup(cube):
    lens = []
    for root in ROOTS:
        c = root ^ 7  # the top corner furthest from the root
        gap = np.linalg.norm(cube.xyz - cube.corner_xyz[c], axis=1)
        a, down = cube.route(c, c ^ 2)
        b, over = cube.route(c ^ 2, c ^ 2 ^ 4)
        lens.append((gap, np.concatenate((a, b)), np.concatenate((down, 1 + over)), a, down))
    return {"bass": Hero("bass", 45, 260), "pluck": Hero("lead", 350, 1100), "score": Score(), "at": Place(cube),
            "trees": [plant(cube, r) for r in ROOTS], "lens": lens, "which": 0, "grow": 0.35, "wilt": 0.0,
            "gild": np.zeros(20), "next": 0, "lean": np.zeros(2), "push": np.zeros(2), "tall": 0.0, "rise": 0.0,
            "way": 0.0, "clock": 0.0, "eye": 0.0, "jelly": 0.0, "puff": np.zeros(3), "turn": 0, "since": 999.0, "drops": 0, "loud": 0.0, "hush": 0.0, "dish": False,
            "sap": np.full(6, -1.0), "spill": 0, "swirl": 0.0, "stir": 0.0, "fell": False, "poked": 99.0, "poke": 0, "spot": 0}


def springs(q, beats, height):
    """The jelly: a heavy thing on a soft base. Swings about once in two beats and takes a few to settle."""
    steps = max(1, int(np.ceil(beats / 0.04)))
    d = beats / steps
    for _ in range(steps):
        q["push"] += d * (-14.0 * q["lean"] - 1.0 * q["push"])
        q["lean"] += d * q["push"]
        q["rise"] += d * (-50.0 * (q["tall"] - height) - 3.6 * q["rise"])
        q["tall"] += d * q["rise"]
    np.clip(q["lean"], -0.75, 0.75, out=q["lean"])


def mould(xyz, lean, tall, flip=False, slop=0.16):
    """Inside a tiered jelly standing on the floor (or hung from the ceiling), how high up it, and its lid."""
    up = (1.32 - xyz[:, 1] if flip else xyz[:, 1] + 1.32) / 2.64
    bend = 0.42 + 0.58 * np.maximum(up, 0) ** 1.4  # the foot slides on the table too
    tier = up / max(tall, 0.05) * 3
    wide = 1.40 - 0.10 * np.floor(np.clip(tier, 0, 2))
    out = np.maximum(np.abs(xyz[:, 0] - lean[0] * bend), np.abs(xyz[:, 2] - lean[1] * bend)) - wide
    # The top surface slops the other way
    lid = up - tall - slop * (xyz[:, 0] * lean[0] + xyz[:, 2] * lean[1])
    return inside(np.maximum(out, lid * 2.64), 0.03), tier, (out < 0) & (np.abs(lid) < 0.028)


def render(f, rgb):
    q, c, xyz = f.state, f.colour, f.cube.xyz
    g, bass, pluck = q["at"], q["bass"], q["pluck"]
    s = q["score"].follow(f, bass)
    ear, beats = s.ear, f.dt / s.span * (0 if f.freeze else 1)
    pluck.hear(f.audio, ear, f.dt, s.span)
    alive = min(1.0, 12 * f.energy)
    if f.discontinuity:
        q["gild"][:] = 0
        q["lean"][:] = q["push"][:] = 0
        q["sap"][:] = -1
        q.update(fell=False, since=999.0, drops=0, dish=False, tall=0.0, rise=0.0, grow=0.8, wilt=0.0, jelly=0.0)
        q["poked"] = 99.0
    q["clock"] += beats
    q["poked"] += beats
    # One pudding per course: a gap in the bass during a drop isn't a new drop
    q["since"] += beats
    drop = s.drop and q["since"] > 96
    if drop:
        q["since"], q["loud"], q["dish"] = 0.0, 0.0, True
        q["drops"] += 1
        q["eye"] = 0.0  # it has just fallen in
    since = q["since"]
    # The jelly stays on the table while the song stays loud, even where the bass leaves holes
    q["loud"] = max(q["loud"], f.energy)
    q["hush"] = q["hush"] + beats if f.energy < 0.5 * q["loud"] else 0.0
    if since > 8 and s.storm < 0.6 and q["hush"] > 5:
        q["dish"] = False
    served = q["dish"] or s.storm > 0.6
    way = -1 if f.reverse else 1

    if f.pad["poke"].pressed:
        q["poked"], q["poke"] = 0.0, q["poke"] + 1
        q["spot"] = ROOTS[q["which"]] ^ (4, 1, 5)[q["poke"] % 3]  # a bottom corner the tree isn't in

    # Every growl shoves the jelly, a new way each time
    if bass.note or drop or f.pad["poke"].pressed:
        q["way"] += way * 2.4
        hard = (4.2 if drop or f.pad["poke"].pressed else 2.0) * f.knob["wobble"] * (0.5 + 0.5 * served)
        q["push"] += hard * np.array([np.cos(q["way"]), np.sin(q["way"])])
        q["turn"] = (q["turn"] + 1) % 3
        q["puff"][q["turn"]] = 1.0
        q["stir"] += way * 0.4
    q["swirl"] += (q["stir"] - q["swirl"]) * (1 - np.exp(-beats / 0.2))
    q["puff"] *= np.exp(-beats / 0.9)
    if drop:
        # Lands already leaning, a new way each time: high on one side, off the table on the other
        q["tall"], q["rise"] = 0.62, 1.5
        q["lean"][:] = (0.62, -0.45) if q["drops"] % 2 else (-0.45, 0.62)
    springs(q, beats, 0.62 + 0.16 * bass.level)
    q["jelly"] += (float(served) - q["jelly"]) * (1 - np.exp(-beats / 0.08)) if beats else 0
    jelly, tree = q["jelly"], 1 - q["jelly"]
    lean = q["lean"]
    calm = s.drive < 0.5 and not served
    q["eye"] += (float(calm and s.calm > 4 or f.pad["monocle"].held) - q["eye"]) * (1 - np.exp(-beats / 1.2))
    eye = q["eye"]

    # --- the tree: it grows, holds, and withers from the root while the next is planted ---
    q["grow"] += beats * (0.030 + 0.045 * s.drive) * (alive > 0.1)
    if q["grow"] > FULL + 1.2:
        q["wilt"] += beats * 0.7
    if q["wilt"] > FULL:
        q["which"] = (q["which"] + 1) % 4
        q["grow"], q["wilt"], q["next"] = 0.9, 0.0, 0
        q["gild"][:] = 0
    far, leaves = q["trees"][q["which"]]
    grown = [i for i, leaf in enumerate(leaves) if q["wilt"] < leaf[0] < q["grow"]]
    if (pluck.note or ear.snap or bass.note and s.drive > 0.5) and grown:
        q["next"] = (q["next"] + way) % len(grown)
        q["gild"][grown[q["next"]]] = 1.0
        q["sap"][q["spill"]] = leaves[grown[q["next"]]][0]
        q["spill"] = (q["spill"] + 1) % 6
    q["gild"] *= np.exp(-beats / 1.6)
    q["sap"] -= beats * 0.6

    scene = int(since // 32) % 4
    second = q["drops"] >= 2
    if second:
        scene = (0, 2, 3, 1)[scene]
    pudding = q["drops"] > 0  # what grows back after the first course
    wood_tint, leaf_tint, sap_tint = (c["claret"], c["pearl"], c["rose"]) if pudding else (c["green"], c["gold"], c["lime"])
    if tree > 0.02:
        alive_wood = (far < q["grow"]) & (far > q["wilt"])
        # Bark in rings, so a trunk reads as a living thing and not as a lit pole
        rings = ((far * 9 - 0.12 * q["clock"]) % 1.0) < 0.62
        wood = alive_wood * (0.12 + 0.88 * rings) * (0.34 + 0.4 * ear.thump * s.drive) * (1 - 0.6 * eye)
        rgb += wood_tint * (wood * tree * alive)[:, None]
        tip = np.clip(1.5 - np.abs(far - q["grow"]) * 22, 0, 1)
        for bead in q["sap"][q["sap"] > q["wilt"]]:
            tip = np.maximum(tip, np.clip(1.5 - np.abs(far - bead) * 30, 0, 1))
        rgb += sap_tint * (tip * 0.9 * tree * alive)[:, None]

    # --- the monocle ------------------------------------------------------------------------
    gap, chain, along, post, down = q["lens"][(q["which"] + 2 * (q["drops"] % 2)) % 4]
    if eye > 0.02:
        rim = np.clip(1.5 - np.abs(gap - 0.54) / 0.07, 0, 1)
        glass = gap < 0.46
        slide = (xyz[:, 0] - xyz[:, 1] * 0.6 + xyz[:, 2] * 0.5)
        slide = slide - slide[gap.argmin()]
        glint = np.abs(slide - (q["clock"] / 8 % 1.0 * 4.0 - 1.2)) < 0.09
        look = 0.30 + 0.45 * pluck.level
        # The second time it's an eyeful of jelly: rose glass, pearl rim
        metal, lens = (c["pearl"], c["rose"]) if pudding else (c["gold"], c["pearl"])
        rgb += metal * (rim * eye * alive)[:, None]
        rgb += lens * (glass * (look + glint) * eye * alive)[:, None]
        # Beads creep down the chain
        swing = 0.05 * np.sin(q["clock"] * np.pi / 4) * along
        bead = ((along - swing - q["clock"] / 16) * 5 % 1.0 < 0.26) & (along > 0.22) & (along < 1.5)
        rgb[chain] += metal * (bead * 0.55 * eye * alive)[:, None]

    # --- the jelly ----------------------------------------------------------------------------
    if jelly > 0.02:
        glow = (0.68 + 0.30 * bass.level + 0.23 * ear.thump) * jelly
        landing = since < 2  # the first two beats are whole and bright, then the swirl cuts it up
        slop = 0.16 + 0.22 * float(np.exp(-since / 3))
        if scene == 0:
            hang = not second and since >= 128  # the last course of the first drop is served upside down
            tints = (c["rose"], c["pearl"], c["gold"]) if landing else (c["claret"], c["rose"], c["gold"])
            jellies = [(lean, q["tall"] * (0.92 if second else 1), hang, tints)]
            if second:
                jellies.append((-lean, q["tall"] * 0.78, True, (c["green"], c["lime"], c["gold"])))
            bodies = []
            for tilt, tall, flip, colours in jellies:
                body, tier, rim = mould(xyz, tilt, tall, flip, slop)
                seam = (tier % 1.0 > 0.14) | (tier < 1)  # a dark line between the tiers
                if not landing or flip:
                    turn = 7 * g.around + (-1 if flip else 1) * (0.55 * tier + q["swirl"])
                    seam = seam & (turn % 1.0 < (0.40 if second else 0.50) + 0.22 * bass.level)
                for k, tint in enumerate(colours):
                    here = body * seam * (np.floor(np.clip(tier, 0, 2.9)) == k)
                    rgb += tint * (here * (jelly if landing else glow) * (1.0, 0.75, 0.9)[k])[:, None]
                rgb[rim] = c["pearl"] * jelly
                bodies.append(body)
            if second:  # where they squash into each other
                both = bodies[0] * bodies[1] > 0.5
                rgb[both] = c["pearl"] * jelly
        elif scene == 1:  # the tree is jelly too: its slices stretch and bunch as it sways
            whole = far < 9
            sway = lean[0] + lean[1]
            slices = np.sin(2 * np.pi * (far * 3.0 + 1.5 * sway * np.sin(far * 2.2) - 0.25 * q["clock"]))
            fat = slices > 0.25 - 0.7 * bass.level
            rgb += c["claret"] * (whole * fat * glow * 1.2)[:, None]
            rgb += c["rose"] * (whole * (slices > 0.93 - 0.3 * bass.level) * glow)[:, None]
        elif scene == 2:  # topiary: three clipped balls take turns to puff up
            base = ROOTS[q["which"]]
            for k, corner in enumerate((base, base ^ 7, base ^ 6 if second else base ^ 3)):
                size = 0.60 + 0.75 * q["puff"][k] + 0.25 * abs(lean[k % 2])
                d = ball(xyz - f.cube.corner_xyz[corner], size)
                clipped = (np.floor((xyz[:, 1] + 3) * 9 + 1.5 * sum(lean)) % 2 == 0)
                rgb += c["green"] * (inside(d) * (0.35 + 0.65 * clipped) * glow * 1.1)[:, None]
                rgb += c["gold"] * (skin(d, 0.07) * jelly)[:, None]
        else:  # a gold plate spinning on its rim, and what's left of the pudding
            tip = 0.28 + 0.75 * float(np.hypot(*lean))
            p = turned(xyz, yaw=way * q["clock"] * np.pi / 4, pitch=tip, at=(0, 0.35, 0))
            plate = slab(p, 0.15)
            rgb += c["gold"] * (inside(plate) * (0.7 + 0.3 * bass.level) * jelly)[:, None]
            rgb += c["pearl"] * (inside(plate) * (np.abs(p[:, 0]) < 0.25) * jelly * 0.7)[:, None]
            body, tier, _ = mould(xyz, lean, 0.26 + 0.12 * bass.level)
            rgb += (c["lime"] if second else c["claret"]) * (body * ((7 * g.around + 0.55 * tier + q["swirl"]) % 1.0 < 0.55) * glow)[:, None]
    rgb *= s.light

    # --- the monocle falls: alone in the dark for two beats, and lands on the drop ---
    q["fell"] = s.togo < 2 and since > 96 and not served
    if q["fell"]:
        rgb[:] = 0
        head = (1 - s.togo / 2) ** 2
        falling = np.clip(1.5 - np.abs(down - head) * 12, 0, 1) * alive
        rgb[post] = c["pearl"] * falling[:, None]

    # --- gilded leaves, last so they stay on top ---
    show = (not q["fell"]) * s.hero_light * alive * (tree + jelly * (scene == 1))
    if show > 0.02:
        for i in grown if tree > 0.5 else range(len(leaves)):
            shine = q["gild"][i]
            if shine > 0.06:
                idx = leaves[i][1]
                rgb[idx] = rgb[idx] * (1 - show) + (leaf_tint * (0.08 + 0.92 * shine)
                                                    + c["pearl"] * 0.5 * max(0.0, shine - 0.75) * 4) * show

    # --- poked with no jelly on the table: a helping plops out of the lawn beside the tree, quivers and sinks ---
    if q["poked"] < 4 and tree > 0.5:
        age = q["poked"]
        quiver = 0.30 * f.knob["wobble"] * float(np.exp(-age / 1.6) * np.cos(2 * np.pi * age / 1.5))
        size = 1.35 * min(1.0, (4 - age) / 1.5)
        spot = f.cube.corner_xyz[q["spot"]]
        # Flat and wide, then tall and thin: what it loses in height it gains in girth
        away = np.linalg.norm((xyz - spot) / np.array([1 + quiver, 1 - quiver, 1 + quiver]), axis=1) - size
        rgb[away < 0] = 0  # dark lines between the tiers
        rgb[(away < 0) & (away * 4 % 1.0 > 0.2)] = c["rose"]
        rgb[np.abs(away + 0.05) < 0.05] = c["pearl"]
    np.clip(rgb, 0, 1, out=rgb)
