"""An absurdly posh tree, and the jelly it turns out to be made of.

One sapling grows out of a single bottom corner: a racing-green trunk up one post, boughs along the
top, tips that droop. Every plucked note gilds the next leaf, a hard gold block. When the song stops
for breath the tree dims and a monocle sits in one top corner, pearl glass in a gold rim, a glint
sliding over it and a chain of beads swinging below.

At the drop the monocle pops out and falls down its post into a claret jelly that springs up in
three tiers. The jelly is a real wobbling mass: every growl of the bass shoves it, so it leans out
of the frame on one side and into it on the other. Later scenes turn the tree itself to jelly, puff
topiary balls out of three corners and spin a gold plate that nearly falls over. The second drop
serves two jellies, one hanging from the ceiling, leaning against each other.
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
            "way": 0.0, "clock": 0.0, "eye": 0.0, "jelly": 0.0, "puff": np.zeros(3), "turn": 0, "since": 999.0, "drops": 0, "loud": 0.0, "hush": 0.0, "dish": False}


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


def mould(xyz, lean, tall, flip=False):
    """Inside a tiered jelly standing on the floor (or hung from the ceiling), and how high up it."""
    up = (1.32 - xyz[:, 1] if flip else xyz[:, 1] + 1.32) / 2.64
    bend = np.maximum(up, 0) ** 1.4
    tier = up / max(tall, 0.05) * 3
    wide = 1.40 - 0.10 * np.floor(np.clip(tier, 0, 2))
    out = np.maximum(np.abs(xyz[:, 0] - lean[0] * bend), np.abs(xyz[:, 2] - lean[1] * bend)) - wide
    # The top surface slops the other way
    lid = up - tall - 0.16 * (xyz[:, 0] * lean[0] + xyz[:, 2] * lean[1])
    return inside(np.maximum(out, lid * 2.64), 0.03), tier, lid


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
        q.update(since=999.0, drops=0, dish=False, tall=0.0, rise=0.0, grow=0.8, wilt=0.0, jelly=0.0)
    q["clock"] += beats
    # One pudding per course: a gap in the bass during a drop isn't a new drop
    q["since"] += beats
    drop = s.drop and q["since"] > 96
    if drop:
        q["since"], q["loud"], q["dish"] = 0.0, 0.0, True
        q["drops"] += 1
    since = q["since"]
    # The jelly stays on the table while the song stays loud, even where the bass leaves holes
    q["loud"] = max(q["loud"], f.energy)
    q["hush"] = q["hush"] + beats if f.energy < 0.5 * q["loud"] else 0.0
    if since > 8 and s.storm < 0.6 and q["hush"] > 5:
        q["dish"] = False
    served = q["dish"] or s.storm > 0.6
    way = -1 if f.reverse else 1

    # Every growl shoves the jelly, a new way each time
    if bass.note or drop or f.pad["poke"].pressed:
        q["way"] += way * 2.4
        hard = (4.2 if drop or f.pad["poke"].pressed else 2.0) * f.knob["wobble"] * (0.5 + 0.5 * served)
        q["push"] += hard * np.array([np.cos(q["way"]), np.sin(q["way"])])
        q["turn"] = (q["turn"] + 1) % 3
        q["puff"][q["turn"]] = 1.0
    q["puff"] *= np.exp(-beats / 0.9)
    if drop:
        q["tall"], q["rise"] = 0.25, 5.0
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
        q["wilt"] += beats * 0.35
    if q["wilt"] > FULL:
        q["which"] = (q["which"] + 1) % 4
        q["grow"], q["wilt"], q["next"] = 0.35, 0.0, 0
        q["gild"][:] = 0
    far, leaves = q["trees"][q["which"]]
    grown = [i for i, leaf in enumerate(leaves) if q["wilt"] < leaf[0] < q["grow"]]
    if (pluck.note or ear.snap or bass.note and s.drive > 0.5) and grown:
        q["next"] = (q["next"] + way) % len(grown)
        q["gild"][grown[q["next"]]] = 1.0
    q["gild"] = np.maximum(q["gild"] * np.exp(-beats / 5), 0)

    scene = int(since // 32) % 4
    second = q["drops"] >= 2
    if second:
        scene = (0, 2, 3, 1)[scene]
    if tree > 0.02:
        alive_wood = (far < q["grow"]) & (far > q["wilt"])
        # Bark in rings, so a trunk reads as a living thing and not as a lit pole
        rings = ((far * 9 - 0.12 * q["clock"]) % 1.0) < 0.62
        wood = alive_wood * (0.12 + 0.88 * rings) * (0.34 + 0.4 * ear.thump * s.drive) * (1 - 0.6 * eye)
        rgb += c["green"] * (wood * tree * alive)[:, None]
        tip = np.clip(1.5 - np.abs(far - q["grow"]) * 22, 0, 1)
        rgb += c["lime"] * (tip * 0.9 * tree * alive)[:, None]

    # --- the monocle ------------------------------------------------------------------------
    gap, chain, along, post, down = q["lens"][q["which"]]
    if eye > 0.02:
        rim = np.clip(1.5 - np.abs(gap - 0.54) / 0.07, 0, 1)
        glass = gap < 0.46
        slide = (xyz[:, 0] - xyz[:, 1] * 0.6 + xyz[:, 2] * 0.5)
        slide = slide - slide[gap.argmin()]
        glint = np.abs(slide - (q["clock"] / 8 % 1.0 * 4.0 - 1.2)) < 0.09
        look = 0.30 + 0.45 * pluck.level
        rgb += c["gold"] * (rim * eye * alive)[:, None]
        rgb += c["pearl"] * (glass * (look + glint) * eye * alive)[:, None]
        swing = 0.05 * np.sin(q["clock"] * np.pi / 4) * along
        bead = ((along - swing) * 8 % 1.0 < 0.34) & (along > 0.22) & (along < 1.5)
        rgb[chain] += c["gold"] * (bead * 0.55 * eye * alive)[:, None]

    # --- the jelly ----------------------------------------------------------------------------
    if jelly > 0.02:
        glow = (0.55 + 0.35 * bass.level + 0.23 * ear.thump) * jelly
        if scene == 0:
            jellies = [(lean, q["tall"] * (0.54 if second else 1), False, (c["claret"], c["rose"], c["gold"]))]
            if second:
                jellies.append((-lean, q["tall"] * 0.54, True, (c["green"], c["lime"], c["gold"])))
            for tilt, tall, flip, colours in jellies:
                body, tier, lid = mould(xyz, tilt, tall, flip)
                seam = (tier % 1.0 > 0.14) | (tier < 1)  # a dark line between the tiers
                for k, tint in enumerate(colours):
                    here = body * seam * (np.floor(np.clip(tier, 0, 2.9)) == k)
                    rgb += tint * (here * glow * (1.0, 0.75, 0.9)[k])[:, None]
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
            body, tier, lid = mould(xyz, lean, 0.26 + 0.12 * bass.level)
            rgb += (c["lime"] if second else c["claret"]) * (body * ((tier % 1.0 > 0.14) | (tier < 1)) * glow * 0.8)[:, None]
    rgb *= s.light

    # --- the monocle falls in ---
    if since < 3:
        head = since ** 2
        falling = np.clip(1.5 - np.abs(down - head) * 14, 0, 1)
        rgb[post] = rgb[post] * (1 - falling)[:, None] + c["pearl"] * falling[:, None]
        ring = np.abs(xyz[:, 1] + 1.3 - max(0.0, since - 1) * 1.5) < 0.05
        if since > 1:
            rgb += c["gold"] * (ring * (3 - since) / 2)[:, None]

    # --- gilded leaves, last so they stay on top ---
    show = s.hero_light * alive * (tree + jelly * (scene == 1))
    if show > 0.02:
        for i in grown if tree > 0.5 else range(len(leaves)):
            shine = q["gild"][i]
            if shine > 0.02:
                idx = leaves[i][1]
                rgb[idx] = rgb[idx] * (1 - show) + (c["gold"] * (0.22 + 0.8 * shine)
                                                    + c["pearl"] * 0.5 * max(0.0, shine - 0.75) * 4) * show
    np.clip(rgb, 0, 1, out=rgb)
