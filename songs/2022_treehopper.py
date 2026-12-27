"""Two treehoppers courting through a plant. Almost everything is dark: one top edge is a thin green
stem with a thorn-shaped insect sat at each end. Every note is a shiver. It leaves one insect as a packet
of fine lime ripples, runs down the stem, and the other one answers in amber. In the breakdown they creep
towards each other. At the drop their tremors meet and lock: the stem stands in fixed, fat beads with
black nodes between them, each bead swinging lime side up, amber side down, over once a beat. The other
three stems of the patch hum along, then the wave bends down the stalks. In the second drop the tremor has jumped to
the far side of the patch: the right-hand arch, the back stalk and the floor swing in beads twice as long, while
the front stem they started on goes dark. Later two whole arches, one lime and one amber, shake against each
other while the insects leap from node to node."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "7383172_Feel_The_Vibe_Original", "artist": "", "bpm": 128.0, "seconds": 426}
SWATCHES = {"stem": "#0f7a1e", "lime": "#a4ff12", "amber": "#ff8a00", "pith": "#f4ffc0", "root": "#04324a"}


def beam(cube, a, b, start=0.0, share=1.0):
    """An edge as a string: lights, how far along (0-1 of the whole string), and which side of it they're on."""
    idx, along = cube.route(a, b)
    p, axis = cube.xyz[idx], (4, 2, 1).index(a ^ b)
    mid = np.sign(cube.corner_xyz[a]) * 1.15
    out = p - mid
    # up for a rail, away from the middle of the arch for a post
    side = out[:, 1] if axis != 1 else out[:, 0] * np.sign(mid[0])
    return idx, (start + share * along).astype(np.float32), (side / 0.18).astype(np.float32)


def joined(*parts):
    return tuple(np.concatenate(v) for v in zip(*parts))


def visit(f):
    """Which chorus of the song this is, if the deck knows: a jump into the last one still gets the last one's look."""
    song, count, was = f.track, 0, False
    if song and song.elapsed is not None:
        for part in song.phrases:
            if part.time > song.elapsed + 0.2:
                break
            count, was = count + (part.kind == "chorus" and not was), part.kind == "chorus"
    return count


def setup(cube):
    x, y, z = cube.xyz.T
    front = z > 0.95
    stems = [beam(cube, 3, 7), beam(cube, 2, 6), beam(cube, 0, 4), beam(cube, 1, 5)]
    arch = [joined(beam(cube, a, b, 0, 1 / 3), beam(cube, b, c, 1 / 3, 1 / 3), beam(cube, c, d, 2 / 3, 1 / 3))
            for a, b, c, d in ((1, 3, 7, 5), (0, 2, 6, 4))]
    # Where the second drop jumps to: over the right-hand side, the stalk behind it, and round the floor
    away = {"side": joined(beam(cube, 7, 6, 0, 0.5), beam(cube, 6, 4, 0.5, 0.5)), "stalk": beam(cube, 2, 0),
            "floor": joined(beam(cube, 1, 5, 0, 0.5), beam(cube, 5, 4, 0.5, 0.5))}
    # The thorn on an insect's back: wide in the corner, a spike running down the stalk
    down = np.clip((1.35 - y) / 1.25, 0, 1)
    thorns = []
    for sx in (-1, 1):
        lean = ((x * sx - 1.15) + (z - 1.15)) / 0.36  # the outside strips run further down, so it ends in a point
        lit = front & (x * sx > 0.9) & (y > 0.62 - 0.75 * np.clip(lean, -0.4, 1))
        thorns.append((np.flatnonzero(lit), down[lit]))
    return {"hero": Hero("stab"), "score": Score(), "at": Place(cube), "stems": stems, "arch": arch, "away": away,
            "far": [[beam(cube, 7, 5), beam(cube, 3, 1)], [beam(cube, 6, 4), beam(cube, 2, 0)]], "thorns": thorns,
            "ripples": [], "shiver": np.zeros(2), "turn": 0, "swing": 1.0, "creep": 0.0, "hop": 0.0, "to": 0.0,
            "fat": 0.0, "clock": 0.0, "burst": 0.0}


def standing(rgb, string, n, swing, fat, up, low, hot, power):
    """Beads that stay where they are. The string swings through them, one neighbour up, the next one down."""
    idx, u, side = string
    lobe = np.sin(np.pi * n * u)
    bead = np.clip((np.abs(lobe) - 1.0 + 0.53 * fat) * 6, 0, 1)
    over = lobe * side > 0  # which way this bead bulges when the swing is up
    pull = np.where(over, 0.5 + 0.5 * swing, 0.5 - 0.5 * swing)  # the strip it's pressing on just now
    core = np.clip((np.abs(lobe) - 0.72) * 5, 0, 1) * pull ** 2
    tone = np.where(over[:, None], up, low)
    rgb[idx] += (tone * (bead * (0.34 + 0.66 * pull))[:, None] + hot * (0.45 * core)[:, None]) * power


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["ripples"].clear()
        st.update(creep=0.0, fat=0.0, burst=0.0)
    st["clock"] += beats
    alive = min(1.0, 3 * f.energy)
    storm = s.storm if s.drops else 0.0
    locked = storm > 0.3
    stem = st["stems"][0]
    idx, u, side = stem

    # Whose turn is it: they swap every four beats
    if ear.beat:
        st["turn"] = ear.beats // 4 % 2
    alone = not s.drops and s.opened < 32
    who = 0 if alone else st["turn"]
    st["shiver"] *= np.exp(-beats / 0.45)
    if h.note:
        st["shiver"][who] = 1.0
        st["ripples"] = st["ripples"][-7:] + [[0.0, who, 0.6 + 0.4 * h.level]]
        st["to"] += 1
    if s.drop:
        st["ripples"].clear()
        st["burst"] = 1.0
        st["fat"] = 0.0
    st["burst"] *= np.exp(-beats / 1.2)
    # In the quiet they walk along the stem towards each other
    quiet = s.calm > 6
    goal = min(0.36, 0.012 * s.calm) if quiet else 0.0
    st["creep"] += (goal - st["creep"]) * (1 - np.exp(-beats / (2.0 if quiet else 0.5)))
    st["fat"] += (float(locked) - st["fat"]) * (1 - np.exp(-beats / 0.5))
    flip = 1.0 if ear.beats % 2 else -1.0
    st["swing"] += (flip - st["swing"]) * (1 - np.exp(-beats / 0.16))
    swing = st["swing"]

    # --- the stem, one thin line -------------------------------------------------------------
    thin = np.clip(1.6 - np.abs(side - 0.95) * 4, 0, 1)
    rgb[idx] += c["stem"] * (thin * 0.6 * alive * (1 - 0.8 * storm))[:, None]
    # The kick is felt in the root: two short stubs of the stalks, down at the floor
    act = 3 if s.drops else min(3, s.opened // 32)
    if act >= 1 and not locked:
        tap = ear.thump * s.drive
        root = (g.y < -0.62) & (g.z > 0.7) & (np.abs(g.x) > 0.7)
        rgb[root] += c["root"] * (1.6 * tap)

    # --- drop: the tremors lock ----------------------------------------------------------------
    if storm > 0.02:
        fat, power = st["fat"], storm * (0.72 + 0.28 * ear.thump) * (1 + 0.5 * st["burst"])
        scene = s.scene % 4
        lime, amber, hot = c["lime"], c["amber"], c["pith"]
        dim = c["stem"] * 1.3
        if s.drops % 2 == 1 and visit(f) < 2:
            # The stem itself, then its stalks, then the whole patch of four stems
            n = (9, 9, 15, 12)[scene]
            standing(rgb, st["arch"][0], n, swing, fat, lime, amber, hot, power)
            if scene in (0, 3):
                standing(rgb, st["stems"][1], 3 + scene // 3, -swing, fat, lime, dim, lime, 0.65 * power)
            else:
                for i, other in enumerate(st["stems"][1:]):
                    standing(rgb, other, 3 + 2 * (scene - 1), swing if i == 1 else -swing, fat, lime, dim, lime, 0.65 * power)
        elif scene % 2 == 0:
            n, there = (4, 6)[scene // 2], st["away"]  # two or three beads to an edge, where the first drop had more
            standing(rgb, there["side"], n, swing, fat, lime, amber, hot, 1.15 * power)
            standing(rgb, there["floor"], n, -swing, fat, lime, c["stem"] * 3, hot, power)
            standing(rgb, there["stalk"], n // 2, -swing, fat, amber, lime, hot, power)
        else:
            n = (12, 6, 18, 9)[scene]
            standing(rgb, st["arch"][0], n, swing, fat, lime, dim, hot, power)
            standing(rgb, st["arch"][1], n, -swing, fat, amber, amber * 0.45, hot, 0.9 * power)
    rgb *= (1 - 0.35 * h.shine * (1 - storm)) * s.light

    # --- the shivers: a packet of fine ripples for every note -------------------------------------
    keep, tones = [], (c["lime"], c["amber"])
    long = 2.0 if not quiet else 4.0  # beats from one end to the other
    reach = 1 if act < 2 else 2  # later in the intro it runs on down the far stalk as well
    for one in st["ripples"]:
        one[0] += beats / long
        if one[0] > reach + 0.3:
            continue
        keep.append(one)
        tone = 0.8 * tones[one[1]] + 0.2 * c["pith"]
        amount = one[2] * 1.3 * s.hero_light * alive * (1 - 0.75 * storm)
        for back in range(2 if act >= 3 and not locked else 1):
            for leg in range(reach):
                lights, along, _ = st["stems"][back] if leg == 0 else st["far"][back][one[1]]
                way = leg + (along if leg or one[1] == 0 else 1 - along)
                behind = one[0] - way
                if behind.max() < 0 or behind.min() > 0.34:
                    continue
                pack = np.clip(behind * 14, 0, 1) * np.clip((0.33 - behind) * 9, 0, 1)
                fine = np.clip(np.sin(2 * np.pi * 11 * behind) * 3 + 0.6, 0, 1)
                rgb[lights] += tone * (pack * fine * amount * (1 - 0.55 * back))[:, None]
    st["ripples"] = keep

    # --- the insects ----------------------------------------------------------------------------
    for i, (lights, down) in enumerate(st["thorns"]):
        there = 1.0 if i == 0 or not alone else 0.0
        away = np.clip(1 - st["creep"] * 9, 0, 1) * (1 - storm)
        shake = st["shiver"][i]
        stripes = 1 - 0.75 * shake * (np.sin(down * 60 + 2 * np.pi * 4 * st["clock"]) > 0)
        level = (0.55 + 0.9 * shake) * stripes * there * away * s.hero_light * alive
        rgb[lights] += (tones[i] * (1 - 0.25 * shake) + c["pith"] * 0.25 * shake) * level[:, None]
        # creeping, or leaping between the nodes of the wave
        if there and (away < 1):
            if storm > 0.3:
                spots = 5 if s.drops % 2 else 3
                hop = (int(st["to"]) * (1 if i == 0 else 2) + i) % spots
                place = (hop + 0.5) / spots
            else:
                place = st["creep"] + 0.02 if i == 0 else 0.98 - st["creep"]
            lean = np.abs(u - place) * 2.6
            body = np.clip((0.22 * (1.15 - 0.5 * (side + 1)) - lean) * 14, 0, 1)
            glow = (0.6 + 0.7 * shake) * (1 - away) * s.hero_light * alive * (1 if storm < 0.3 else 0.25 + 0.75 * shake)
            rgb[idx] *= (1 - 0.9 * body * min(1.0, glow))[:, None]
            rgb[idx] += (0.55 * tones[i] + 0.45 * c["pith"]) * (body * glow)[:, None]
