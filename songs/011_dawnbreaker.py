"""Dawnbreaker: night is a skin stretched over the cube, and it tears along one edge.

Intro  A hairline on one edge, drawn a notch a beat. A white gem on it sits as high as the
       lead's pitch, and each note sends one spark along one edge.
Seam   Then the edge rips wider every bar, two ragged white-hot lips crawling away from it. Behind them
       there is nothing. After eight bars the night heals and tears along another edge.
Crack  The lead synth. Each note moves the gem and bolts a filament from an end of the seam along three
       edges, low notes round one end, high notes round the other, white head and rose scar.
Hush   When the kick goes, a violet sheet of night leans and turns through the frame, hot at the seam.
Drop   The tear is squeezed shut, black, then it bursts, differently each time: layers of torn
       fire round the seam; two opposite sides torn from each other; a morning sun swelling out of a floor corner;
       the sky above a slanting horizon. It stands for a beat and burns back to the seam.
After  Kicks and snares throw leaning blades of fire round either side,
       and a torn stump of it stays alight round the post straight across. The night is dragged off by one
       corner, a step a beat. The sun sits in the seam between flaps of torn sky. The sun and the moon go
       round opposite ways and turn white where they cut each other. Every eight bars the seam is
       another post, and each drop deals these in its own order. Last, the rose turns to blue morning.
Healed Between the choruses only the corners are night, and a black hole with a violet rim drifts across them.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers, inside, skin, slab, turned

API = 1
SONG = {"title": "Dawnbreaker (Subsonic Remix)", "artist": "Metrik", "bpm": 174, "seconds": 226}
SWATCHES = {"night": "#2408a0", "violet": "#7a18ff", "rose": "#ff1450", "ember": "#ff3000",
            "gold": "#ff9410", "hot": "#fff0c4", "sky": "#1e90ff"}
HALF = 1.3
SEAMS = (3, 4, 11, 0)  # upright, lying on top, lying across, the far upright
POSTS = ((1, 1, 3), (-1, 1, 1), (-1, -1, 0), (1, -1, 2))  # the seam's post in a drop: x, z, which edge
DEALS = ((0, 1, 2, 3), (0, 3, 2, 1), (0, 2, 1, 3), (3, 0, 1, 2))  # the order of the scenes after each drop


def zigzag(v):
    return 2 * np.abs(v % 1.0 - 0.5)


def paint(rgb, colour, light):
    """Most of the cube is dark, so only touch what's lit."""
    on = np.flatnonzero(light > 0.004)
    rgb[on] += colour * light[on, None]


def setup(cube):
    p = cube.xyz
    far, ends, line = [], [], []
    for axis in (1, 0, 2):
        a, b = [i for i in range(3) if i != axis]
        for sa, sb in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            gap = np.hypot(p[:, a] - sa * HALF, p[:, b] - sb * HALF)
            v = p[:, axis]
            line.append((gap < 0.2).astype(np.float32))
            # torn paper: big teeth, small teeth, different on every edge
            far.append(gap + 0.34 * zigzag(v * 0.9 + 0.3 * len(far)) + 0.16 * zigzag(v * 2.7 + 0.17) - 0.2)
            signs = np.zeros(3)
            signs[a], signs[b] = sa, sb
            pair = []
            for e in (-1, 1):
                signs[axis] = e
                pair.append(int(np.abs(cube.corner_xyz - signs * HALF).sum(axis=1).argmin()))
            ends.append((axis, pair))
    near = cube.corner_xyz[np.linalg.norm(p[:, None] - cube.corner_xyz[None], axis=2).argmin(axis=1)]
    views = []
    for sx, sz, edge in POSTS:  # the cube mirrored so that the seam is always at +x +z
        flip = np.array([sx, 1, sz], np.float32)
        q = (p * flip).astype(np.float32)
        views.append({"p": q, "edge": edge, "round": 2 * HALF - q[:, 0] - q[:, 2],  # metres from the seam, either way round
                      "right": q[:, 0] > q[:, 2], "slant": q.sum(axis=1) / np.sqrt(3),
                      "nook": (near * flip).sum(axis=1) / np.sqrt(3)})
    return {"views": views, "view": 0, "gem": 0.0, "kicks": 1.0, "drift": 0.0,
            "teeth": 0.13 * zigzag(p[:, 1] * 2.3 + 0.2), "embers": Walkers(cube, 5),
            "hero": Hero("lead", 300, 900), "score": Score(), "at": Place(cube), "p": p,
            "far": np.array(far, np.float32), "ends": ends, "line": np.array(line), "cracks": [], "rips": [], "pull": 0.0, "landed": 0,
            "wide": 0.0, "seam": 3, "jolt": 0.0, "count": 0, "swing": 0.0, "sun": 0.0, "dawn": 0.0, "beats": 0.0}


def path(cube, ends, high, side):
    """Three edges running from one end of the seam away to the far side."""
    axis, pair = ends
    bit = (4, 2, 1)
    u, v = [bit[i] for i in range(3) if i != axis]
    if side:
        u, v = v, u
    a = pair[high]
    return [cube.route(a, a ^ u), cube.route(a ^ u, a ^ u ^ v), cube.route(a ^ u ^ v, a ^ u ^ v ^ bit[axis])]


def render(f, rgb):
    m, c, g = f.state, f.colour, f.state["at"]
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats, p = s.ear, f.dt / s.span, m["p"]
    m["kicks"] = max(m["kicks"] * np.exp(-beats / 4.0), ear.thump)
    m["drift"] += beats
    if f.discontinuity:
        m["cracks"].clear(), m["rips"].clear()
        m["wide"] = 0.0
    alive, storm, calm = min(1.0, 3 * f.energy), s.storm, 1 - s.drive
    # Night or fire, never half of each. Before the first drop it's night, as long as the deck says there's
    # a chorus to wait for. After it, the heavy verses burn as hard as the chorus.
    known = bool(f.track and f.track.phrase)
    # Cued into the middle, the deck still says how many choruses have gone by.
    gone_by = 0
    if known and f.track.elapsed is not None:
        kinds = [k.kind == "chorus" for k in f.track.phrases if k.time <= f.track.elapsed]
        gone_by = sum(now and not was for was, now in zip([False] + kinds, kinds))
    dawns = max(s.drops, gone_by)
    burning = dawns > 0 or not known
    # the Score holds a heavy verse lower until it has landed a drop itself
    low, wide = (0.3, 0.2) if s.drops or not known else (0.17, 0.13)
    storm = float(np.clip((storm - low) / wide, 0, 1)) if burning else 0.0
    storm *= alive
    m["beats"] += beats
    m["jolt"] *= np.exp(-beats / 0.6)
    # a long drop grows up: one tear, then two, then full morning
    age = dawns + s.scene // 4 if dawns else 0
    turn, third = age >= 2, age >= 3
    scene = DEALS[max(dawns - 1, 0) % 4][s.scene % 4] if burning else 0
    # every eight bars of a drop the seam is another post
    view = (max(dawns - 1, 0) + s.scene) % 4 if burning else 0
    if view != m["view"]:
        m["view"], m["rips"], m["cracks"] = view, [], []
    v = m["views"][view]
    far = m["far"]

    # --- the night, and the seam that opens a jolt at a time -------------------------------
    bar = ear.beats // 4
    seam = SEAMS[bar // 8 % 4] if storm < 0.4 else v["edge"]
    if seam != m["seam"]:
        m["seam"], m["wide"] = seam, 0.0
    if ear.beat and ear.beats % 4 == 0:
        m["jolt"] = 1.0
    goal = 0.25 + 0.42 * (bar % 8) if s.drive > 0.4 else 0.12 + 0.5 * h.held
    m["wide"] += (goal - m["wide"]) * (1 - np.exp(-beats / 0.22))
    d = far[m["seam"]] - m["wide"]
    quiet = 0.75 * alive * (1 - storm)
    axis = m["ends"][m["seam"]][0]
    along = p[:, axis] / HALF  # -1 to 1 up the seam
    early = not dawns and s.opened < 40
    hush = not early and m["kicks"] < 0.35 and not dawns
    if quiet > 0.01 and early:
        # the first hairline, one notch longer a beat, then it starts again
        notch = (ear.beats % 16 + 4) / 19
        drawn = m["line"][m["seam"]] * inside((along + 1) / 2 - notch * 1.1)
        paint(rgb, c["ember"], drawn * quiet * (0.35 + 0.35 * ear.thump))
        paint(rgb, c["hot"], drawn * (np.abs((along + 1) / 2 - notch * 1.1 + 0.04) < 0.045) * quiet)
        star = (g.grain > 0.988) * np.square(np.sin(0.35 * m["beats"] + 60 * g.lane + 900 * g.grain))
        paint(rgb, c["sky"], star * quiet * 0.7)
    elif quiet > 0.01 and dawns:
        # healed: only the corners are night, and a hole wanders over them
        a = m["drift"] * np.pi / 16
        hole = np.sqrt(np.square(p - np.array([1.5 * np.cos(a), 0.9 * np.sin(a * 0.6), 1.5 * np.sin(a)])).sum(axis=1)) - 1.25
        paint(rgb, c["night"], g.corner * (hole > 0) * quiet * (0.35 + 0.3 * ear.crack))
        paint(rgb, c["violet"], inside(np.abs(hole) - 0.1, 0.015) * quiet * (0.75 + 0.5 * ear.thump))
        paint(rgb, c["ember"], m["line"][m["seam"]] * quiet * (0.5 + 0.5 * h.shine))
    elif quiet > 0.01 and hush:
        # no kick: a sheet of night leans through the frame, hot where it cuts the seam
        sheet = slab(turned(p, m["drift"] * np.pi / 32, 0.0, 0.75, (0.0, 0.7 * np.sin(m["drift"] * np.pi / 16), 0.0)), 0.17)
        cut = inside(sheet, 0.015)
        paint(rgb, c["violet"], cut * quiet * (0.7 + 0.5 * h.held))
        paint(rgb, c["hot"], cut * m["line"][m["seam"]] * quiet)
        paint(rgb, c["ember"], m["line"][m["seam"]] * (1 - cut) * quiet * 0.35)
    elif quiet > 0.01:
        lip = skin(d + 0.04, 0.10 + 0.08 * m["jolt"])
        burn = np.where(d < 0, np.clip(1 + d / 0.24, 0, 1), 0)
        beat = s.drive * ear.thump
        paint(rgb, c["ember"], burn * quiet * (0.35 + 0.5 * beat))
        paint(rgb, c["hot"], lip * quiet * (0.45 + 0.35 * beat + 0.6 * m["jolt"]))
        paint(rgb, c["gold"], m["line"][m["seam"]] * quiet * (0.45 + 0.25 * beat + 0.3 * h.shine * calm))
        # the night holds on by the edge straight across, until the tear gets there
        across = m["seam"] // 4 * 4 + 3 - m["seam"] % 4
        paint(rgb, c["violet"], m["line"][across] * (d > 0.1) * quiet * (0.6 + 0.25 * beat))
        skinned = (far[m["seam"]] > 2.9) * (d > 0.1) * g.corner * (0.16 + 0.16 * s.drive * ear.crack)
        paint(rgb, c["night"], skinned * quiet)
        star = (g.grain > 0.982) * np.square(np.sin(0.35 * m["beats"] + 60 * g.lane + 900 * g.grain))
        paint(rgb, c["sky"], star * (d > 0.1) * calm * quiet * 0.8)

    # --- the night comes off ---------------------------------------------------------------
    if s.drop:
        m["landed"] = ear.beats
        m["rips"], m["seam"], m["cracks"] = [], v["edge"], []
        m["gem"] = 0.0
    if storm > 0.05:
        p = v["p"]
        low, high = (c["rose"], c["gold"]) if not third else (c["sky"], c["gold"])
        if scene == 0:
            # blades: kick to one side, snare to the other, both at once as it lands
            if s.drop:
                m["rips"] = [[0.0, True], [0.0, False]]
            elif (ear.beat or ear.snap) and (not m["rips"] or m["rips"][-1][0] > 0.8):
                m["count"] += 1
                m["rips"] = m["rips"][-1:] + [[0.0, bool(m["count"] % 2)]]
            for blade in m["rips"]:
                blade[0] += beats
                gone, right = blade
                side = v["right"] == right
                head = 5.4 * (1 - np.exp(-gone / 1.0))
                fade = np.clip(2.3 - gone, 0, 1) * storm
                lean = 0.38 * p[:, 1] * (1 if right else -1) + m["teeth"]
                shots = [(v["round"], g.up > 0.5, high), (4 * HALF - v["round"], g.up <= 0.5, low)] if turn \
                    else [(v["round"], True, high if right else low)]
                for way, half, colour in shots:
                    q = way + lean - head  # below 0 the blade has arrived
                    cut = inside(np.abs(q + 0.6) - 0.6, 0.02) * side * half
                    paint(rgb, colour, cut * fade)
                    paint(rgb, c["hot"], inside(np.abs(q + 0.06) - 0.09) * side * half * fade)
                if turn and head > 2 * HALF:  # they meet on the post halfway round
                    hit = np.exp(-(gone - 0.66) / 0.3) * storm
                    paint(rgb, c["hot"], (np.abs(v["round"] - 2 * HALF) < 0.35) * side * g.post * hit)
            m["rips"] = [k for k in m["rips"] if k[0] < 2.3]
            blaze = max(np.exp(-s.since / 2.0), 0.12 + 0.75 * ear.thump)
            paint(rgb, c["ember"], m["line"][v["edge"]] * storm * blaze)
            paint(rgb, c["hot"], m["line"][v["edge"]] * storm * np.exp(-s.since / 1.2))
            # what the blades tear loose stays alight round the post straight across, with a ragged white lip
            root = 4 * HALF - v["round"] + 3 * m["teeth"] - 0.85
            stay = storm * float(np.clip(s.since - 3, 0, 1))
            paint(rgb, low, inside(root) * stay * (0.6 + 0.35 * ear.thump))
            paint(rgb, c["hot"], inside(np.abs(root + 0.05) - 0.06) * stay * 0.8)
            m["embers"].move(beats * (0.2 + 0.8 * ear.thump))
            paint(rgb, c["gold"], m["embers"].light(0.27).max(axis=1) * storm)
        elif scene == 2:
            # the night dragged off by a corner, a jerk a beat, eight beats to cross
            step = (ear.beats - m["landed"]) % 8
            m["pull"] = step if step == 0 else m["pull"] + (step - m["pull"]) * (1 - np.exp(-beats / 0.12))
            level = 2.35 - m["pull"] * (0.36 if turn else 0.62)
            still = np.abs(v["nook"]) < level - 0.2 if turn else v["nook"] < level - 0.2
            paint(rgb, c["violet"], still * g.corner * storm * (0.35 + 0.4 * ear.crack))
            for sign, colour in ((1, high), (-1, low))[:2 if turn else 1]:
                q = sign * v["slant"] - level + m["teeth"]
                paint(rgb, colour, inside(np.abs(q - 0.24) - 0.24) * storm)
                paint(rgb, c["hot"], inside(np.abs(q) - 0.07) * storm)

            paint(rgb, low, m["line"][3 - v["edge"]] * storm * (0.5 + 0.35 * ear.thump))

        # the sun in the seam, or crossing the cube once it's morning
        m["sun"] += beats
        if scene == 3:
            # the sun and the moon go round opposite ways, white where they cut each other
            a = m["sun"] * np.pi / 8
            orbs = []
            paint(rgb, c["ember"], m["line"][v["edge"]] * storm * (0.55 + 0.35 * ear.thump))
            for spin, size, lift in ((a, 1.35 + 0.15 * ear.thump, 0.0), (0.7 - a, 1.2 + 0.15 * ear.crack, 2.0)):
                at = np.array([1.75 * np.cos(spin), 0.8 * np.sin(0.5 * a + lift), 1.75 * np.sin(spin)])
                orbs.append(np.sqrt(np.square(p - at).sum(axis=1)) - size)
            sun, moon = orbs
            paint(rgb, high if not third else c["gold"], (sun < 0) * (moon > 0) * storm * (0.55 + 0.35 * ear.thump))
            paint(rgb, c["violet"] if not third else c["sky"], (moon < 0) * (sun > 0) * storm * 0.8)
            paint(rgb, c["hot"], np.maximum((sun < 0) * (moon < 0), np.maximum(skin(sun, 0.07), skin(moon, 0.07))) * storm)
        if scene == 1:
            way = -np.cos(m["sun"] * np.pi / 16) if third else 1.0
            centre = np.array([HALF * way, 0.5 * np.sin(m["sun"] * np.pi / 8), HALF * way])
            size = 0.95 + 0.25 * ear.thump
            ball = np.sqrt(np.square(p - centre).sum(axis=1)) - size
            disc = inside(ball, 0.03)
            paint(rgb, c["gold"], disc * storm * (0.35 + 0.35 * ear.thump))
            paint(rgb, c["hot"], skin(ball, 0.09) * storm * 0.9)
            # flaps of torn sky, hinged on the posts either side of the seam
            m["swing"] += ((ear.beats // 2 % 2) - m["swing"]) * (1 - np.exp(-beats / 0.35))
            for sx, sz, way in ((1, -1, 1), (-1, 1, -1)):
                angle = way * (0.25 + 1.0 * m["swing"]) + (np.pi / 4)
                nx, nz = np.cos(angle), np.sin(angle)
                off = (p[:, 0] - sx * HALF) * nx + (p[:, 2] - sz * HALF) * nz
                flap = inside(np.abs(off + 0.35 * p[:, 1] * way) - 0.11, 0.02)
                paint(rgb, c["violet"], flap * storm * 0.9)
                paint(rgb, c["hot"], flap * disc * storm)

    # --- the first beats of a drop: one huge torn shape, black round it, burning back to the seam --
    if s.drops and s.since < 4:
        back = float(np.clip((s.since - 1) / 2.4, 0, 1)) ** 1.5
        p, rag = v["p"], 0.42 * v["p"][:, 1] + 2 * m["teeth"]
        kind = (s.drops - 1) % 4
        tint = c["gold"]
        if kind == 0:  # torn paper round the seam: fire, a black gap, rose, a black gap, a white lip
            d = v["round"] + 1.4 * rag - 2.75 * (1 - back)
            tint = np.where((d > -1.45)[:, None], c["rose"], c["gold"])
            gaps = (np.abs(d + 0.36) > 0.11) * (np.abs(d + 1.45) > 0.11)
        elif kind == 1:  # two opposite sides, gold and rose, torn from each other
            away = v["round"] - 2 * HALF + 1.6 * rag
            d = 1.0 + 1.9 * back - np.abs(away)
            tint = np.where((away > 0)[:, None], c["rose"], c["gold"])
            gaps = np.abs(d + 0.4) > 0.09
        elif kind == 2:  # a morning sun out of a floor corner, inside a ring of sky
            d = np.sqrt(np.square(p - np.array([HALF, -HALF, HALF])).sum(axis=1)) - 2.75 * (1 - back)
            gaps = 1.0
        else:  # the sky above a slanting horizon
            d = 0.05 + 2.4 * back - v["slant"] + 2 * m["teeth"]
            tint = c["sky"]
            gaps = np.abs(d + 0.45) > 0.1
        body = inside(d, 0.015) * gaps
        white = 1 - float(np.clip((s.since - 0.3) / 0.5, 0, 1))
        rgb *= ((1 - inside(d, 0.015)) * float(np.clip(s.since - 1, 0, 1)))[:, None]
        rgb += (body * alive)[:, None] * (tint + 0.45 * white * (c["hot"] - tint))
        paint(rgb, c["hot"], inside(np.abs(d + 0.12) - 0.12, 0.015) * alive)
        if kind == 2:
            paint(rgb, c["sky"], inside(np.abs(d - 0.45) - 0.2, 0.015) * alive)
    elif s.togo < 4:  # and just before it the tear is squeezed shut
        rgb *= inside(far[m["seam"]] - 0.25 - 0.7 * s.togo, 0.03)[:, None]
    rgb *= s.light

    # --- the lead cracks what's left -------------------------------------------------------
    if h.note:
        m["count"] += 1
        m["gem"] = float(np.clip(1.7 * h.pitch - 0.85, -0.85, 0.85))
        m["cracks"] = (m["cracks"][-1:] if storm < 0.4 else []) + [[0.0, path(f.cube, m["ends"][m["seam"]], int(h.pitch > 0.45), m["count"] % 2)]]
    if m["cracks"]:
        glow = np.zeros(f.cube.n, np.float32)
        scar = np.zeros(f.cube.n, np.float32)
        for k in m["cracks"]:
            k[0] += beats
            head = 3.0 * (1 - np.exp(-k[0] / 0.7)) * 1.02
            fade = np.clip(1.25 - k[0] / (2.0 + 1.5 * calm), 0, 1)
            for i, (pixels, along) in enumerate(k[1]):
                if early and i:
                    break  # at first a note is only a spark on one edge
                back = head - i - along
                on = back > 0
                if early:
                    on = on * (back < 0.12) * (g.lane[pixels] > 0.4)
                glow[pixels] = np.maximum(glow[pixels], on * np.clip(1.25 - back / 0.25, 0, 1) * fade)
                scar[pixels] = np.maximum(scar[pixels], (not early) * on * np.clip(1 - back / 0.45, 0, 1) * fade)
        m["cracks"] = [k for k in m["cracks"] if k[0] < 5.5]
        keep = s.hero_light * alive * (1 - 0.25 * storm)
        rgb *= (1 - 0.7 * np.maximum(glow, scar) * keep)[:, None]
        paint(rgb, c["violet"] if s.drops and storm < 0.4 else c["rose"], scar * keep * 0.8)
        paint(rgb, c["hot"], glow * keep)
    # the gem on the seam: as high as the note
    gem = m["line"][m["seam"]] * h.shine * s.hero_light * alive * (s.since > 2)
    if h.shine > 0.02:
        off = np.abs(m["p"][:, m["ends"][m["seam"]][0]] / HALF - m["gem"])
        rgb *= (1 - gem * (off < 0.32))[:, None]
        paint(rgb, c["hot"], gem * (off < 0.16))
