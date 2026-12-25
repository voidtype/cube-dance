"""A blueprint of a laser cat that draws itself, gets built in amber, then opens its eyes.

DRAW: a white pen rules one thin construction line at a time, a quarter edge a beat, leaving dimension
ticks; snares throw a pair of measuring marks apart. Later the model turns on the sheet as a thin blue
box, and something asleep in it, a slit-shaped lens, turns the box amber wherever it touches.
BUILD (first drop): six solid amber girders stand in two opposite corners at once, then one slides home
every beat and is welded white. They're section hatching that each growl bangs shut. Then a white laser
sheet sweeps through, amber steel on one side of it and still blue drawing on the other, then the parts collide: amber beam, blue ball, red where they overlap.
WAKE (second drop): two slits glint in the dark, then two top corners are the cat's eyes. Hard red beams
burn the far frame, pouncing to a new spot on each beat, while the growl runs down its cheeks.
STALK: when the chorus rests but the growl goes on, one eye stays open and hunts over the blueprint.
POUNCE (third drop): three claws rip slanting red gashes through the girders on the snares, then the
eyes join in. Everything else stays black paper.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, box, inside, skin, turned

API = 1
SONG = {"title": "Original Mix", "artist": "Posij", "bpm": 172, "seconds": 226}
SWATCHES = {"chalk": "#eaf4ff", "plan": "#2f7dff", "amber": "#ff8a00", "laser": "#ff1c08"}
KNOBS = {"lines": Knob(1.0, 0, 1.5), "amber": Knob(1.0, 0.2, 1.4)}
PADS = {"eyes": Pad("hold", "laser"), "girders": Pad("fire", "amber")}

# One pen route over all twelve edges, lifted only three times. Bits of a corner: 4 is x, 2 is y, 1 is z.
TOUR = [(0, 4), (4, 6), (6, 2), (2, 0), (0, 1), (1, 5), (5, 7), (7, 3), (3, 1), (4, 5), (7, 6), (2, 3)]
RING = (2, 3, 7, 6)  # the top corners in order, where the eyes can be


def setup(cube):
    edge, along, thin = np.full(cube.n, 12), np.zeros(cube.n, np.float32), np.zeros(cube.n, bool)
    mine = np.zeros(cube.n, bool)
    mine[np.flatnonzero(cube.edges)] = True
    at = Place(cube)
    for k, (a, b) in enumerate(TOUR):
        idx, p = cube.route(a, b)
        keep = mine[idx]
        edge[idx[keep]], along[idx[keep]] = k, p[keep]
        runs = np.unique(at.run[idx[keep]])
        far = [np.square(cube.xyz[cube.runs[r]]).sum(axis=1).min() for r in runs]
        thin[cube.runs[runs[int(np.argmax(far))]]] = True
    thin &= edge < 12
    # The same drawing seen through the centre: each edge's partner is the one diagonally opposite
    over, along2 = np.full(cube.n, 12), along.copy()
    for k, (a, b) in enumerate(TOUR):
        m = next(i for i, e in enumerate(TOUR) if set(e) == {a ^ 7, b ^ 7})
        over[edge == m] = k
        if TOUR[m] != (a ^ 7, b ^ 7):
            along2[edge == m] = 1 - along[edge == m]
    s = {"over": over, "along2": along2, "hero": Hero("bass"), "score": Score(), "at": at, "edge": edge, "along": along, "thin": thin,
         "tick": np.abs((along * 8 + 0.5) % 1 - 0.5) / 8, "xyz": cube.xyz.astype(np.float32),
         "corner": np.asarray(cube.corner_xyz, np.float32)}
    clear(s)
    return s


def clear(s):
    s.update(pen=0.0, goal=0.6, built=np.full(13, 99.0), slot=0, measure=9.0, gauge=0, turn=0.0, sheet=0.0,
             beat=0, solid=0.0, blink=0.0, aim=np.array([[0.0, -1.3, 0.0]] * 2, np.float32), spot=0, fresh=99.0,
             parts=False, wake=0.0, fury=0.0, bite=0.0, ball=np.zeros(3, np.float32), claw=9.0, paw=0, act=0, rest=99.0, clock=0.0, joint=np.full(8, 9.0), push=99.0, pare=0.0)


def paint(rgb, amount, colour):
    rgb += amount.astype(np.float32)[:, None] * colour


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    if f.discontinuity:
        clear(st)
    h = st["hero"]
    s = st["score"].follow(f, h)
    d, ear = f.dt / s.span, s.ear
    edge, along, xyz = st["edge"], st["along"], st["xyz"]
    alive = min(1.0, 4 * f.energy)
    # A bar of missing bass isn't a breakdown: only a real one turns the page to the next act
    known = bool(f.track and f.track.phrase)
    chorus = f.track.phrase.kind == "chorus" if known else s.calm == 0
    st["rest"] += 0 if chorus else d
    st["clock"] += d
    if s.drop and st["rest"] > 24:
        st["act"], st["rest"], st["clock"] = st["act"] + 1, 0.0, 0.0
    act = st["act"]
    # The bass keeps dropping out inside this song's choruses, and the show mustn't fall back to paper
    goal = float(chorus) if known and s.drops else s.storm
    st["fury"] = storm = 1.0 if s.drop else st["fury"] + (goal - st["fury"]) * (1 - np.exp(-d / 0.8))
    scene = int(st["clock"] // 32)
    stalk = act >= 2 and storm < 0.5 and h.held > 0.35  # the chorus rests, the growl doesn't
    eyes_up = act == 2 and storm > 0.5 or act > 2 and storm > 0.5 and st["clock"] > 16 or stalk or f.pad["eyes"].held
    st["wake"] += (eyes_up - st["wake"]) * (1 - np.exp(-d / 0.3))
    if s.drop:
        st["wake"] = float(eyes_up)
    girders = act != 2
    st["push"] = 0.0 if f.pad["girders"].pressed else st["push"] + d
    clash = act == 1 and scene % 3 == 2 and st["push"] > 4  # the pad's girders show over any scene
    again = st["parts"] and not clash and girders and storm > 0.5  # the collision over, the frame stands up again
    st["parts"] = clash
    # Each growl bangs everything shut, and it falls open again before the next
    st["bite"] = 1.0 if h.note or s.since < 2 else st["bite"] * np.exp(-d / 0.55)
    st["solid"] += (max(st["bite"], 0.5 * h.level) - st["solid"]) * (1 - np.exp(-d / 0.05))

    # Before the second and third drops the sheet is cleared: the posts sink into the floor, the second pen
    # lifts, and one beam at a time is ruled on black paper, so the drop has a dark room to land in
    clear_ = 0 < act < 3 and st["rest"] > (36 if act == 1 else 48) or act > 0 and st["rest"] > 0 and s.togo < 24
    st["pare"] = pare = 0.0 if s.drop else float(np.clip(st["pare"] + (d / 4 if clear_ else -d / 4), 0, 1))

    # --- the pen ------------------------------------------------------------
    if ear.beat and alive > 0.3:
        st["goal"] += 0.25
        st["beat"] += 1
    elif s.drive < 0.4:
        st["goal"] += 0.12 * d * alive
    st["pen"] += (st["goal"] - st["pen"]) * (1 - np.exp(-d / 0.18))
    pen = st["pen"]
    age = (int(pen) - np.arange(13)) % 12  # 0 is the edge being drawn
    age[12] = 99
    reach = np.where(age == 0, pen % 1, 1.0)
    long = 3 if st["beat"] < 28 and act == 0 else 5  # the intro is one bright line in the dark
    faint = 0.5 if long == 5 else 1.0
    long -= 3 * pare
    ink = np.where(age < long, 1 - age / (long + 0.5), 0.0) * (pen + 1 > np.arange(13))
    if storm < 0.95:
        drawn = (along <= reach[edge]) * ink[edge]
        line = drawn * (faint * st["thin"] + 0.9 * (st["tick"] < 0.008))
        nib = (edge == int(pen) % 12) * np.clip(1.6 - np.abs(along - pen % 1) / 0.03, 0, 1)
        # A second pen rules the edge diagonally opposite, so the drawing shows from every side, and the
        # beam in hand is a solid blue bar behind its white line
        over, along2 = st["over"], st["along2"]
        twin = (along2 <= reach[over]) * np.where(age < 2, ink, 0.0)[over] * (1 - pare)
        line = np.maximum(line, twin * (st["thin"] + 0.9 * (st["tick"] < 0.008)))
        nib = np.maximum(nib, (over == int(pen) % 12) * np.clip(1.6 - np.abs(along2 - pen % 1) / 0.03, 0, 1) * (1 - pare))
        bar = np.where(age == 0, 0.8, np.where(age == 1, 0.8 * np.clip(1 - 2 * (pen % 1), 0, 1), 0.0))
        fill = np.maximum((along <= reach[edge]) * bar[edge], (along2 <= reach[over]) * bar[over] * (1 - pare))
        ruled = (1 - storm) * max(alive, 0.6) * f.knob["lines"]
        paint(rgb, fill * ruled, c["plan"])
        paint(rgb, (line + 1.3 * nib) * ruled, c["chalk"])

    # A pair of measuring marks runs out from the middle of an edge on each snare
    st["measure"] += d
    if ear.snap and st["measure"] > 0.9:
        st["measure"], st["gauge"] = 0.0, (int(pen) + 6 + st["gauge"] % 3) % 12
    if st["measure"] < 2:
        out = 0.46 * (1 - np.exp(-4 * st["measure"]))
        off = np.abs(along - 0.5)
        mark = (np.abs(off - out) < 0.022) + 0.35 * st["thin"] * (off < out)
        paint(rgb, (edge == st["gauge"]) * mark * (1 - st["measure"] / 2) * (1 - 0.6 * storm) * alive, c["chalk"])

    # --- the model turning on the sheet, when the beat is away ----------------
    float_ = np.clip(s.calm / 6, 0, 1) * (1 - storm) * alive * (act > 0 or st["beat"] > 28) * (not stalk)
    st["turn"] += 0.09 * d
    if float_ > 0.01:
        p = turned(xyz, st["turn"], 0.6 * np.sin(st["turn"] * 0.7), 0.5)
        line = skin(box(p, 1.3, 0.75, 1.3), 0.07) * float_
        # The sleeper: a pupil shape, two balls' overlap, breathing over eight beats as it drifts round
        a, wide = st["turn"] * 1.7, 0.52 + 0.12 * np.sin(st["clock"] * np.pi / 4)
        q = turned(xyz, -a, at=(1.2 * np.cos(a), 0.5 * np.sin(a * 0.6), 1.2 * np.sin(a)))
        lens = np.maximum(ball(q - (1.5 - wide, 0, 0), 1.5), ball(q + (1.5 - wide, 0, 0), 1.5))
        pupil = inside(lens)
        paint(rgb, line * (1 - pupil) * 0.9, c["plan"])
        paint(rgb, np.maximum(line, 0.55 * (g.lane < 0.5)) * pupil * float_, c["laser" if act > 1 else "amber"])

    # Between the drops two finished posts stay standing, corner to corner, and every 8 beats the other two rise
    if act > 0 and storm < 0.95:
        swap = st["clock"] % 16
        post = np.isin(edge, (1, 8) if swap < 8 else (3, 6)) * (xyz[:, 1] < min(-1.3 + 5.2 * (swap % 8), 1.4 - 2.8 * pare))
        paint(rgb, post * (1 - storm) * alive * (0.45 + 0.35 * st["solid"]) * f.knob["amber"], c["amber"])

    # --- girders --------------------------------------------------------------
    st["built"] += d
    st["joint"] += d
    st["fresh"] += d
    if (s.drop or again) and girders or f.pad["girders"].pressed:
        st["built"][:12] = 99
        st["built"][[0, 3, 4, 6, 7, 10]] = 0.0  # all that meets in corners 0 and 7
        st["joint"][[0, 7]], st["slot"], st["fresh"] = 0.0, 7, 0.0
    elif ear.beat and girders and storm > 0.4 and s.since > 1.5 and not clash:
        st["slot"] = (st["slot"] + 1) % 12
        st["built"][st["slot"]] = 0.0
        st["joint"][TOUR[st["slot"]][1]] = -0.35
        if act == 1 and scene and (scene == 1 or st["beat"] % 2):  # a second crew works from the other side
            st["built"][(st["slot"] + 6) % 12] = 0.0
    amount = max(storm if girders else 0.0, 1.0 if st["built"].min() < 4 and (act in (0, 2) or st["push"] < 4) else 0.0)
    if amount > 0.02 and not clash:
        old = st["built"]
        way = np.isin(np.arange(13), (3, 6, 10))  # ruled towards those corners, so turn them round
        head = np.where(old == st["fresh"], 1.0, 1 - np.exp(-np.maximum(old, 0) * 5))
        place = np.where(way[edge] & (old[edge] == st["fresh"]), 1 - along, along)
        stay = np.where(old == st["fresh"], 8.6, 4.6)  # the first frame stands until the new steel has replaced it
        here = (place < head[edge] * 1.03) * np.clip((stay - old) / 0.6, 0, 1)[edge]
        hatch = ((along * 9 + g.lane * 0.5 - 0.25 * s.since) % 1) < 0.22 + 0.83 * st["solid"]
        body = here * hatch * (0.55 + 0.45 * st["solid"])
        weld = here * np.clip(1.5 - np.abs(place - head[edge]) / 0.03, 0, 1) * np.clip(1.4 - old, 0, 1)[edge]
        if act == 1 and scene % 3 == 1:  # the laser cutter
            yaw = (scene // 3) * np.pi / 2
            sweep = 1.25 * np.sin(s.since * np.pi / 8)
            cut = xyz[:, 0] * np.cos(yaw) + xyz[:, 2] * np.sin(yaw) + 0.35 * xyz[:, 1] - sweep
            paint(rgb, body * (cut > 0.1) * amount * alive * 0.8, c["plan"])  # still only a drawing on this side
            body = body * (cut < -0.1)
            paint(rgb, np.clip(1.5 - np.abs(cut) / 0.045, 0, 1) * amount * alive, c["chalk"])
        paint(rgb, body * amount * alive * f.knob["amber"], c["amber"])
        paint(rgb, weld * amount * alive, c["chalk"])
        j = st["joint"]
        glow = np.where(j >= 0, np.exp(-np.maximum(j, 0) / 0.5), 0)
        paint(rgb, g.corner * glow[g.near] * amount * alive, c["amber"])
    if clash and amount > 0.02:
        # Two parts collide: a long beam tumbles, a ball hops corner to corner, and they burn where they meet
        t = st["clock"] % 32
        q = turned(xyz, t * np.pi / 16 + scene, 0.7, t * np.pi / 24)
        beam = inside(box(q, 0.45 + 0.3 * st["solid"], 2.4, 1.15))
        there = st["corner"][(0, 4, 6, 7, 3, 1, 5, 4)[int(t // 2) % 8]]
        st["ball"] += (there - st["ball"]) * (1 - np.exp(-d / 0.22))
        orb = inside(ball(xyz - st["ball"], 1.15))
        both = beam * orb
        paint(rgb, (beam - both) * amount * alive * f.knob["amber"], c["amber"])
        paint(rgb, (orb - both) * amount * alive * 0.8, c["plan"])
        paint(rgb, both * amount * alive, c["laser"])

    # --- the claws ------------------------------------------------------------
    st["claw"] += d
    if act > 2 and storm > 0.5 and (s.drop or ear.snap and st["claw"] > 1.6 and s.since > 2):
        st["claw"], st["paw"] = 0.0, st["paw"] + 1
    if st["claw"] < 2.5 and act > 2:
        turn = st["paw"] * np.pi / 2 + 0.5
        lean = 0.75 if st["paw"] % 2 else -0.75
        level = xyz[:, 0] * np.cos(turn) + xyz[:, 2] * np.sin(turn)
        over = level * np.cos(lean) + xyz[:, 1] * np.sin(lean)
        fall = xyz[:, 1] * np.cos(lean) - level * np.sin(lean)
        torn = fall > 1.9 - 3.8 * min(1.0, st["claw"] / 0.35 + 0.6 * (s.since < 1))  # it rips from the top down
        nail = np.abs((over + 0.1 + 0.36) % 0.72 - 0.36) * (np.abs(over + 0.1) < 1.08) + 9 * (np.abs(over + 0.1) >= 1.08)
        heal = np.clip((2.4 - st["claw"]) / 1.2, 0, 1)
        rgb *= (1 - torn * inside(nail - 0.21) * min(1.0, 2 * heal))[:, None]  # the dark round each gash
        gash = torn * inside(nail - 0.13 * (0.3 + 0.7 * heal)) * (heal > 0) * storm * alive
        hot = torn * inside(nail - 0.09) * alive * (st["claw"] < (2 if s.since < 2.5 else 0.6))  # white at first
        paint(rgb, gash * (1 - hot), c["laser"])
        paint(rgb, hot, c["chalk"])
    hush = np.clip(1.12 * s.light - 0.12, 0, 1)
    rgb *= hush

    # --- the cat --------------------------------------------------------------
    wake = st["wake"] * alive * (hush if s.light < 0.9 else 1.0)
    if wake > 0.02:
        face = st["beat"] // 8 % 4
        if ear.beat:
            st["spot"] += 1
        st["blink"] = 1.0 if h.note else st["blink"] * np.exp(-d / 0.35)
        pair = RING[face], RING[(face + 1) % 4]
        mid = (st["corner"][pair[0]] + st["corner"][pair[1]]) / 2
        side = st["corner"][pair[1]] - st["corner"][pair[0]]
        low = (-1.3, 0.1, -1.3, 0.9)[st["spot"] % 4]
        hunt = st["beat"] // 4  # one eye hunts slowly, along the far posts and the floor between them
        slide = (0.0, 0.42, -0.3, 0.2, -0.45)[st["spot"] % 5]
        # Its brow and cheeks: the edges round the eyes, a hatched drawing the growl makes solid
        skull = np.array([set(e) == set(pair) or (e[0] ^ e[1]) == 2 and bool(set(e) & set(pair)) for e in TOUR] + [False])
        depth = np.minimum(np.abs(xyz[:, 1] - 1.3) / 2.6, 1)  # down the cheeks as far as the growl is loud
        fur = skull[edge] * ((along * 9 + 0.5 * g.lane) % 1 < 0.3 + 0.75 * st["solid"]) * (depth < 0.12 + 0.9 * st["solid"])
        paint(rgb, fur * wake * s.hero_light * 0.9 * (0.4 + 0.6 * st["solid"]) * (not girders) * (storm > 0.5), c["amber"])
        for k, eye in enumerate(pair[:1] if stalk else pair):
            spread = (-1 if k == 0 else 1) * (0.5 if st["spot"] % 2 else 0.18)
            goal = -mid * (1, 0, 1) + side * (slide * 0.4 + spread) + np.array([0, low, 0])
            if stalk:
                goal = -mid * (1, 0, 1) + side * (0.5, 0.5, -0.5, -0.5)[hunt % 4]
                goal[1] = (0.7, -1.1, -1.1, 0.5)[hunt % 4]
            st["aim"][k] += (goal - st["aim"][k]) * (1 - np.exp(-d / (0.8 if stalk else 0.10)))
            ray = st["aim"][k] - st["corner"][eye]
            ray = (ray / (np.linalg.norm(ray) + 1e-6)).astype(np.float32)
            q = xyz - st["corner"][eye]
            t = q @ ray
            gap = np.sqrt(np.maximum(np.square(q).sum(axis=1) - t * t, 0))
            wide = 0.26 + 0.24 * st["solid"] if stalk else 0.28 + 0.24 * st["solid"] + 0.55 * np.exp(-st["clock"] / 2)
            wide += 0.35 * f.pad["eyes"].held  # held while the eyes are already open, they glare
            burn = np.clip((wide - gap) / 0.03, 0, 1) * (t > 0.7)
            core = np.clip((0.4 * wide - gap) / 0.03, 0, 1) * (t > 0.7)
            hot = wake * (0.55 + 0.45 * h.level) * s.hero_light
            rgb *= (1 - burn * wake)[:, None]
            paint(rgb, burn * hot, c["laser"])
            paint(rgb, core * hot * 0.8, c["amber"])
            # The eye: amber iris with a black slit that opens on each growl
            mine = g.corner & (g.near == eye)
            slit = np.abs((q[:, 0] * side[0] + q[:, 2] * side[2]) / 2.6 * (1 if k == 0 else -1) - 0.16)
            iris = mine * (slit > 0.02 + 0.07 * st["blink"])
            rgb *= (1 - mine * wake)[:, None]
            paint(rgb, iris * wake * s.hero_light * (0.6 + 0.4 * h.level), c["amber"])
    peek = s.hero_light * (1 - hush) * alive * (act > 0)
    if peek > 0.05:  # in the dark before a drop, two slits
        near = np.isin(g.near, (RING[0], RING[1])) & g.corner
        slit = np.abs(np.abs(xyz[:, 0]) - 1.2) < 0.03
        paint(rgb, near * slit * peek, c["amber"])
    np.clip(rgb, 0, 1, out=rgb)
