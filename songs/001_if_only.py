"""Letters never sent. A pen of pale light writes a line of joined-up words along the truss, each
note of the tune pushing it on, loses its nerve half way and rubs the line out again. A faint
trace of every line stays on the frame. In the breakdown loose sheets of paper drift up through the
dark, and the old words can be read only where a sheet passes, red where two sheets overlap.

The hero: the tune is the pen, and in the drop the bass is spilt ink, one corner a note.
First drop: two letters that crossed in the post. They hit at full width and get narrower on each
of the next beats. A blue sheet falls and a red one climbs, tumbling
opposite ways through a dark cube, lit only where the frame cuts them, and they turn paper-white
only where they touch. Full stops shaken loose hop along the frame. Then the snares score lines
out in red, a typewriter hammers round the frame and the page is torn in two. Later the letter is folded into a paper plane that the
tune pushes round the frame, dragging a line of ink, with a red reply on its tail.
Second drop: the back of the envelope, four white flaps with burning edges that fold shut one a beat.
Then the envelope itself, a flat box turning over with its edges alight and its inside black.
The letter slides through and shows white only inside it. Then a ragged burning edge
crosses the frame, soon one from each end. The pen finally finishes a letter, and in the last chorus
the plane flies with its wings alight.
"""

import numpy as np

from cube_dance.songkit import Hero, Place, Score, Walkers, box, inside, slab, turned

API = 1
SONG = {"title": "02. Waeys & Klinical - If Only", "artist": "", "bpm": 174, "seconds": 248}
SWATCHES = {"page": "#fff1d6", "ink": "#1c2bff", "pale": "#a9bcff", "red": "#ff0a24", "rubber": "#ff8f9c",
            "fire": "#ff5a08"}

# Corners are numbered x*4 + y*2 + z. Each letter runs along four edges and is meant to stop after two.
LETTERS = ((2, 6, 7, 5, 1), (3, 1, 5, 4, 6), (4, 0, 2, 3, 7), (5, 7, 3, 2, 0),
           (6, 4, 5, 1, 3), (1, 0, 4, 6, 2), (7, 3, 2, 0, 4), (0, 1, 3, 7, 6))
CORNER_WALK = (0, 7, 5, 2, 4, 3, 1, 6)


def setup(cube):
    at, rng = Place(cube), cube.rng
    p = cube.xyz / 1.33
    flat = np.abs(np.stack((at.x, at.y, at.z), 1))
    axis = flat.argmin(axis=1)
    along = np.clip(0.5 + p[np.arange(cube.n), axis] / 2, 0, 1)
    # Handwriting: words of uneven length, and within a word the line swaps between the
    # truss's rails, up and down like joined-up letters.
    side = np.where(axis == 1, np.abs(p[:, 0]), np.abs(p[:, 1])) > 0.865
    script = np.zeros(cube.n, np.float32)
    for e in range(12):
        mine, a = at.edge == e, 0.0
        while a < 1:
            word, wide = rng.uniform(0.13, 0.34), rng.uniform(0.030, 0.045)
            inside = mine & (along >= a) & (along < a + word)
            up = np.sin(np.pi * (along - a) / wide) > 0
            script[inside & (up == side)] = 1.0
            script[inside & (up != side)] = 0.10
            a += word + 0.055
    paths = []
    for letter in LETTERS:
        far = np.full(cube.n, 99.0, np.float32)
        for i, (a, b) in enumerate(zip(letter, letter[1:])):
            idx, part = cube.route(a, b)
            far[idx] = np.minimum(far[idx], i + part)
            # The same line on the opposite side, so everyone round the cube sees a pen
            idx, part = cube.route(a ^ 5, b ^ 5)
            far[idx] = np.minimum(far[idx], i + part)
        paths.append(far)
    ragged = 0.10 * np.sin(9 * p[:, 0] + 5 * p[:, 1]) + 0.07 * np.sin(17 * p[:, 2] - 11 * p[:, 1]) + 0.05 * at.grain
    return {
        "hero": Hero("voice", 330, 1150), "bass": Hero("bass", 45, 230), "score": Score(), "at": at,
        "script": script, "along": along, "axis": axis, "paths": paths, "ragged": ragged.astype(np.float32),
        "mid": np.abs(along - 0.5) * 2, "p": p.astype(np.float32), "tear": p[:, 0] * 0.8 + p[:, 2] * 0.45 + 0.35 * p[:, 1] + 1.6 * ragged,
        "burn": (p[:, 0] + 0.9 * p[:, 1] + 0.8 * p[:, 2]) / 2.7 + 1.2 * ragged,
        "pens": [], "next": 0, "ghost": np.zeros(cube.n, np.float32), "blots": [], "corner": 0,
        "strikes": [], "stroke": 0, "key": 0, "hit": 0.0, "stops": Walkers(cube, 5), "xyz": cube.xyz.astype(np.float32), "rise": 0.0, "torn": 0.0, "flip": 1.0, "wrote": 0.0,
        "fly": 0.6, "acts": 0, "since": 999.0, "began": 0, "rest": 0.0,
    }


def dart(xyz, turn, size):
    """A paper plane going round the frame, diving from the top ring to the bottom one. Metres to its skin."""
    a, b = np.cos(turn), np.sin(turn)
    out = 1.25 / max(abs(a), abs(b))
    high = 1.15 * float(np.clip(1.7 * np.sin(0.75 * turn), -1, 1))
    p = turned(xyz, -turn, 0.0, 0.3, (a * out, high, b * out))
    wing = np.abs(p[:, 0])
    return np.maximum(np.maximum(wing - 0.5 * (size - p[:, 2]), -size - p[:, 2]), np.abs(p[:, 1] - 0.3 * wing) - 0.24), high


def add(rgb, tone, much):
    rgb += tone * much[:, None]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, span = s.ear, s.span
    b = st["bass"].hear(f.audio, ear, dt, span)
    beats = dt / span
    if f.discontinuity:
        st["pens"].clear(), st["blots"].clear(), st["strikes"].clear()
        st["ghost"][:] = 0
        st.update(acts=0, since=999.0, began=0, rest=0.0)
    # Only a long breakdown turns the page. A short gap inside a drop carries on where it was.
    st["since"] = min(999.0, st["since"] + beats)
    if s.drop and (not st["acts"] or st["rest"] > 28):
        st["acts"], st["since"], st["began"], st["rest"] = st["acts"] + 1, 0.0, ear.beats, 0.0
    if st["since"] > 8:  # the rest before a drop is still being counted as it lands
        st["rest"] = max(st["rest"], s.calm)
    since = st["since"]
    alive = min(1.0, 3 * f.energy)
    storm, script = s.storm, st["script"]
    burning = st["acts"] >= 2
    scene = (ear.beats - st["began"]) // 32 % 4 if storm > 0.3 else -1
    quiet = 1 - min(1.0, s.drive * 1.2)
    st["hit"] = 1.0 if ear.beat else st["hit"] * np.exp(-beats / 0.45)
    st["wrote"] = 1.0 if h.note else st["wrote"] * np.exp(-beats / 0.7)
    st["fly"] += beats * (0.14 + 0.05 * storm + 0.34 * st["wrote"])
    flying = storm > 0.3 and since >= 128 and (burning or scene == 0)
    st["ghost"] *= np.exp(-beats / (90 if storm < 0.3 else 10))

    # --- what's left of old letters: they float up in the breakdown --------------------
    st["rise"] += beats * 0.035
    if storm < 0.9:
        lost = quiet * (st["acts"] > 0) * alive * (1 - storm)
        add(rgb, c["ink"] * 0.6 + c["pale"] * 0.25, st["ghost"] * (0.10 * alive * (1 - storm) - 0.05 * lost))
        if lost > 0.02:
            words = np.maximum(script * 0.75, st["ghost"])
            seen = np.zeros(g.n, np.float32)
            for k in range(3):
                high = -1.9 + 3.8 * ((st["rise"] * (0.75 + 0.2 * k) + k / 3) % 1.0)
                sway = st["rise"] * (1.3 - 0.4 * k) + 2.1 * k
                seen += inside(slab(turned(st["xyz"], sway, 0.42 * np.sin(1.7 * sway + k), 0.0, (0, high, 0)), 0.17))
            add(rgb, c["pale"], words * (seen > 0.5) * (seen < 1.5) * (0.55 + 0.35 * st["wrote"]) * lost)
            add(rgb, c["red"], (seen >= 1.5) * 0.9 * lost)

    if storm > 0.02:
        # --- spilt ink: every bass note bursts a corner and it soaks along the truss ----------
        if b.note and storm > 0.3:
            st["blots"] = st["blots"][-2:] + [[0.0, CORNER_WALK[st["corner"] % 8], b.pitch]]
            st["corner"] += 1
        spill = np.zeros(g.n, np.float32)
        for blot in st["blots"]:
            blot[0] += beats
            reach = 0.30 * (1 - np.exp(-blot[0] / 0.4)) + 0.10
            wet = np.clip((reach + 0.4 * st["ragged"] - g.gaps[:, blot[1]]) * 9, 0, 1)
            spill = np.maximum(spill, wet * np.exp(-blot[0] / 0.9))
        soak = (0.35 + 0.65 * b.level) * storm
        if not burning:
            page = {0: 0.0, 1: 0.45, 2: 0.35, 3: 0.8}.get(scene, 0.4)
            add(rgb, c["ink"], spill * soak * (1.15 - 0.5 * page))
            if scene == 1:
                # A typewriter: each beat hammers the next cell on every side, and a red ribbon returns
                if ear.beat:
                    st["key"] += 1
                turn = (g.around * 4) % 1.0
                again = since >= 128  # the second page is typed backwards, in red, and bites into the posts
                if again:
                    turn = 1 - turn
                row = 1 - (st["key"] // 8 % 4 + 0.5) / 4
                cell = (np.abs(turn - (st["key"] % 8 + 0.5) / 8) < 0.075) & ((np.abs(g.y) > 0.6) | again & (st["key"] % 4 == 0))
                done = (turn < (st["key"] % 8) / 8) & (g.y > 0.6)
                add(rgb, c["red"] if again else c["pale"], script * done * (0.8 if again else 0.55) * storm)
                add(rgb, c["page"], cell * (0.25 + 1.0 * st["hit"]) * storm)
                add(rgb, c["ink"] if again else c["red"], (np.abs(g.up - row) < 0.07) * g.post * (0.35 + 0.65 * st["hit"]) * storm)
            elif scene == 2:
                # Torn in two. The halves take turns, and the rip shows white.
                if ear.snap and st["torn"] > 1.5:
                    st["flip"], st["torn"] = -st["flip"], 0.0
                st["torn"] += beats
                side = st["tear"] * st["flip"]
                half = (side > 0) & (side < 0.55)  # a strip along the rip, blue one side and red the other
                add(rgb, c["ink"] * 1.3 if st["flip"] > 0 else c["red"], (0.35 + 0.65 * script) * half * (0.45 + 0.65 * np.exp(-st["torn"] / 0.8)) * storm)
                gap = 0.05 + 0.18 * np.exp(-st["torn"] / 0.5)
                add(rgb, c["page"], np.clip(1.5 - np.abs(np.abs(st["tear"]) - gap) / 0.05, 0, 1) * 0.9 * storm)
            elif scene == 3:
                line = np.clip(1 - np.abs((st["along"] - st["rise"] * 6) % 1.0 - 0.5) * 6, 0, 1)
                add(rgb, c["pale"], script * line * 0.8 * storm)
        elif since > 15:
            # The fire. Its edge crosses in eleven beats, dies down, and every eight bars it comes from the other end.
            # From the ninth bar of it a second fire starts at the far end while the first dies.
            flick = 0.6 + 0.4 * np.sin(40 * g.lane + 7 * st["burn"] - 5 * since * (0.5 + g.lane))
            way = -1 if scene % 2 == 1 else 1
            for k in range(2 if since >= 64 else 1):
                lap = (since + 8 * k) % 16
                front = -1.05 + 2.6 * min(1.0, lap / 11)
                gone = front - st["burn"] * way * (1 - 2 * k)
                edge = np.clip(1.4 - np.abs(gone) / 0.07, 0, 1)
                glow = np.clip(gone * 6, 0, 1) * np.exp(-np.clip(gone, 0, 0.8) / 0.10)
                unburnt = np.clip(-gone * 8, 0, 1) * (gone > -0.28)
                if scene in (0, 2):
                    add(rgb, c["page"] * 0.6 + c["fire"] * 0.3, script * unburnt * (0.22 + 0.30 * st["hit"]) * storm)
                    add(rgb, c["fire"], glow * flick * 1.1 * storm)
                else:  # the words go dark on glowing paper
                    add(rgb, c["fire"] * 0.55 + c["red"] * 0.3,
                        (1 - script) * np.maximum(glow, 0.6 * unburnt) * (0.5 + 0.5 * b.level) * storm)
                add(rgb, c["page"] * 0.6 + c["fire"] * 0.8, edge * 1.1 * storm)
            add(rgb, c["red"] * 0.8 + c["fire"] * 0.3, spill * soak * 0.75)
            ash = (g.up * 1.4 - st["rise"] * 9 * (0.7 + 0.6 * g.lane) + g.lane * 5) % 1.0
            add(rgb, c["page"], np.exp(-(1 - ash) / 0.05) * (g.lane > 0.55) * g.post * 0.8 * storm)

    # --- crossed out: a red stroke through one or two pairs of edges on the snare --------------
    if ear.snap and storm > 0.4 and (not st["strikes"] or st["strikes"][-1][0] > 0.8):
        st["stroke"] += 1
        st["strikes"] = st["strikes"][-1:] + [[0.0, (0, 2, 1)[st["stroke"] % 3], st["stroke"] % 2]]
    for one in st["strikes"]:
        one[0] += beats
        where = st["along"] if one[2] else 1 - st["along"]
        shown = (st["axis"] == one[1]) * (g.edge % 2 == one[2]) * np.clip((one[0] * 3.2 - where) * 10, 0, 1) * np.exp(-one[0] / 0.75)
        rgb *= (1 - 0.8 * shown)[:, None]
        add(rgb, c["fire"] if burning else c["red"], shown * 1.2 * storm)

    # --- the letter, folded into a plane. The tune pushes it; a reply flies on its tail -------
    if flying:
        rgb *= 0.55 if burning else 0.4
        lift = (0.75 + 0.35 * max(st["wrote"], h.level)) * storm
        for k in range(2):
            turn = (-1 if burning else 1) * (st["fly"] + np.pi * k)
            if burning:  # the other way round, and mirrored so that it still goes nose first
                plane, high = dart(st["xyz"] * np.array([1, 1, -1], np.float32), -turn, 1.05 - 0.2 * k)
            else:
                plane, high = dart(st["xyz"], turn, 1.0 - 0.2 * k)
            behind = ((turn / (2 * np.pi) - g.around) * (-1 if burning else 1)) % 1.0
            add(rgb, c["fire"] if burning else c["ink"], script * (behind < 0.24) * (np.abs(st["xyz"][:, 1] - high) < 0.4) * lift)
            body, rim = inside(plane), inside(np.abs(plane) - 0.045)
            rgb *= (1 - np.maximum(body, rim))[:, None]
            add(rgb, c["red"] if k else c["page"], body * (1 - rim) * lift)
            add(rgb, c["fire"] if burning else c["page"] if k else c["ink"], rim * lift)

    # --- the drop: two letters that cross, then the envelope they never went in ---------------
    if since < 32 and storm > 0.05:
        rgb *= np.clip((since - 16) / 16, 0.04, 1)
        fade = min(1.0, (32 - since) / 4) * storm
        punch = 0.65 + 0.45 * st["hit"]
        tip = np.pi * since / 8
        if burning:
            yaw = 0.5 + 0.10 * since
            shell = box(turned(st["xyz"], yaw, tip, 0.35), 2.1, 0.42, 1.45)
            within = inside(shell)
            letter = inside(slab(turned(st["xyz"], yaw + 1.57, 0.9 - tip, 0.0), 0.28))
            flame = inside(np.abs(shell) - 0.11 - 0.05 * b.level)
            flap = np.zeros(g.n, np.float32)
            if since < 5:  # the back of the envelope: one of its four flaps folds shut on each beat
                px, py = st["xyz"][:, 0], st["xyz"][:, 1]
                quarter = np.where(py > 0, np.where(px > 0, 2, 0), np.where(px > 0, 1, 3))
                # Each flap stops short of one end, in turn, so the corners take sides
                short = -0.7 - st["xyz"][:, 2] * np.where(quarter % 2, 1, -1)
                fold = np.maximum(np.abs(np.abs(px) - np.abs(py)) - 0.28, short)
                flap = inside(fold) * (quarter >= int(since))
                burnt = inside(np.abs(fold) - 0.07) * (quarter >= int(since))
                add(rgb, c["fire"], burnt * 1.2 * storm)
                add(rgb, c["page"], flap * (1 - burnt) * storm)
                flap = np.maximum(flap, burnt)
                flame = flame * (quarter < int(since))  # the envelope shows only where a flap has shut
                letter = letter * (quarter < int(since))
            add(rgb, c["fire"], flame * (1 - flap) * punch * fade)
            add(rgb, c["page"], letter * within * (1 - flame) * (1 - flap) * 1.1 * punch * fade)
        else:
            sway = 0.95 * np.cos(np.pi * since / 8)
            wide = (0.38, 0.32, 0.26, 0.22)[int(since)] if since < 4 else 0.20  # a step narrower on each beat
            mine = inside(slab(turned(st["xyz"], 0.6 + 0.12 * since, tip + 0.25, 0.0, (0, sway, 0)), wide))
            yours = inside(slab(turned(st["xyz"], 2.1 - 0.12 * since, 0.25 - tip, 0.0, (0, -sway, 0)), wide))
            both = mine * yours
            # From the third bar on, the blue one is rubbed out from the middle of every edge
            rub = np.clip((since - 8) / 20, 0, 1)
            left = (st["mid"] > rub) | (since < 8)
            add(rgb, c["ink"], mine * (1 - both) * left * (0.5 + 0.5 * script if since >= 4 else 1.0) * 1.3 * punch * fade)
            add(rgb, c["rubber"], mine * (np.abs(st["mid"] - rub) < 0.06) * (since > 8) * 0.8 * fade)
            add(rgb, c["red"], yours * (1 - both) * punch * fade)
            add(rgb, c["page"], both * 1.2 * punch * fade)
        # Full stops knocked off the page: they leap on the beat and creep between
        st["stops"].move(beats * (0.10 + 0.75 * st["hit"]))
        add(rgb, c["page"], np.minimum(1, st["stops"].light(0.15).max(axis=1) * 1.6) * fade)

    rgb *= s.light * (1 - 0.45 * h.shine * (1 - 0.6 * storm))

    # --- the hero: the pen --------------------------------------------------------------
    pens = st["pens"]
    many = 1
    if storm > 0.5:
        many = 1 if scene in (0, 3) and since > 24 and not flying else 0
    if len(pens) < many and alive > 0.1 and (h.on or not pens):
        pens.append([st["next"] % 8, 0.0, 0.0, 0.0])  # letter, how far, state, eraser's rest
        st["next"] += 3
    for pen in list(pens):
        far = st["paths"][pen[0]]
        stop = 4.0 if burning and storm > 0.3 else 2.05
        if pen[2] == 0:
            pace = 0.05 + 0.10 * h.level + 0.42 * st["wrote"] + 0.25 * storm
            pen[1] += beats * pace * alive
            if pen[1] >= stop:
                pen[2] = 1
        elif pen[2] == 1:
            pen[3] += beats  # it hesitates
            if pen[3] > 1.5:
                pen[2] = 2
                st["ghost"] = np.maximum(st["ghost"], script * (far < stop))
        else:
            pen[1] -= beats * 0.55
            if pen[1] <= 0:
                pens.remove(pen)
                continue
        head = pen[1]
        line = script * np.clip((head - far) * 25, 0, 1)
        if storm > 0.3:  # in the drops the ink dries fast: only the last edge or so stays lit
            line = line * (head - far < 1.2)
        fresh = np.exp(-np.clip(head - far, 0, 9) / 0.35)
        power = alive * s.hero_light * (1 - 0.35 * storm)
        add(rgb, c["pale"] * 0.75 + c["page"] * 0.25, line * (0.30 + 0.30 * h.level + 0.6 * fresh * st["wrote"]) * power)
        if pen[2] < 2:
            shake = 0.02 * np.sin(20 * pen[3]) if pen[2] else 0.0
            nib = np.exp(-np.square((far - head - shake) / (0.035 + 0.04 * st["wrote"])))
            add(rgb, c["page"], nib * (0.55 + 0.75 * max(st["wrote"], h.level)) * power)
        else:  # the rubber, wide and soft, scrubbing to and fro
            scrub = head + 0.09 * np.sin(2 * np.pi * s.ear.beats + 9 * head)
            add(rgb, c["rubber"], np.exp(-np.square((far - scrub) / 0.13)) * (0.45 + 0.55 * g.grain) * 0.8 * power)
