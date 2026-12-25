"""Fly agarics grow on the frame. A teal pulse creeps through the mycelium along the floor, climbs a
post and feeds the red, white-spotted cap on its corner, and each growl of the bass swells the next cap.

Four ideas: caps that swell with the growl; mycelium feeding them from underneath; spores, loose gold
dots that wander the frame; and a face that shows up in the pattern, two corners for eyes and a grin
along the floor that opens with the voice. In the quiet parts two mushrooms grow, and a violet
sheet rises through the dark with a slice of mushroom on it and turns the spores it touches white. The verses
take turns between a thick slab cut from a giant cap, red skin over pale flesh over violet gills, that wheels
around the frame at a slant, white skirts that slide up two stems with the voice and the growl, and gills that wheel
around the crown. At a drop all four caps tear open on the beat and their rims jump down the posts, one
jump a beat. Then a colony, one giant tilting mushroom, the face, and a fairy ring take turns.
The second drop hangs upside down in poison colours and the third has both worlds at once. After that two
giant caps burst from opposite corners and turn gold where they collide, or the cube splits down the
middle, red on one side and poison on the other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, donut, inside, skin, tube, turned

API = 1
SONG = {"title": "01 - Infected Mushroom - Never Mind", "artist": "", "bpm": 130, "seconds": 365}
SWATCHES = {"cap": "#ff1206", "wart": "#fff2dc", "thread": "#00d9a0", "gill": "#7a18ff",
            "spore": "#ffb020", "poison": "#e000c8"}
SIDE = 2.6
CAP, WART, THREAD, GILL, SPORE, POISON = range(6)


def setup(cube):
    x, y, z = cube.xyz.T
    half = float(np.abs(cube.corner_xyz).max())
    feet = [(-half, -half), (-half, half), (half, half), (half, -half)]
    worlds = []
    for way in (1, -1):  # growing up from the floor, and hanging from the ceiling
        high = way * y + half
        paths, caps = [], []
        for cx, cz in feet:
            flat = np.abs(x - cx) + np.abs(z - cz)
            # Metres along the thread: over the ground to the foot of this post, then up it
            path = np.where(high < 0.22, 2 * SIDE - flat, np.where(flat < 0.4, 2 * SIDE + high, -9.0))
            paths.append(path.astype(np.float32))
            gap = np.sqrt((x - cx) ** 2 + (z - cz) ** 2 + (SIDE - high) ** 2)
            caps.append(gap.astype(np.float32))
        worlds.append({"path": paths, "cap": caps, "under": high > SIDE - 0.62, "high": high.astype(np.float32),
                       "xyz": (cube.xyz * np.array([1, way, 1])).astype(np.float32)})
    faces = []
    for side in range(4):
        out, along = (x, z) if side % 2 == 0 else (z, x)
        out = out if side < 2 else -out
        on = out > half - 0.22
        eye = np.sqrt((np.abs(along) - half) ** 2 + (y - half) ** 2 + (out - half) ** 2)
        grin = np.where(y < -half + 0.2, np.abs(along), np.where(np.abs(along) > half - 0.2, half + y + half, 99))
        faces.append((np.where(on, eye, 9).astype(np.float32), np.where(on, grin, 99).astype(np.float32)))
    colours = [[int(SWATCHES[k][i:i + 2], 16) / 255 for i in (1, 3, 5)] for k in SWATCHES]
    crown = [way * y > half - 0.3 for way in (1, -1)]
    around = (np.arctan2(z, x) / (2 * np.pi) % 1).astype(np.float32)
    clash = []  # metres from two opposite corners, for each way two caps can collide
    for a in ((1, -1, 1), (-1, -1, 1)):
        spot = np.array(a) * half
        clash.append([np.linalg.norm(cube.xyz - way * spot, axis=1).astype(np.float32) for way in (1, -1)])
    return {"crown": crown, "around": around, "clash": clash, "skirt": 0.5, "ink": np.zeros((6, cube.n), np.float32), "palette": np.array(colours, np.float32), "growl": Hero("bass", 60, 330), "voice": Hero("voice", 280, 1100), "score": Score(), "at": Place(cube),
            "worlds": worlds, "faces": faces, "spores": Walkers(cube, 9), "size": np.zeros(4), "speed": np.zeros(4),
            "glow": np.zeros(4), "now": 0, "pulses": [], "beats": 0, "wind": 0.0, "turn": 0.0, "grin": 0.0, "wait": 0.0}


def render(f, rgb):
    st, dt = f.state, f.dt
    growl = st["growl"]
    s = st["score"].follow(f, growl)
    ear, step = s.ear, dt / s.span
    voice = st["voice"].hear(f.audio, ear, dt, s.span)
    if f.discontinuity:
        st["pulses"].clear()
        st["size"][:] = st["speed"][:] = st["glow"][:] = 0
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    act = (max(0, s.drops - 1) + max(0, s.scene) // 4) % 3  # a long song changes worlds without a drop too
    stage = max(0, s.drops - 1) + max(0, s.scene) // 4
    stage = stage if stage < 5 else 3 + (stage - 3) % 2  # late on, colliding caps and a split cube swap
    pick = ([0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1])[stage]
    red = CAP if act != 1 else POISON
    flesh_of = [POISON if stage >= 3 and up else CAP if stage >= 3 else red for up in pick]
    ink = st["ink"]  # one sheet of brightness for each colour
    ink[:] = 0
    hall = s.storm > 0.62 and s.drive > 0.4
    order = ((0, 1, 2, 3), (1, 2, 3, 0), (3, 1, 0, 2), (1, 3, 0, 2), (3, 1, 0, 2))[stage]
    scene = order[max(0, s.scene) % 4] if hall else -1
    quiet = s.drive < 0.4
    verse = max(0, s.scene) % 3 if not hall and not quiet and s.since > 8 else 0
    st["turn"] += way * step

    # --- the threads: a pulse each beat, two beats to reach the cap it feeds --------
    if ear.beat or quiet and st["turn"] // 4 != (st["turn"] - way * step) // 4:
        st["beats"] += 1
        st["pulses"] = st["pulses"][-3:] + [[0.0, (st["beats"] * (1 if quiet else 3)) % 4]]
    pace = 1.6 if quiet else 3.6  # metres a beat
    calm_threads = 0.45 if scene > 0 or verse else 1.0
    for pulse in st["pulses"]:
        pulse[0] += step * pace
        behind = pulse[0] - st["worlds"][pick[pulse[1]]]["path"][pulse[1]]
        tail = 1.5 if quiet else 0.9
        body = (behind > 0) * np.clip(1 - behind / tail, 0, 1) ** 1.5
        knots = 0.25 + 0.75 * (behind % 0.3 < 0.17)
        ink[THREAD] += body * knots * 0.75 * calm_threads * alive
        ink[WART] += (np.abs(behind - 0.04) < 0.05) * 0.7 * calm_threads * alive
    st["pulses"] = [p for p in st["pulses"] if p[0] < 9.4]

    # --- the giant: a tilting dome with its gills, and a foot on the ground ----------
    if scene == 1:
        big = st["worlds"][act == 1]
        lean = 0.30
        p = turned(big["xyz"], yaw=st["turn"] * 0.2, pitch=lean, at=(0, -0.1, 0))
        swell = 1.90 + 0.36 * growl.level
        dome = np.maximum(ball(p, swell), 0.42 - p[:, 1])
        spots = np.sin(p[:, 0] * 7.5) * np.sin(p[:, 2] * 7.5 + 1) > 0.35
        lit = inside(dome) * (0.45 + 0.65 * growl.level)
        ink[red] += lit * ~spots
        ink[WART] += lit * spots
        ink[GILL] += skin(p[:, 1] - 0.30, 0.09) * 0.95
        if stage >= 3:  # a rival cap rolls around the floor and pushes into it: gold where they meet
            a = -st["turn"] * np.pi / 16
            rival = ball(big["xyz"] - np.array([1.5 * np.cos(a), -0.8, 1.5 * np.sin(a)], np.float32), 1.25 + 0.55 * growl.level)
            other = POISON if red == CAP else CAP
            mine = rival < 0
            both = mine & (dome < 0)
            ink[other] += mine * (0.5 + 0.5 * growl.level)
            ink[:, both] = 0
            ink[SPORE] += both
            ink[WART] += (np.abs(rival) < 0.06)
        foot = np.maximum(tube(big["xyz"], 1.36 + 0.10 * ear.thump), big["high"] - 0.3)
        ink[WART] += inside(foot) * 0.35

    # --- the fairy ring: rings of light that wheel through the frame ----------------
    if scene == 3:
        for k in range(1 + (stage > 0)):
            p = turned(f.cube.xyz, yaw=st["turn"] * 0.196 * (1 - 2 * k), pitch=0.75 + 0.5 * k)
            d = donut(p, 1.72 + 0.12 * growl.level, 0.24 + 0.12 * growl.level)
            lit = inside(d)
            beads = (np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi) * 16 + st["turn"] / 4) % 1 < 0.3
            tone = red if k == 0 else GILL
            ink[tone] += lit * ~beads * (0.55 + 0.45 * growl.level)
            ink[WART] += lit * beads * 0.9

    # --- the caps ------------------------------------------------------------------
    st["wait"] -= step
    # A long growl hands over to the next cap on the beat
    if (growl.note or ear.beat and st["wait"] < -0.9 and growl.on) and st["wait"] <= 0 and not quiet:
        st["now"] = (st["now"] + (1 if act else 2 if st["now"] % 2 else 3)) % 4
        st["speed"][st["now"]] += 4.0
        st["glow"][st["now"]] = 1.0
        st["wait"] = 0.9
    share = {-1: (0.95, 0.0, 0.0)[verse], 0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0}[scene]
    goal = np.full(4, 0.34 if hall else 0.0)
    if hall and stage:  # later choruses answer from the corner across
        goal[(st["now"] + 2) % 4] = 0.45 + 0.45 * ear.thump
    if not hall:
        goal[(st["now"] + 2) % 4] = 0.55
    goal[st["now"]] = 0.75 + 0.55 * growl.level
    if quiet:  # every 16 beats another mushroom grows, with a smaller one across from it
        if st["turn"] // 16 != (st["turn"] - way * step) // 16:
            st["now"] = (st["now"] + 1) % 4
        goal[:] = 0
        goal[(st["now"] + 2) % 4] = 0.45
        goal[st["now"]] = 0.72 + 0.12 * np.sin(st["turn"] * np.pi / 8)
    goal *= share
    hurry = min(step, 0.1)
    st["speed"] += ((goal - st["size"]) * 26 - st["speed"] * 6.5) * hurry
    st["size"] = np.clip(st["size"] + st["speed"] * hurry, 0, 1.28)
    st["glow"] *= np.exp(-step / 1.2)
    fresh = s.since < 5
    for k in range(4):
        r, w = st["size"][k], st["worlds"][pick[k]]
        if r < 0.06 or fresh and s.since < 2:
            continue
        d = w["cap"][k]
        lit = (d < r) & w["under"]
        q = d / r
        spots = (np.abs(q - 0.42) < 0.09) | (np.abs(q - 0.76) < 0.07)
        power = (0.55 + 0.40 * growl.level * (k == st["now"]) + 0.5 * st["glow"][k]) * alive
        ink[flesh_of[k]] += lit * ~spots * power
        ink[WART] += lit * spots * min(1.0, power * 1.15)
        ink[GILL] += (np.abs(d - r) < 0.055) * power * 1.2

    # --- the sliced cap: a thick slab of mushroom cuts the frame at a slant and wheels around it ---
    # Red warted skin on top, pale flesh, then a dark line and the violet gills. The growl fattens it
    if not hall and verse == 0 and s.since > 5:
        if quiet:  # it rides up on the violet sheet
            p = turned(f.cube.xyz, yaw=st["turn"] * 0.05, pitch=0.35, at=(0, -1.9 + 3.8 * (st["turn"] / 16 % 1), 0))
            up, fat = p[:, 1] - 0.36, 0.25
        else:
            sway = 0.45 * np.sin(st["turn"] * np.pi / 16)
            p = turned(st["worlds"][pick[0]]["xyz"], yaw=st["turn"] * np.pi / 32, pitch=0.62, at=(0, sway, 0))
            up, fat = p[:, 1], 0.38 + 0.30 * growl.level
        slab = (up > -0.46) & (up < 0.10 + fat)
        skin_ = slab & (up > 0.10)
        spots = np.sin(p[:, 0] * 7.5) * np.sin(p[:, 2] * 7.5 + 1) > 0.35
        ink[:, slab] = 0
        ink[red] += (skin_ & ~spots) * (0.75 + 0.25 * growl.level) * alive
        ink[WART] += (skin_ & spots) * alive
        ink[WART] += (slab & (up < 0.10) & (up > -0.18)) * (0.65 + 0.3 * voice.level) * alive
        ink[GILL] += (slab & (up < -0.26)) * alive
        if quiet:  # and a young stem pushes out of the ground under the mushroom that is growing
            climb = st["worlds"][pick[st["now"]]]["path"][st["now"]] - 2 * SIDE
            ink[WART] += (climb > 0) * (climb < 0.95 * (st["turn"] / 16 % 1)) * 0.8 * alive

    # --- the stem: one post, and a skirt that slides to the height of the sung note ------
    if verse == 1:
        want = 0.35 + 1.9 * (voice.pitch if voice.on else 0.3)
        st["skirt"] += (want - st["skirt"]) * (1 - np.exp(-step / 0.12))
        k = int(st["turn"] // 16) % 4
        # The voice slides one skirt, and the growl pumps another on the post across
        for k, high, wide in ((k, st["skirt"], voice.level), ((k + 2) % 4, 0.3 + 1.6 * growl.level, growl.level)):
            w = st["worlds"][pick[k]]
            climb = w["path"][k] - 2 * SIDE
            gap = climb - high
            ink[WART] += (climb > 0) * (np.abs(gap) < 0.22 + 0.16 * wide) * alive
            ink[GILL] += (climb > 0) * (gap < -0.3) * (gap > -0.95) * alive
            ink[flesh_of[k]] += (w["cap"][k] < 0.70 + 0.50 * wide) * w["under"] * (0.75 + 0.25 * wide) * alive
    # --- the gills: hard blades wheeling around the crown, opened by the growl ------------
    if verse == 2:
        slot = (st["around"] * 12 + st["turn"] / 4) % 4  # three groups, dark between them
        # Tall enough to run down a post as they pass it
        blade = (st["worlds"][pick[0]]["high"] > SIDE - 1.5) & (slot % 1 < 0.45 + 0.40 * growl.level)
        ink[GILL] += blade * (slot < 2) * alive
        ink[red] += blade * (slot >= 2) * (slot < 3) * alive
        ink[WART] += blade * (slot < 3) * (slot % 1 < 0.12) * alive

    # --- spores ----------------------------------------------------------------------
    st["wind"] += ((0.10 if quiet else 0.22) - st["wind"]) * (1 - np.exp(-step / 2))
    if s.drop:
        st["wind"] = 1.6
    st["spores"].move(step * st["wind"] * (way != 0))
    dots = st["spores"].light(0.13 * f.size)
    many = 9 if quiet or s.since < 12 else 4
    ink[SPORE] += dots[:, :many].max(axis=1) * (0.85 if quiet else 0.6) * alive
    if quiet and s.since > 8:  # the sheet rises for 16 beats, tilted, and wakes the spores it meets
        rise = (st["turn"] / 16) % 1
        p = turned(f.cube.xyz, yaw=st["turn"] * 0.05, pitch=0.35, at=(0, -1.9 + 3.8 * rise, 0))
        ink[GILL] += (np.abs(p[:, 1]) < 0.09 + 0.10 * voice.level) * 0.9 * alive
        ink[WART] += (dots.max(axis=1) > 0) * (np.abs(p[:, 1]) < 0.45) * alive

    # --- the face in the pattern -------------------------------------------------------
    shown = scene == 2 or quiet and voice.held > 0.15
    st["grin"] += (shown - st["grin"]) * (1 - np.exp(-step / 0.5))
    if st["grin"] > 0.02:
        side = int(st["turn"] // 8) % 4
        for one in ((side, (side + 2) % 4) if scene == 2 else (side,)):
            eye, grin = st["faces"][one]
            open_ = max(voice.level, growl.level * (scene == 2))
            blink = 0.12 if st["turn"] % 8 < 0.35 or st["turn"] % 8 > 7.65 else 1.0
            white = (eye < 0.52 * blink) & (eye > 0.2 * blink)
            ink *= 1 - 0.6 * st["grin"]
            ink[WART] += white * st["grin"]
            ink[GILL] += (eye <= 0.2 * blink) * st["grin"]
            wide = 0.35 + 1.9 * open_
            if scene == 2:  # the face sits in a full red cap, and its grin fills the floor edge
                wide = 1.5 + 0.8 * open_
                cap = (eye < 1.45) & (eye > 0.52)
                warts = eye % 0.42 < 0.12
                ink[red] += cap * ~warts * (0.7 + 0.3 * open_) * st["grin"]
                ink[WART] += cap * warts * st["grin"]
            teeth = grin % 0.36 < 0.13
            mouth = (grin < wide) * st["grin"] * (0.55 + 0.45 * open_)
            ink[red] += mouth * ~teeth
            ink[WART] += mouth * teeth

    ink *= s.light
    # --- the drop: the caps tear open -------------------------------------------------
    if fresh:
        ink *= np.clip((s.since - 1.2) / 2.5, 0, 1)
        jump = int(s.since)
        steps = (0.5, 1.6, 2.05, 2.45, 2.9, 3.3) if stage != 3 else (1.0, 2.55, 2.85, 3.2, 3.6, 4.1)
        front = steps[jump + 1] + (steps[jump] - steps[jump + 1]) * np.exp(-(s.since - jump) / 0.07)
        back = front - (9.0, 1.5, 1.1, 0.8, 0.6)[jump]  # solid on the first beat, then a rim that thins
        fade = np.clip((5 - s.since) / 1.5, 0, 1)
        if stage == 3:
            one, two = st["clash"][s.drops // 2 % 2]
            a, b = ((d < front) & (d > back) for d in (one, two))
            both = a & b
            for d, on, tone in ((one, a & ~both, CAP), (two, b & ~both, POISON)):
                spots = d % 0.55 < 0.16
                ink[tone] += on * ~spots * fade
                ink[WART] += on * spots * fade
                ink[GILL] += (np.abs(d - front) < 0.09) * fade
            ink[SPORE] += both * fade
        for k in range(4 if stage != 3 else 0):
            w = st["worlds"][pick[k]]
            d = w["cap"][k]
            on_post = w["path"][k] > 2 * SIDE - 0.4
            mine = (d < 1.32) & w["under"] | on_post
            flesh = mine & (d < front) & (d > back)
            spots = d % 0.42 < 0.14
            ink[flesh_of[k]] += flesh * ~spots * fade
            ink[WART] += flesh * spots * fade
            ink[GILL] += mine * (np.abs(d - front) < 0.09) * fade
        ink[SPORE] += dots.max(axis=1) * fade
    rgb += ink.T @ st["palette"]
    np.clip(rgb, 0, 1, out=rgb)
