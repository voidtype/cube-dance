"""Personal: a fingerprint is the one signature nobody else has. The cube is the glass it's left on.

1. The touch. Every bass note is a fingertip landing somewhere on the frame. Hard ridges run
   outward from that point to an oval edge: white-hot at the growing rim, orange while the skin
   is warm. The warmth shrinks back to the fingertip and leaves blue ink that dries thin. Pressing
   harder makes the ridges fatter. A cold dot runs ahead along the edge to where the next one lands.
2. Three real patterns: the whorl (a spiral), the loop (nested hairpins) and the arch (bent bars).
3. The scanner. A thin sheet of cold light reads the glass. In the intro it's nearly alone, with
   one blue touch at a time. In the drop each snare throws it to a new slice. In the breakdown
   it becomes a torch: a cone swinging through a black cube, and old prints show only inside it.
4. The match. First drop: one giant orange thumb is slammed on one corner, then lifts off as a
   ring that runs to the far corner. Second drop: a blue print and an orange one from opposite
   corners, and where their ridges agree the light goes white: identified. After that every
   touch has a twin, and two solid fingertips circle the frame and merge every fourth note.
5. Two suspects: a solid orange thumb and a solid blue one grip opposite corners, a wide oval of
   light over the corner and the three edges that meet there, split by one dark ridge that runs outward.
   Every bar they slide on to the next corner, and stop wherever a fresh print is wet. In the
   breakdown they slide slowly.
6. The scenes: fingertips, a hand along the edges, a slipping smear, a palm flat on one face.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, ball, cone, inside, skin, turned

API = 1
SONG = {"title": "Personal", "artist": "Aktive", "bpm": 174, "seconds": 181}
SWATCHES = {"ink": "#1430ff", "wet": "#0a86ff", "hot": "#ff4a00", "rim": "#ffd9a0", "scan": "#8fe4ff"}
KNOBS = {"ridges": Knob(1.0, 0.6, 1.6), "ink": Knob(1.0, 0.3, 1.5), "scanner": Knob(1.0, 0, 1.5)}
PADS = {"thumb": Pad("fire", "hot"), "scan": Pad("hold", "scan")}
TAU = 2 * np.pi
WHORL, LOOP, ARCH = 0, 1, 2


def frame_at(c):
    """Axes of the skin at a touch: out of the cube, along the finger, across it."""
    out = c / np.linalg.norm(c)
    up = np.array([0.35, 1.0, 0.2]) - out * (out @ np.array([0.35, 1.0, 0.2]))
    up /= np.linalg.norm(up)
    return np.stack((np.cross(up, out), up, out)).astype(np.float32)


def print_of(xyz, c, kind):
    """Distance from the touch in metres (an oval), and which ridge each light is on, in metres."""
    q = (xyz - c) @ frame_at(c).T
    a, b, d = q[:, 0], q[:, 1], q[:, 2]
    r = np.sqrt((1.12 * a) ** 2 + (0.9 * b) ** 2 + d * d)
    if kind == WHORL:
        ridge = r + 0.27 * np.arctan2(b, a) / TAU + 0.04 * np.sin(4 * b + 1.5)
    elif kind == LOOP:  # hairpins round a line that leaves by the bottom
        ridge = np.sqrt((1.1 * a) ** 2 + np.maximum(b, 0.25 * b) ** 2 + d * d)
    else:
        ridge = b + 0.55 * np.exp(-(a * a) / 0.35) + 0.35 * d + 4.0
    return r.astype(np.float32), ridge.astype(np.float32)


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    corners = np.asarray(cube.corner_xyz, np.float32)
    mids = [(corners[i] + corners[i ^ b]) / 2 for i in range(8) for b in (1, 2, 4) if i < i ^ b]
    sites = np.concatenate((corners, np.asarray(mids, np.float32)))
    prints = [[print_of(xyz, c, k) for k in range(3)] for c in sites]
    near = []  # only the lights a normal touch can reach, to keep it quick
    for site in prints:
        near.append([(i, r[i], ridge[i]) for r, ridge in site for i in [np.flatnonzero(r < 1.75)]])
    # Old prints for the breakdown: the frame is covered in them
    old = np.zeros(cube.n, np.float32)
    for site, kind in ((0, WHORL), (3, LOOP), (5, WHORL), (6, ARCH), (1, LOOP), (2, WHORL), (4, ARCH), (7, LOOP)):
        r, ridge = prints[site][kind]
        old = np.maximum(old, (r < 1.25) * (np.cos(TAU * ridge / 0.32) > -0.3))
    # A palm covers a whole face: its lights, how far across they are, and arched ridges
    palms = []
    for axis, side in ((2, 1), (0, 1), (1, 1), (2, -1), (0, -1), (1, -1)):
        i = np.flatnonzero(xyz[:, axis] * side > 1.0)
        u, v = xyz[i, (axis + 1) % 3], xyz[i, (axis + 2) % 3]
        palms.append((i, u + 1.35, u + 0.6 * np.exp(-v * v / 0.5) + 0.3 * v + 4.0))
    routes = {(a, a ^ b): cube.route(a, a ^ b) for a in range(8) for b in (1, 2, 4)}
    return {"grip": 6, "was": 6, "steps": 0, "oval": [(None, None), (None, None)], "step": 0.0, "sheet": 0.0, "palms": palms, "pressed": [], "routes": routes, "dot": None, "goal": 0.0, "turn": 0.0, "lull": 0.0,
            "hero": Hero("bass"), "score": Score(), "xyz": xyz, "sites": sites, "prints": prints, "near": near, "old": old,
            "touches": [], "at": 0, "count": 0, "gap": 9.0, "read": 0.0, "slice": (1, 0.0), "slices": 0,
            "flick": 0.0, "giant": 99.0, "twin": False, "paired": False, "corner": 7, "rest": 0.0}


def touch(s, site, kind, size, heat=1.0, slide=None):
    s["touches"].append({"site": site, "kind": kind, "size": size, "age": 0.0, "heat": heat, "slide": slide})
    del s["touches"][:-5]


def scene_of(s, sc):
    """0 corners, 1 a hand, 2 a smear, 3 a palm, 4 two solid fingertips."""
    return ((0, 4, 3, 2, 4, 3) if s["paired"] else (0, 1, 3, 2, 0, 3))[sc.scene % 6]


def press(s, sc, note_pitch):
    """One bass note, one touch. Where it lands depends on the scene."""
    n = s["count"] = s["count"] + 1
    raging = sc.storm > 0.5
    kind = (WHORL, LOOP, ARCH)[(n // 4 + sc.scene) % 3]
    if not raging:  # a single careful fingertip
        s["at"] ^= (1, 4, 2, 4)[n % 4]
        s["dot"] = [s["at"], s["at"] ^ (1, 4, 2, 4)[(n + 1) % 4], 0.0]
        if sc.drops:  # after the first chorus a second suspect answers from the far corner
            touch(s, s["at"] ^ 7, LOOP, 0.8, 0.0)
        return touch(s, s["at"], (WHORL, LOOP)[n // 4 % 2], 1.0, 0.0)
    scene = scene_of(s, sc)
    if scene == 4:  # two solid fingertips take one step round the frame
        s["goal"] += 1
        return
    if scene == 3:  # a flat palm, with its twin on the far side once there's a match
        s["pressed"] = [[n % 6, 0.0, True]] + ([[(n + 3) % 6, 0.0, False]] if s["paired"] else s["pressed"][:1])
        return
    if scene == 1:  # a hand: fingertips along one side after another
        side = (8, 11, 15, 18, 13, 9, 16, 19, 10, 12, 17, 14)
        return touch(s, side[n % 12], kind, 1.0 + 0.3 * note_pitch)
    s["at"] ^= (1, 4, 2)[n % 3]
    if scene == 2:  # a finger that slips along the edge and smears
        if s["paired"]:
            touch(s, s["at"] ^ 7, kind, 1.05, 0.0, s["at"] ^ 7 ^ (4, 2, 1)[n % 3])
        return touch(s, s["at"], kind, 1.05, 1.0, s["at"] ^ (4, 2, 1)[n % 3])
    s["dot"] = [s["at"], s["at"] ^ (1, 4, 2)[(n + 1) % 3], 0.0]
    touch(s, s["at"], kind, 1.25 + 0.4 * note_pitch)
    if s["paired"]:
        touch(s, s["at"] ^ 7, kind, 1.25 + 0.4 * note_pitch, 0.0)


def render(f, rgb):
    s, c, k = f.state, f.colour, f.knob
    h, xyz = s["hero"], s["xyz"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, f.dt / sc.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        s["touches"].clear()
        s["pressed"], s["dot"] = [], None
        s["giant"] = 99.0
    s["rest"] = max(s["rest"], sc.calm if sc.opened > 40 else 0.0)  # a real breakdown came first
    raging, calm = sc.storm > 0.5, float(np.clip((sc.calm - 2) / 4, 0, 1))
    pitch = 0.36 / k["ridges"]  # metres from ridge to ridge

    # --- the giant thumb: the drop
    s["giant"] += beats
    thumb = f.pad["thumb"].pressed
    if sc.drop or thumb:
        s["giant"], s["twin"] = 0.0, (sc.drops > 1 or s["rest"] > 10) and not thumb
        s["corner"] = (3, 1)[sc.drops % 2] if s["twin"] else 6
        s["touches"].clear()
        s["pressed"], s["dot"] = [], None
        s["paired"], s["rest"] = s["twin"], 0.0
    huge = s["giant"] < 8
    solid = raging and not huge and scene_of(s, sc) == 4

    # --- a touch for each bass note, at most two a beat
    s["gap"] += beats
    heard = h.note or ear.kick and s["gap"] > 1.9
    if heard and alive > 0.3 and s["giant"] > 7.5 and s["gap"] > (0.45 if raging else 1.9 if not calm else 7.8):
        s["gap"] = 0.0
        press(s, sc, h.pitch)
    # The drums stopped for a bar or two inside the chorus: both hands clap the glass as they return
    if ear.drive < 0.5:
        s["lull"] += beats
    elif ear.beat and ear.drive > 0.6:
        if 3 < s["lull"] < 20 and sc.drops and sc.since > 20:
            s["pressed"] = [[sc.scene % 6, 0.0, True], [(sc.scene + 3) % 6, 0.0, False]]
        s["lull"] = 0.0

    # --- the scanner
    s["read"] += beats * (0 if f.freeze else -1 if f.reverse else 1)
    s["flick"] *= np.exp(-beats / 0.5)
    if ear.snap and raging and s["flick"] < 0.4:
        s["slices"] += 1
        s["slice"], s["flick"] = (s["slices"] % 3, (-0.75, 0.4, 0.0, 0.8, -0.35)[s["slices"] % 5]), 1.0
    if raging:
        axis, where = s["slice"]
        gap = np.abs(xyz[:, axis] - where)
        rgb += (gap < 0.045)[:, None] * c["scan"] * (0.65 * s["flick"] * (not huge) * k["scanner"])
    elif calm:
        # The torch: old prints glow only inside its cone, which the voice opens
        a = s["read"] * TAU / 32
        beam = cone(turned(xyz, a, 1.9 + 0.45 * np.sin(a * 0.7), at=(0, 0.6, 0)), 0.75 + 0.3 * ear.voice)
        rgb += (inside(beam) * s["old"])[:, None] * c["wet"] * (0.95 * calm * alive * k["ink"])
        rgb += skin(beam, 0.05)[:, None] * c["scan"] * (0.8 * calm * alive * k["scanner"])
    else:
        sweep = s["read"] / 16 % 2
        tilt = 0.5 * np.sin(s["read"] / 21)
        gap = xyz[:, 1] + tilt * xyz[:, 0] - 1.75 * np.cos(np.pi * sweep)
        gap = np.abs(gap)
        rgb += (gap < 0.04)[:, None] * c["scan"] * (0.75 * alive * k["scanner"])
    rgb *= sc.light

    # --- prints, the hero: pressure fattens the ridges
    force = 0.35 * h.level + 0.25 * ear.thump
    for t in s["touches"]:
        t["age"] += beats
    s["touches"] = [t for t in s["touches"] if t["age"] < 5]
    for t in s["touches"]:
        age = t["age"]
        if t["slide"] is None:
            some, r, ridge = s["near"][t["site"]][t["kind"]]
        else:
            go = 1 - np.exp(-age / 1.0)
            a, b = s["sites"][t["site"]], s["sites"][t["slide"]]
            at = a + (b - a) * go
            some = np.flatnonzero(np.square(xyz - at).sum(axis=1) < 2.0)
            r, ridge = print_of(xyz[some], at, t["kind"])
        reach = t["size"] * (1 - np.exp(-(age + 0.12) / (0.28 if raging else 0.7)))
        # Warmth shrinks back to the fingertip with a hard side: orange or blue, never a mix
        core = reach * np.clip(2.4 - age, 0, 1) * t["heat"]
        dry = np.clip((5 - age) / 4, 0, 1) ** 1.3
        fat = 0.1 + 0.8 * force * np.exp(-age) - 0.6 * (1 - dry)
        wave = np.cos(TAU * ridge / pitch) + fat
        lit = np.clip(4 * wave, 0, 1) * (r < reach)
        rim = np.clip(1 - np.abs(r - reach) / 0.09, 0, 1) * np.exp(-age / 0.45)
        ink = (c["ink"] * 0.6 + c["wet"] * 0.4) * (k["ink"] * (0.35 + 0.65 * dry))
        tint = np.where((r < core)[:, None], c["hot"], ink)
        edge = c["rim"] if t["heat"] else c["scan"]
        rgb[some] = np.maximum(rgb[some], (lit[:, None] * tint + rim[:, None] * edge) * (alive * sc.hero_light))

    # --- two suspects: solid thumbs gripping opposite corners, sliding on behind the prints
    s["step"] += beats
    if s["step"] > (16 if not raging else 4.5) or s["step"] >= 4 and raging and ear.beat:
        s["steps"] += 1
        way = 2 if raging and s["steps"] % 4 == 0 else (1, 4)[s["steps"] % 2]  # up or down only at speed
        s["was"], s["grip"], s["step"] = s["grip"], s["grip"] ^ way, 0.0
    if sc.drops and not (huge or solid):
        go = min(1.0, s["step"] / (0.7 if raging else 8))
        go = go * go * (3 - 2 * go)
        grip = (1.3 + 0.1 * h.level) if raging else 1.32
        groove = s["step"] / 4 % 1 * 1.6 - 0.1  # one dark ridge runs from the corner to the oval's edge
        wet = np.zeros(len(xyz), bool)  # a fresh print keeps its dark gaps
        for t in s["touches"]:
            if t["slide"] is None and t["age"] < 4:
                some, r, _ = s["near"][t["site"]][t["kind"]]
                wet[some[r < t["size"] * min(1.0, (4 - t["age"]) / 1.5)]] = True
        for face, age, _ in s["pressed"]:  # a palm keeps its whole face to itself
            if age < 3.5:
                wet[s["palms"][face][0]] = True
        bright = (0.75 + 0.25 * h.level if raging else 0.7) * alive * sc.hero_light
        for side in (0, 1):
            tint = (c["hot"] if side == 0 else c["ink"] * 0.4 + c["wet"] * 0.6) if raging else c["wet"]
            flip = 7 if side else 0
            here = s["sites"][s["was"] ^ flip] * (1 - go) + s["sites"][s["grip"] ^ flip] * go
            key = (s["grip"], s["was"], go)
            if s["oval"][side][0] != key:  # wider than tall; only measured again while it slides
                q = (xyz - here) @ (frame_at(here) * np.array([[0.8], [1.2], [0.95]], np.float32)).T
                s["oval"][side] = (key, np.sqrt(np.square(q).sum(axis=1)))
            r = s["oval"][side][1]
            on = (r < grip) & (np.abs(r - groove) > 0.07) & ~wet & (rgb.max(axis=1) < 0.06)
            rgb[on] = tint * bright
            if go < 1:
                rgb[on & (r > grip - 0.07)] = c["scan"] * bright

    # --- the palm: one whole face, ridges wiped on from one side with a hard front
    for q in s["pressed"]:
        q[1] += beats
        face, age, hot = q
        if age > 5:
            continue
        i, across, ridge = s["palms"][face]
        front = 2.8 * (1 - np.exp(-(age + 0.1) / 0.3))
        cooled = across < 2.8 * np.clip(age - 1.5, 0, 1) if hot else np.ones(len(i), bool)
        lit = np.clip(4 * (np.cos(TAU * ridge / (1.25 * pitch)) + 0.15 + force * np.exp(-age) - 0.25 * age), 0, 1)
        rim = np.clip(1 - np.abs(across - front) / 0.1, 0, 1) * (age < 1.5)
        tint = np.where(cooled[:, None], c["ink"] * 0.6 + c["wet"] * 0.4, c["hot"])
        ink = (lit * (across < front))[:, None] * tint + rim[:, None] * c["rim"]
        rgb[i] = np.maximum(rgb[i], ink * (alive * sc.hero_light))

    # --- two solid fingertips: each note is a step, and they merge every fourth one
    s["turn"] += (s["goal"] - s["turn"]) * (1 - np.exp(-beats / 0.22))
    if solid:
        p = s["turn"] * TAU / 8
        flesh = []
        for way, tint in ((1, c["hot"]), (-1, c["wet"])):
            a = TAU / 8 + way * p
            d = ball(xyz - np.array([1.45 * np.cos(a), 1.2 * np.cos(p), 1.45 * np.sin(a)], np.float32), 1.05 + 0.3 * h.level)
            into = d < 0
            lit = np.clip(4 * (np.cos(TAU * d / pitch) + 0.1 + force), 0, 1) * into
            rgb[:] = np.maximum(rgb, (lit[:, None] * tint + skin(d, 0.07)[:, None] * c["rim"]) * (alive * sc.hero_light))
            flesh.append(into)
        rgb[flesh[0] & flesh[1]] = (0.75 * c["rim"] + 0.25) * (alive * sc.hero_light)

    # --- the dot that runs to where the next fingertip will land
    if s["dot"] and not huge:
        s["dot"][2] += beats / 1.9
        a, b, go = s["dot"]
        if go < 1.25:
            i, along = s["routes"][a, b]
            tail = (along < go) & (along > go - 0.24)
            head = np.abs(along - min(go, 1.0)) < 0.035
            rgb[i[tail]] = np.maximum(rgb[i[tail]], c["scan"] * (0.45 * alive * sc.hero_light))
            rgb[i[head]] = np.maximum(rgb[i[head]], alive * sc.hero_light)

    if huge:
        age = s["giant"]
        slam = max(0.0, 1 - age / 2)  # the flesh is pressed flat: fat ridges, a white-hot middle
        go = max(alive, 0.9 * (age < 2))
        # It's all there on the beat, then spreads. From beat four it lifts, middle first.
        reach = 2.9 + 1.8 * (1 - np.exp(-age / 1.5))
        if s["twin"]:
            reach = 2.35 + 0.18 * min(age, 5)
        hole = 5.2 * np.clip((age - 4) / 4, 0, 1) ** 1.3
        both = None
        for side, tint in ((s["corner"], c["hot"]), (s["corner"] ^ 7, c["wet"]))[:2 if s["twin"] else 1]:
            r, ridge = s["prints"][side][WHORL]
            on = (r < reach) & (r >= hole)
            # Ridges crawl outward, wider than any other touch
            wave = np.cos(TAU * (ridge / 0.46 - 0.25 * age))
            lit = np.clip(5 * (wave - 0.25 + 0.6 * force + 0.8 * slam), 0, 1) * on
            rim = np.clip(1 - np.abs(r - reach) / 0.14, 0, 1) + np.clip(1 - np.abs(r - hole) / 0.14, 0, 1) * (hole > 0)
            shade = np.where((r < 2.2 * slam)[:, None], c["rim"] if side == s["corner"] else c["scan"], tint)
            left = np.clip(4 * (wave - 0.6), 0, 1) * (r < hole) * (0.8 * np.clip((8 - age) / 2, 0, 1))
            picture = lit[:, None] * shade + np.minimum(rim, 1)[:, None] * c["rim"] + left[:, None] * c["ink"]
            np.maximum(rgb, picture * go, out=rgb)
            both = lit if both is None else both * lit
        if s["twin"]:
            rgb += both[:, None] * (0.9 * go)
    # --- the scan pad: everything dims and one thick bright sheet reads the glass, from the floor up
    if f.pad["scan"].active:
        go = s["sheet"] / 4 % 2
        gap = np.abs(xyz[:, 1] + 1.2 - 2.4 * (go if go < 1 else 2 - go))
        rgb *= 0.35
        rgb[gap < 0.17] = c["scan"]
        rgb[gap < 0.06] = 1.0
        s["sheet"] += beats
    else:
        s["sheet"] = 0.0
    np.clip(rgb, 0, 1, out=rgb)
