"""A jealous nightclub mirror. A pane of glass cuts the cube in half. One half, in lipstick red, strikes a
new pose on every stab of the riff, like someone vogueing at the glass. The other half is the reflection.

1. The late reflection. At first the red half dances alone and the rest is black. Then a silver reflection
   wakes and copies each pose, one beat late.
2. The lie. It starts to get poses wrong on purpose: upside down, or back to front. Every lie is envy green.
3. Breath on the glass. In a breakdown the poses melt into one ball of light looking at itself. The voice
   fogs one corner of the pane, then the next, and the reflection wanders off when it should be looking
   back. A build turns them faster and presses them to the glass, green where they touch.
4. The break. Out of the dark, one half of the cube bursts into big hard shards and the other half breaks a
   beat late. Every drop breaks its own way: shards; two fat sheets crossing, white where they meet; a glass
   ceiling that falls out through the floor; a hall of mirrors, one bare square, then its
   reflection, then slices shrinking away into the pane.
   Then someone stands at the glass, one whole post, and swaps sides every bar; the reflection swaps a beat late.
   Two tilted panes swing on the same hinge, a click a beat, the reflection a click behind: they burn
   green only where they cut through each other. Red dots wander the frame and each has a silver twin on the
   wrong side of the glass, a beat late. Each scene hangs the glass another way.
   From the second drop the mirror has stepped through: green leads and the red half has to follow. By the
   fifth it isn't late any more: both strike together, and nobody can say which one is the reflection.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, inside

API = 1
SONG = {"title": "You Gonna Want Me (Tocadisco Remix)", "artist": "Tiga", "bpm": 126.98, "seconds": 370}
SWATCHES = {"lips": "#ff0630", "skin": "#ffd9c0", "silver": "#5c8cff", "envy": "#5cff08", "glass": "#e8f4ff"}
KNOBS = {"jealousy": Knob(1.0, 0, 1.5), "shards": Knob(1.0, 0, 1.5)}
PADS = {"shatter": Pad("fire", "glass"), "lie": Pad("hold", "envy")}


def _poses(u, v, w):
    """Eight poses for one half of the cube, drawn on both. An arm reaches for the glass, a spine stands
    on the far side and a hip runs across it."""
    far = np.abs(u) > 0.74
    arm = lambda a, b: (v * a > 0.7) & (w * b > 0.7)
    spine = lambda b: far & (w * b > 0.7)
    hip = lambda a: far & (v * a > 0.7)
    return np.stack([
        arm(1, 1) | arm(-1, 1) | spine(1),
        arm(1, -1) | spine(-1),
        arm(1, 1) | arm(1, -1) | hip(1),
        spine(1) | hip(-1) | arm(-1, -1),
        arm(1, -1) | arm(-1, -1) | spine(-1),
        arm(1, 1) | hip(1) | spine(-1),
        spine(1) | spine(-1) | hip(1),
        arm(1, 1) | arm(-1, -1),
    ]).astype(np.float32)


def _shards(cube, count=20):
    """Break the cube into big pieces: which piece each light is in, metres to its crack, piece centres."""
    xyz = cube.xyz.astype(np.float32)
    seeds = [xyz[int(cube.rng.integers(cube.n))]]
    gaps = [np.linalg.norm(xyz - seeds[0], axis=1)]
    for _ in range(count - 1):  # each new piece as far as it can be from the others
        seeds.append(xyz[int(np.min(gaps, axis=0).argmax())])
        gaps.append(np.linalg.norm(xyz - seeds[-1], axis=1))
    order = np.sort(np.array(gaps), axis=0)
    return np.array(gaps).argmin(axis=0), order[1] - order[0], np.array(seeds)


def _flare(c, age):
    return c["glass"] * 0.75 * np.exp(-max(0.0, age) / 0.3)


def setup(cube):
    at = Place(cube)
    ways = ((at.x, at.y, at.z), (at.z, at.y, at.x), (at.y, at.x, at.z))  # three ways to hang the glass
    piece, crack, seeds = _shards(cube)
    corner = np.linalg.norm(seeds - np.array([-1.3, 1.3, 1.3]), axis=1)
    rank = lambda q: np.argsort(np.argsort(q)) / (len(q) - 1.0)
    return {"piece": piece, "crack": crack, "burst": rank(corner), "fall": rank(-seeds[:, 1]),
            "kind": 0, "look": 0.0, "struck": 0.0, "hero": Hero("stab", 300, 1100), "score": Score(), "at": at, "ways": ways,
            # poses[way][upside down + 2 * back to front][pose]
            "poses": [[_poses(u, v * a, w * b) for b in (1, -1) for a in (1, -1)] for u, v, w in ways],
            "dots": Walkers(cube, 3), "trail": [], "swing": [0.0, 0.0], "click": 0,
            "xyz": cube.xyz.astype(np.float32), "far": np.square(cube.xyz).sum(axis=1).astype(np.float32),
            "acts": [], "step": 0, "clock": 0.0, "kicks": [], "break": 9.0,
            "fog": 0.0, "float": 0.0}


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["acts"].clear(), st["kicks"].clear(), st["trail"].clear()
        st["break"] = 9.0
    st["clock"] += beats
    now, alive = st["clock"], min(1.0, 3 * f.energy)
    storm, through = s.storm, s.drops >= 2  # through: the mirror has stepped out and leads
    act = 3 if s.drops else min(2, s.opened // 24)
    lag = 1.0 if s.drops < 5 else 0.0  # in the end the reflection isn't late any more
    way = ((s.scene + s.drops - 1) % 3) if s.drops and storm > 0.3 else 0
    u, v, w = st["ways"][way]
    deep = np.abs(u)  # 0 at the glass, 1 at the far side
    red = u < 0
    first = ~red if through else red
    if s.drop or f.pad["shatter"].pressed:
        st["break"] = 0.0
        st["kind"] = (s.drops - 1) % 4 if s.drop else 0
        if st["kind"] == 1:  # start at the angle where the sheets cut the most of the frame
            st["click"], st["swing"] = 2 - int(ear.beat), [np.pi / 4, np.pi / 8]
    else:
        st["break"] += beats
    b, kind = st["break"], st["kind"]
    st["float"] += (np.clip(1 - s.drive * 1.6, 0, 1) - st["float"]) * (1 - np.exp(-beats / 2))
    floating = st["float"]
    press = float(np.clip((24 - s.togo) / 24, 0, 1)) * floating  # the build pushes both sides to the glass
    lead, copy = (c["envy"], c["lips"]) if through else (c["lips"], c["silver"])

    # --- the beat: a far wall answers its reflection, and a knock runs at the glass -------------------
    if ear.beat and s.drive > 0.4:
        st["kicks"] = st["kicks"][-3:] + [[now, ear.beats % 2]]
    wall = deep > 0.93
    for born, odd in st["kicks"]:
        age = now - born
        side = red ^ bool(odd)
        if act == 0 and odd:
            continue
        tone = c["lips"] if not odd else (c["envy"] if through else c["silver"])
        hit = 1.15 * np.exp(-age / 0.18) - 0.15
        if hit > 0:
            rgb += tone * (wall * side * hit * s.drive * 0.20 * (1 - min(1.0, storm * 2)))[:, None]
        if age < 1.1:  # the knock: from the far side to the glass in a beat
            head = 1 - age
            run = (np.abs(deep - head) < 0.08) * (deep < 0.72) * side
            rgb += tone * (run * s.drive * 0.8 * (1 - min(1.0, storm * 2)))[:, None]
    # The pane itself, a cold ring of glints where it cuts the frame
    pane = deep < 0.05
    rgb += c["glass"] * (pane * alive * (0.15 + 0.5 * ear.thump * s.drive) * (act > 0))[:, None]

    # --- two panes on one hinge, and the dots with their late twins --------------------------------
    if ear.beat:
        st["click"] += 1
    ease = 1 - np.exp(-beats / 0.1)
    for i in (0, 1):  # the second is always a click behind
        st["swing"][i] += ((st["click"] - i) * np.pi / 8 - st["swing"][i]) * ease
    st["dots"].move(beats * (0.25 + 0.35 * h.level))
    st["trail"].append((now, st["dots"].at.astype(np.float32)))
    while len(st["trail"]) > 2 and st["trail"][1][0] < now - 1:
        del st["trail"][0]
    amount = storm * f.knob["shards"] * float(np.clip((b - 2) * 2, 0, 1))

    def sheets(half):
        for i, way_round in ((0, 1), (1, -1)):
            a = st["swing"][i]
            yield inside(np.abs(way_round * u * np.cos(a) + v * np.sin(a) + 0.35 * w) - half)

    hall = s.drops and kind == 3 and s.scene == 0
    # After the break someone stands at the glass, one whole post, and changes sides every bar. The reflection
    # stands opposite and changes a beat late.
    stand = min(1.0, storm) * float(np.clip((b - 2) * 2, 0, 1)) * (0.65 + 0.2 * ear.thump)
    if s.drops and stand > 0.02 and not hall and not (kind == 1 and b < 3):
        for side, late, tone in ((first, 0.0, lead), (~first, lag, copy)):
            place = 1 if int((now - late) // 4) % 2 else -1
            rgb += tone * (side * (deep > 0.74) * (w * place > 0.74) * stand)[:, None]
    if s.drops and amount > 0.03 and not hall and not (kind == 1 and b < 3):
        panes = list(sheets(0.08))
        both = panes[0] * panes[1]
        power = amount * (0.3 + 0.3 * ear.thump)
        rgb += (lead * (panes[0] - both)[:, None] + copy * (panes[1] - both)[:, None]) * power
        rgb += (c["glass"] if through else c["envy"]) * (both * amount)[:, None]
    if s.drops and amount > 0.03:
        shown = amount
        axis = (0, 2, 1)[way]
        for there, tone, flip in ((st["trail"][-1][1], lead, 1), (st["trail"][0 if lag else -1][1], copy, -1)):
            spots = there.copy()
            spots[:, axis] *= flip
            gap = st["far"][:, None] - 2 * st["xyz"] @ spots.T + np.square(spots).sum(axis=1)
            rgb[gap.min(axis=1) < 0.02] += tone * shown

    # --- breath on the glass ---------------------------------------------------------------------------
    st["fog"] += (h.level * floating - st["fog"]) * (1 - np.exp(-beats / 0.8))
    if floating > 0.02:
        reach = 0.06 + 0.45 * st["fog"] * (1 - press)
        fog = inside(deep - reach) * ((v > 0) + 2 * ((v > 0) ^ (w > 0)) == int(now / 4) % 4)  # one corner of the pane, then the next
        rgb += c["glass"] * (fog * floating * alive * (0.12 + 0.38 * st["fog"]))[:, None]
        # Someone looks at themselves: a ball of light goes round the red side, and one in the mirror
        st["look"] += beats * 2 * np.pi / 16 * (1 + 3 * press)
        stray = 2.2 * np.clip(np.sin(now * 2 * np.pi / 32), 0, 1) * (1 - press) * f.knob["jealousy"]
        balls = []
        for lean, late, off in ((-1 if first is red else 1, 0.0, 0.0), (1 if first is red else -1, 1.0, stray)):
            a = st["look"] - late * (1 - press) * 2 * np.pi / 16 + off
            y, z = np.clip(1.4 * np.sin(a), -1, 1), np.clip(1.4 * np.cos(a), -1, 1)
            gap = np.square(u - lean * (0.9 - 0.7 * press)) + np.square(v - y) + np.square(w - z)
            balls.append(inside(np.sqrt(gap) - 0.42 - 0.10 * h.level, 0.03))
        touch = balls[0] * balls[1]
        soft = floating * alive * 0.8
        wrong = min(1.0, stray) * (not through)
        rgb += (lead * (balls[0] - touch)[:, None] + (copy + (c["envy"] - copy) * wrong) * (balls[1] - touch)[:, None]) * soft
        rgb += (c["glass"] if through else c["envy"]) * (touch * soft)[:, None]

    # --- the break ---------------------------------------------------------------------------------------
    if b < 3:
        rgb *= float(np.clip(b - 2, 0, 1))  # nothing else until the pieces have gone
        if kind == 1:  # two fat sheets slam across each other and thin into the swinging panes
            one, two = sheets(0.08 + 0.50 * (1 - b / 3) ** 1.5)
            two = two * (b > 1)
            both = one * two
            rgb += (lead + _flare(c, b)) * (one - both)[:, None] + (copy + _flare(c, b - 1) * 0.5) * (two - both)[:, None]
            rgb += c["glass"] * both[:, None]
        elif kind != 3:
            piece = st["piece"]
            goes = 0.75 + 1.0 * st["fall" if kind == 2 else "burst"][piece]  # when each piece drops out of the frame
            solid = inside(0.05 + 0.10 * b - st["crack"], 0.015)
            for side, late, tone in ((first, 0.0, lead), (~first, 1.0, copy)):
                if not lag:  # together, every other piece
                    side = piece % 2 == int(late)
                if b >= late:
                    white = (piece % 5 == 0)[:, None] * c["glass"] * 0.5
                    lit = solid * side * (b < goes + 0.9 * late)
                    rgb += (tone + _flare(c, b - late) * (1 - 0.5 * late) + white) * lit[:, None]
    if hall and storm > 0.03:  # reflections of reflections, shrinking into the glass, a step a beat
        lean = u + 0.42 * v + 0.28 * w
        depth = np.log(np.maximum(np.abs(lean), 0.05) / 1.7) / np.log(0.42)
        step = depth - st["swing"][0] * 4 / np.pi  # half a slice a click
        shut = 0.42 + 0.41 * np.exp(-b / 0.8)
        slices = ((step % 1) < shut) * (np.abs(lean) > 0.3)  # big slices only, the tiny ones read as scraps
        near = (lean > 0) == through
        if b < 2:  # it opens on one bare square, the frame of the first mirror, then its reflection
            slices = slices * (deep < 0.72) + (deep > 0.88) * (near ^ (b >= 1))
        there = slices * (near if b < 1 else ~near + near * (deep < 0.72) if b < 2 else 1.0) * storm
        there = there * (1.0 if b < 3 else 0.4 + 0.6 * f.knob["shards"])  # the knob never blanks the drop
        tone = np.where(near[:, None], lead + _flare(c, b * 0.6), copy + _flare(c, b - 1) * 0.5)
        rgb += tone * (there * (1.0 if b < 2 else 0.75 + 0.25 * ear.thump))[:, None]

    # The rest dims for the hero, except the break and the hall
    hero = h.shine * (1 - 0.7 * floating) * float(np.clip(b - 2, 0, 1)) * (0.4 if hall else 1.0)
    rgb *= (1 - 0.45 * hero) * s.light

    # --- the poses ---------------------------------------------------------------------------------------
    acts = st["acts"]
    if not h.on and acts and acts[-1]["end"] is None:
        acts[-1]["end"] = now
    # A long note holds no pose for ever: a new one when it bends, or on the beat (one in four when calm)
    held = h.on and acts and now - acts[-1]["born"] > 0.8 and (
        abs(h.pitch - st["struck"]) > 0.15 and floating < 0.5 or ear.beat and (floating < 0.5 or ear.beats % 4 == 0))
    if (h.note or held) and (not acts or now - acts[-1]["born"] > 0.2):
        if acts and acts[-1]["end"] is None:
            acts[-1]["end"] = now
        st["step"] += 1
        st["struck"] = h.pitch
        n = st["step"]
        # It behaves, then slips once in four, then every other time
        every = 99 if act < 2 else 4 if act == 2 or storm < 0.3 else 2
        lie = f.pad["lie"].held or f.knob["jealousy"] > 0 and n % every == 0
        up = int(h.pitch < 0.35)  # low stabs pose upside down
        acts.append({"born": now, "end": None, "pose": (n * 3) % 8, "flip": up, "way": way,
                     "lie": (up ^ 1) + 2 * (n // every % 2) if lie else -1})
        del acts[:-12]
    calm = 1 - 0.6 * min(1.0, storm)  # keep the colours pure once it's loud
    dim = alive * s.hero_light * (1 - 0.6 * floating) * float(np.clip((b - 2.25) * 4, 0, 1))
    for i, one in enumerate(acts):
        end = one["end"] if one["end"] is not None else now
        end = min(end, one["born"] + 0.6)
        for late in (0, 1):
            t = now - late * lag - one["born"]
            if t < 0 or late and act == 0:
                continue
            after = now - late * lag - end
            if i + 1 < len(acts):
                after = max(after, 3 * (now - late * lag - acts[i + 1]["born"]))  # a new pose replaces the old
            glow = 1.15 * np.exp(-max(0.0, after) / 0.09) - 0.15
            if glow <= 0:
                continue
            lying = late and one["lie"] >= 0
            mask = st["poses"][one["way"]][one["lie"] if lying else one["flip"]][one["pose"]]
            tone = copy if late else lead
            if lying and not through:
                tone = c["envy"]
            snap = np.exp(-t / 0.18)
            tone = tone * (0.95 - 0.1 * late) + (c["skin"] if not late else c["glass"]) * ((0.25 if late else 0.6) * calm * snap)
            half = st["ways"][one["way"]][0] < 0
            half = half ^ (through ^ bool(late))
            rgb += tone * (mask * half * glow * dim)[:, None]
    if f.pad["lie"].held:  # the reflection turns its back and strikes its own pose, upside down, in any section
        wrong_side = ~first
        rgb[wrong_side] *= 0.15
        mask = st["poses"][way][3][int(now / 2) % 8]
        rgb += c["envy"] * (mask * wrong_side)[:, None]
    f.light("lie", c["envy"], 0.2 + 0.8 * storm)
    f.light("shatter", c["glass"], 0.2 + 0.8 * press)
