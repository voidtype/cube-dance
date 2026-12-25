"""An arcade claw machine that nearly lets you win, for Kumarion's Want It.

Wanting: one plush prize in a bottom corner swells pink with every syllable, and the chrome claw above it
comes down one notch per syllable. It closes, lifts, and the prize slips out. The cabinet is otherwise dark,
with a few marquee bulbs along the top.
Grabbing: when the bass plays, each growl throws a claw down the next post to snatch a prize. The pile is a
heap against one post, with a hard slope; the rest of the cabinet is black.
Tilt: somebody shakes the cabinet, and the whole heap slides from one post to the opposite one.
The big claw: the cube itself is the claw, two diagonal fingers at a time. Their tips snap shut along the floor
on each growl, then the other two take over.
Nearly: in the breakdown the cabinet is unplugged. The prize floats loose along the frame, leaping on with every
syllable, its reflection in the glass doing the same on the post across, and a chrome shell drifts after it, closes
round it and loses it again. The cabinet's own glass has come loose too: one thick violet pane leans right across the
cube from a top rail to the opposite floor, and each syllable shoves it round. When the wait gets long the pane narrows to a
line and the shell and reflection go out, until only the prize is left. When the song ends the shell has it at last, and it's gold.
The first drop throws the prizes: four fat plush balls burst chrome-white from two opposite corners, hop round the
cabinet in opposite directions, and turn chrome where two collide. Later a huge two-coloured capsule tumbles through
and cracks open on each growl. On the second drop the machine pays out: one giant gold jackpot ball with a mint skin
lands on one post and coins ring out from it. It bounces from post to post while capsules pour down the post across
from it, and at the very end there are two jackpots, going opposite ways.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, slab, turned

API = 1
SONG = {"title": "Want It", "artist": "Kumarion", "bpm": 159.96, "seconds": 215}
SWATCHES = {"candy": "#ff1f78", "peach": "#ff6a4a", "grape": "#8a22ff", "gold": "#ffb000", "chrome": "#e6f4ff",
            "cabinet": "#2a0a70", "mint": "#20ffb0"}
KNOBS = {"claw": Knob(1.0, 0.2, 1.4), "prizes": Knob(1.0, 0.2, 1.5)}
PADS = {"grab": Pad("fire", "chrome"), "payout": Pad("hold", "gold")}
POSTS = np.array([(1, -1), (1, 1), (-1, 1), (-1, -1)], float)  # in order round the cabinet
# The way the loose prize takes: down a post, along the floor, up the next, along the top
ROAM = np.array([(x * 1.2, y, z * 1.2) for i, (x, z) in enumerate(POSTS) for y in ((1.2, -1.2) if i % 2 == 0 else (-1.2, 1.2))])


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # Distance round the cabinet, 0 to 4, a whole number at each post
    side = np.where(np.abs(x) >= np.abs(z), np.where(x > 0, 0, 2), np.where(z > 0, 1, 3))
    along = np.choose(side, ((z + 1) / 2, (1 - x) / 2, (1 - z) / 2, (x + 1) / 2))
    # Fat plush balls, six to an edge, one filling each corner
    p = np.stack((x, y, z), 1)
    cell = np.rint((p + 1) * 2.5)
    centre = cell / 2.5 - 1
    ball = np.abs(p - centre)[np.arange(cube.n), np.abs(p).argmin(axis=1)] / 0.2
    ball[at.corner] *= 0.4
    code = (cell @ np.array([1, 7, 49])).astype(int)
    kind = cube.rng.permutation(np.arange(343) % 5)[code]
    mid = np.minimum(np.abs(x), np.abs(z))  # 0 in the middle of a rail, 1 at a post
    # Along a finger of the big claw: hub, knuckle, post, floor corner, tip
    finger = np.where(at.up > 0.93, 0.5 * mid, np.where(at.up < 0.07, 2.0 - 0.5 * mid, 0.5 + 1 - at.up))
    per = (side + along).astype(np.float32)
    gap = [np.hypot(x - a, z - b) / 2 for a, b in POSTS]
    by = [np.flatnonzero(q < 0.5) for q in gap]  # the lights a claw on each post can touch
    post = np.array([(x * a + z * b) for a, b in POSTS]).argmax(axis=0)
    xyz = np.stack((x, y, z), 1).astype(np.float32) * 1.3
    return {"xyz": xyz, "post": post, "pair": 0, "heap": np.array((0.7, 0.7)), "by": by, "by_gap": [q[i] for q, i in zip(gap, by)], "by_y": [at.up[i] for i in by], "hero": Hero("voice", 280, 800), "bass": Hero("bass"), "score": Score(), "at": at,
            "ball": ball, "kind": kind, "cy": (centre[:, 1] + 1) / 2,
            "cx": centre[:, 0], "cz": centre[:, 2], "seed": cube.rng.random(343)[code],
            "finger": finger, "bulb_no": np.rint(per * 2.5).astype(int),
            "bulb": np.square(np.clip(np.cos(2 * np.pi * per * 2.5), 0, 1)) * (at.up > 0.95), "chute": np.min(gap, axis=0) < 0.12, "lane": np.floor(side + along + 0.5) % 4,
            "claws": [], "next": 0, "paid": 0.0, "clock": 0.0, "low": 0.0, "snap": 0.0, "shut": 0.0, "level": 0.1, "jolt": 0.0,
            "want": 0, "lift": -1.0, "wish": 0.0, "wait": 9.0, "play": 0.0, "thump": 0.0,
            "deep": 0.0, "goal": 0.5, "prize": 0.5, "chase": 0.0, "crack": 0.0}


def _round(way):
    """A place on the cabinet's wall, 0 to 4 round it, a whole number at each post."""
    way = way % 4
    a, b = POSTS[int(way)], POSTS[(int(way) + 1) % 4]
    return a + (b - a) * (way % 1)


def _roam(way):
    """A place on the loose prize's way along the frame, in metres. Once round is 8."""
    way = way % 8
    a, b = ROAM[int(way)], ROAM[(int(way) + 1) % 8]
    return a + (b - a) * (way % 1)


def _plush(st, way, high, size):
    """Metres from every light to a ball on the wall, its underside `high` above the floor."""
    a, b = _round(way) * 1.3
    d = st["xyz"] - np.array((a, high + size * 0.6 - 1.3, b), np.float32)
    return np.sqrt(np.einsum("ij,ij->i", d, d)) - size


def _claw(rgb, s, post, high, shut, light, chrome, cable):
    """A chrome head on a cable, with prongs that show below it and out along the rails."""
    y, gap = s["by_y"][post], s["by_gap"][post]
    near = np.clip((0.13 - gap) * 30, 0, 1)
    head = np.clip((0.065 - np.abs(y - high)) * 40, 0, 1) * np.clip((0.2 - gap) * 20, 0, 1)
    wide = 0.05 + 0.33 * (1 - shut)
    prong = np.exp(-np.square((gap - wide) / 0.045)) * (np.abs(y - high + 0.05) < 0.10)
    grip = np.clip((0.022 - np.abs(y - high + 0.12 + 0.04 * (1 - shut))) * 70, 0, 1) * near
    rgb[s["by"][post]] += (chrome * ((1.3 * head + 1.2 * prong + grip) * light)[:, None]
                           + cable * (near * (y > high) * 0.35 * light)[:, None])


def _prize(rgb, s, post, high, size, tint):
    far = np.hypot(s["by_y"][post] - high, s["by_gap"][post]) / size
    rgb[s["by"][post]] += tint * np.clip(1.5 - 1.5 * far * far, 0, 1)[:, None]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g, bass = st["hero"], st["at"], st["bass"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    bass.hear(f.audio, ear, dt, s.span)
    beats = 0 if f.freeze else dt / s.span
    if f.discontinuity:
        st["claws"].clear()
        st.update(deep=0.0, crack=0.0, low=0.0, lift=-1.0, level=0.1, jolt=0.0, wait=9.0)
    st["clock"] += beats * (-1 if f.reverse else 1)
    clock, y = st["clock"], g.up
    alive = min(1.0, 5 * f.energy)
    fall = lambda name, to, up, down: st.__setitem__(
        name, st[name] + (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down))))
    fall("play", s.drive, 0.5, 2.0)
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.45)
    play, storm = st["play"], s.storm
    held, pressed = f.pad["payout"].held, f.pad["grab"].pressed
    st["paid"] = st["paid"] + beats if held else 0.0  # beats since the pay-out pad went down
    payout = s.drops >= 2 and storm > 0.3 or held
    act = int(s.scene) % 4 if s.drops else int(s.opened // 32) % 2  # the big claw waits for the drop
    act = ((3, 2, 1, 3) if payout else (0, 1, 2, 4 if s.drops else 0))[act]  # grab, tilt, big claw, pay-out, capsule
    act = 3 if held else act
    twins = payout and s.drops and int(s.scene) % 4 == 3
    st["wait"] += beats
    grab = play > 0.4 and st["wait"] > (0.9 if act in (2, 4) else 0.45) and (bass.note or ear.beat and st["wait"] > (0.9 if act == 2 else 1.8)) or pressed

    # --- the pile ---------------------------------------------------------------
    if s.drop:
        st["jolt"], st["shut"], st["claws"], st["play"], play = 1.0, 1.0, [], 1.0, 1.0
        st["wait"] = 0.0
    st["jolt"] *= np.exp(-beats / 2.4)
    heat = play
    fall("deep", float(s.calm > 6 and s.opened >= 24 and s.since > 20), 1.5, 0.3)
    deep = st["deep"]
    goal = 0.10 * (1 - deep) + (0.17 + 0.17 * storm) * play + (0.12 * min(1.0, s.since / 72) if payout else 0.0)
    if s.drops and act in (0, 3, 4):
        goal *= 1 - 0.6 * play  # the prizes are in the air
    fall("level", goal, 2.0, 3.0)
    # The heap leans on one post. It moves on every 16 beats, or slides over when the cabinet is shaken
    side = POSTS[ear.beats // 16 % 4] * (np.tanh(3 * np.sin(np.pi * clock / 4)) * 1.2 if act == 1 else 1.0)
    st["heap"] += (side - st["heap"]) * (1 - np.exp(-beats / 0.35))
    lean = (st["heap"][0] * st["cx"] + st["heap"][1] * st["cz"]) / 2  # 1 at its post, -1 across from it
    level = st["level"] * (1 + play * 1.45 * lean) - 0.12 * play * (1 - lean)
    there = np.clip((level - st["cy"]) * (9 + 20 * play), 0, 1)
    plump = 0.88 + 0.16 * bass.level * play
    plush = np.clip(1.25 - 1.7 * np.square(st["ball"] / plump), 0, 1)
    paint = np.stack((c["candy"], c["peach"], c["candy"], c["grape"], c["gold"] if payout else c["candy"]))
    if payout:
        paint[1], paint[3] = c["gold"], c["mint"] * 0.8
    glow = 0.24 * alive * (0.6 + 0.4 * np.sin(0.4 * clock + 6 * st["seed"])) * (1 - play)
    glow = glow + play * (0.34 + 0.42 * bass.level + 0.20 * st["thump"]) * (0.36 + 0.84 * storm)
    if act in (2, 4) or twins:  # those scenes have the cabinet to themselves
        glow = glow * 0.0
    glow = glow * (1 - deep)
    rgb += paint[st["kind"]] * (there * plush * glow * k["prizes"])[:, None]
    rgb += c["cabinet"] * ((y > 0.93) * 0.20 * alive * (1 - deep) * (0.5 + 0.5 * play))[:, None]

    # --- the marquee: a few fat bulbs, swapping over on the beat ----------------
    odd = (st["bulb_no"] + int(clock // (2 if play > 0.4 else 4))) % 2
    rgb += c["gold"] * (st["bulb"] * odd * alive * (0.22 + 0.25 * st["thump"] * play) * (act not in (2, 4)) * (1 - deep))[:, None]

    # --- the first drop: prizes in the air, chrome where two collide -------------
    air = play * (0.8 + 0.2 * st["thump"]) * k["prizes"]
    if s.drops and act == 0 and air > 0.05:
        tints, many = (c["candy"], c["grape"], c["peach"], c["candy"]), 0.0
        for i, way in enumerate((0.31, -0.24, 0.17, -0.38)):
            hop = abs(np.sin(np.pi * (s.since / (2 + i % 2) + 0.5 * (i % 2) + 0.06 * (i // 2))))
            solid = inside(_plush(st, 2 * (i // 2) + way * s.since, (1.75 - 0.2 * i) * hop, 0.56 + 0.14 * bass.level + 0.55 * st["jolt"] ** 2), 0.015)
            rgb *= (1 - solid)[:, None]
            rgb += (c["chrome"] if s.since < 0.5 else tints[i]) * (solid * air)[:, None]
            many = many + solid
        rgb += c["chrome"] * (np.clip(many - 1, 0, 1) * air * (1 - st["jolt"]))[:, None]

    # --- paying out: the jackpot bounces from post to post, capsules pour across from it
    if held:
        air = k["prizes"]
    if payout and act == 3 and air > 0.05:
        hops = 1 + (s.since if s.since < 900 else clock % 512) / 2
        way = hops // 1 + np.clip((hops % 1) * 1.6 - 0.3, 0, 1)  # it squats on a post, then leaps
        d = _plush(st, way, 1.5 * np.sin(np.pi * np.clip((hops % 1) * 1.25 - 0.125, 0, 1)), 0.78 + 0.2 * bass.level + 0.65 * st["jolt"] ** 2)
        rgb *= (d > 0.06)[:, None]
        since = st["paid"] % 6 if held else s.since
        if since < 6:  # it lands, and the coins ring out from it with black between them
            ring = (d - 1.1 * since) / 0.8
            coin = (d > 0.12) * (np.abs(ring % 1.0 - 0.5) < 0.24) * (ring < 1) * (d > 0.9 * since - 1.2)
            two = (np.floor(ring) % 2)[:, None]
            rgb += (c["gold"] * two + c["mint"] * (1 - two)) * (coin * air * min(1.0, (6 - since) / 2))[:, None]
        rgb += c["gold"] * (1, 0.75, 0) * (inside(d + 0.1, 0.015) * air)[:, None] + c["mint"] * (skin(d, 0.09) * air)[:, None]
        if twins:  # the other jackpot goes round the other way, mint with a gold skin, chrome where they meet
            back = 1 - way
            e = _plush(st, back, 1.5 * np.sin(np.pi * np.clip(((hops + 0.5) % 1) * 1.25 - 0.125, 0, 1)), 0.86 + 0.2 * bass.level)
            both = (inside(e, 0.015) * inside(d, 0.015))[:, None]
            rgb *= 1 - inside(e, 0.015)[:, None] * (1 - inside(d, 0.015))[:, None]
            rgb += (c["mint"] * inside(e + 0.1, 0.015)[:, None] + c["gold"] * skin(e, 0.09)[:, None]) * (1 - both) * air
            rgb += c["chrome"] * both * air
        run = (y + 0.5 * clock) * 3
        egg = (np.abs(run % 1.0 - 0.5) < 0.3) * st["chute"] * (st["post"] == int(hops + 2) % 4)
        two = (np.floor(run) % 2)[:, None]
        rgb += (c["gold"] * two + c["mint"] * (1 - two)) * (egg * (d > 0.1) * (not twins) * (s.since > 4) * 0.8 * air)[:, None]

    # --- the capsule: a huge two-coloured ball tumbling off centre, cracked open by each growl
    if act == 4 and air > 0.05:
        if grab:
            st["crack"], st["wait"] = 1.0, 0.0
        st["crack"] *= np.exp(-beats / 0.9)
        way = np.pi * clock / 8
        p = turned(st["xyz"], 1.7 * way, 0.9 * way, 0.0, (0.6 * np.cos(way), 0.4 * np.sin(0.5 * way), 0.6 * np.sin(way)))
        half = np.where(p[:, 1] > 0, 1.0, -1.0).astype(np.float32)
        gape = 0.10 + 0.55 * st["crack"]
        p[:, 1] -= half * gape  # the two halves pull apart
        lid = inside(ball(p, 1.77 + 0.1 * bass.level), 0.015) * (p[:, 1] * half > 0)
        rim = lid * (p[:, 1] * half < 0.14)
        rgb += (np.where(half[:, None] > 0, c["candy"], c["grape"]) * ((lid - rim) * (0.5 + 0.5 * bass.level) * air)[:, None]
                + c["chrome"] * (rim * air)[:, None])
        grab = False

    # --- the cube is the claw ---------------------------------------------------
    if act == 2 and play > 0.05:
        play = max(play, 0.8 * (storm > 0.25))  # the fingers hold still through a gap in the beat
        if grab:
            st["shut"], st["wait"], st["pair"] = 1.0, 0.0, 1 - st["pair"]
        st["shut"] *= np.exp(-beats / (2.4 if bass.on else 1.3))
        reach = 0.75 + 1.25 * st["shut"] ** 0.7
        gone = reach - st["finger"]
        arm = np.clip(gone * 30, 0, 1) * np.clip((1.05 - gone) * 30, 0, 1) * (st["post"] % 2 == st["pair"])  # only the fingertips glow
        tip = arm * (gone < 0.22)
        rgb *= (1 - 0.6 * arm * play)[:, None]
        rgb += c["chrome"] * ((0.10 * st["shut"] * arm + 1.1 * tip) * play * k["claw"])[:, None]
        rgb += (c["gold"] if payout else c["candy"]) * (arm * (1 - tip) * (0.40 + 0.55 * st["shut"]) * play)[:, None]
        grab = False
    rgb *= (1 - 0.45 * h.shine * (1 - play)) * s.light

    play = heat

    # --- wanting: the claw comes down a notch for each syllable ---------------------
    calm = (1 - play) * alive * s.hero_light
    if play < 0.5:
        if st["lift"] < 0:
            st["low"] = min(1.0, st["low"] + 0.02 * beats + (0.13 if h.note else 0.0))
            if st["low"] >= 1.0:
                st["lift"] = 0.0
        else:
            st["lift"] += beats
            if st["lift"] > 8:  # lost it. On to the next one
                st["lift"], st["low"], st["want"] = -1.0, 0.0, (st["want"] + 1) % 4
    fall("snap", st["low"], 0.25, 0.8)
    loose = calm * deep
    if loose > 0.02:  # unplugged: the prize is loose, and the chrome shell nearly has it
        won = s.drops >= 2 or f.pad["payout"].held
        st["goal"] += (0.42 if h.note else 0.0) + 0.03 * beats
        fall("prize", st["goal"], 0.22, 0.22)
        fall("chase", st["prize"], 0.3 if won else 1.8, 0.3)
        few = np.clip((s.calm - 86) / 8, 0, 1) if s.drops == 0 else 0.0  # the long wait before the prizes fly: down to one
        # The cabinet's glass, corner to corner through the dark. Its slope never lets it lie along a post
        pane = slab(turned(st["xyz"], 0.35 * st["prize"], 0.82, 0.0), 0.17 if s.drops else 0.25 - 0.19 * few)
        glass = pane < 0
        rgb += c["grape"] * (inside(pane, 0.015) * (0.9 - 0.2 * few) * s.light * loose)[:, None]
        near, far = _roam(st["prize"]).astype(np.float32), _roam(st["chase"]).astype(np.float32)
        d, e = 9.0, 9.0
        for flip in (np.float32((1, 1, 1)), np.float32((-1, 1, -1)))[:1 if few >= 1 else 2]:  # and its reflection, on the post across
            d = np.minimum(d, ball(st["xyz"] - near * flip, (0.46 + 0.22 * h.level) * (1 - few * (flip[0] < 0))))
            e = np.minimum(e, ball(st["xyz"] - far * flip, 0.90))
        plush, shell = inside(d, 0.015), (np.abs(e) < 0.08 * (1 - few)) * 1.0
        rgb *= (1 - loose * np.maximum(plush, shell))[:, None]
        tint = c["gold"] if won else c["candy"]
        rgb += tint * (plush * (0.75 + 0.25 * h.level) * loose * (1 - shell))[:, None]
        rgb += c["chrome"] * (np.maximum(shell * (0.6 + 0.4 * h.shine), plush * glass) * loose * k["claw"])[:, None]
    calm *= 1 - deep
    if calm > 0.02:
        up, post = st["lift"], st["want"]
        high, shut, prize = 0.90 - 0.72 * st["snap"], 0.0, 0.06
        if up >= 0:
            shut = min(1.0, up)
            rise = np.clip((up - 1) / 4, 0, 1)
            high = 0.18 + 0.72 * rise
            slip = max(0.0, up - 3.6)
            prize = max(0.06, 0.06 + 0.72 * min(rise, 0.65) - 0.6 * slip * slip)
            shut *= 1 - min(1.0, 2 * slip)
        wish = 0.35 + 0.65 * h.level
        _prize(rgb, st, post, prize, 0.13 + 0.24 * h.level, (c["candy"] + 0.18 * h.level) * (wish * calm))
        _claw(rgb, st, post, high, shut, calm * (0.55 + 0.45 * h.shine) * k["claw"], c["chrome"], c["grape"])

    # --- grabbing: every growl sends a claw down the next post ----------------------
    if grab:
        st["next"] = (st["next"] + 1) % 4
        st["wait"] = 0.0
        pair = [st["next"], (st["next"] + 2) % 4] if payout else [st["next"]]
        st["claws"] = [one for one in st["claws"] if one[0] not in pair] + [[p, 0.0, pressed] for p in pair]
    for one in st["claws"]:
        one[1] += beats
        post, age, mine = one  # one thrown by the pad is always at full light
        down = min(1.0, (age / 0.3) ** 2)
        rise = np.clip((age - 0.7) / 1.5, 0, 1)
        high = 0.92 - 0.74 * down + 0.74 * rise
        shut = np.clip((age - 0.3) * 6, 0, 1)
        fade = np.clip((3.2 - age) * 1.2, 0, 1) * (1.0 if mine else s.hero_light * max(play, 0.3) * (0.35 if act == 2 or payout else 1))
        on = st["by"][post]
        rgb[on] *= (1 - 0.75 * fade * (st["by_gap"][post] < 0.13) * (st["by_y"][post] > 0.12))[:, None]
        _claw(rgb, st, post, high, shut, fade * k["claw"] * (1.0 if age < 1.2 else 0.6), c["chrome"], c["grape"])
        if age > 0.35:  # it only holds on when the machine is paying out
            slip = 0.0 if payout else max(0.0, age - 1.5)
            _prize(rgb, st, post, max(0.04, high - 0.14 - 0.9 * slip * slip), 0.15,
                   (c["gold"] if payout else c["candy"]) * (1.1 * fade))
    st["claws"] = [one for one in st["claws"] if one[1] < 3.2]
    f.light("grab", c["chrome"], 0.3 + 0.7 * st["thump"])
