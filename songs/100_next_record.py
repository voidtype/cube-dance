"""The cube is a jukebox, and somebody has just pushed a button.

Intro: a rack of record spines along the floor, almost dark. The selector arm steps along it a beat at a
time, one stop, a think, another stop, and the spine it stops at glows. When the drop is near the chosen
record comes out standing on its edge while the rest of the rack goes out, rises, and tips over flat. Black. The drop: the lid blazes, the
record falls to the platter in one beat pulling its colour down the posts, lands white, and the machine's
two bubble arches light from the feet up. Every eight bars there's a dark beat, then a white sleeve slides
across the cube and leaves the next record behind it, with its own label colours and its own way of playing.
Side A: on the platter, warped, stacked one by one, scratched on its edge. Side B: a big-holed single
tumbling through the frame, a stuck groove, a crate being flicked through, a warped disc cut by a ball. The growling bass is the needle: every note
throws a hard groove ring out of the corner where the needle sits, and jogs the record.
Breakdown: the run-out groove, one dot going round and round over a thin sleeping disc, each post lit whole as it passes. Then the second
turntable wakes: a mint dot going the other way round the floor, twice as fast.
Second drop: both turntables. Two half records, one at the lid and one on the floor, fly through each other
and land in each other's places. Then every record has a twin in the other colours, white where they cross,
and side B comes first.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, donut, inside, slab, turned

API = 1
SONG = {"title": "Next Record", "artist": "Waeys", "bpm": 175, "seconds": 296}
SWATCHES = {"ruby": "#ff0a32", "amber": "#ff9a00", "mint": "#00e0a8", "violet": "#6a1cff",
            "needle": "#fff0d2"}
KNOBS = {"needle": Knob(1.0, 0, 1.4), "record": Knob(0.9, 0.2, 1.2)}
PADS = {"next": Pad("fire", "amber"), "scratch": Pad("hold", "mint")}
LABELS = (("ruby", "amber"), ("mint", "violet"), ("amber", "violet"), ("ruby", "mint"))
ORDER = ((0, 1, 2, 3, 4, 5, 6, 7), (4, 1, 6, 0, 7, 3, 5, 2))  # which way of playing, scene by scene
SPINES = 9  # records along each side of the rack
TAU = 2 * np.pi


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T
    big = np.maximum(np.abs(x), np.abs(z)) + 1e-6
    # Once round the square, 0 to 4, whole numbers in the corners
    side = np.where(z >= np.abs(x), 0, np.where(x >= np.abs(z), 1, np.where(-z >= np.abs(x), 2, 3)))
    along = np.choose(side, [x, -z, -x, z]) / big
    lap = (side + 0.5 + 0.5 * along).astype(np.float32)
    # Up an arch from its feet: 0 to 1 is the post, 1 to 1.5 the lid as far as the middle
    arch = np.where(at.post | (np.abs(x) > 1.05), (y + 1.3) / 2.6, 1.5 - np.abs(x) / 2.6)
    frame = (np.abs(z) > 1.0) & ((np.abs(x) > 1.0) | (y > 1.0))
    return {"hero": Hero("bass", 70, 260), "score": Score(), "at": at, "lap": lap, "arch": arch,
            "is_arch": frame, "floor": y < -1.0, "lid": y > 1.0, "angle": at.around,
            "gap": [np.linalg.norm(cube.xyz - c, axis=1).astype(np.float32) for c in cube.corner_xyz],
            "beats": 0.0, "spin": 0.0, "jog": 0.0, "thump": 0.0, "rings": [], "on": 0.0, "sides": 0, "rested": False, "skip": 0, "count": 0,
            "from": 0, "scene": 0, "turn": 99.0}


def record(s, xyz, kind, beats, spin, jog, thump, other):
    """How this record is playing: a mask of the lights it cuts, and which half of the label each is on."""
    if kind == 0:    # flat on the platter, or hung under the lid for the second deck
        mask = s["lid" if other else "floor"].astype(np.float32)
        part = (s["lap"] / 4 + (spin if not other else -spin) + jog) * 4 % 1
        return mask * (part < 0.62), (s["lap"] / 4 + spin) % 1 < 0.5
    if kind == 1:    # warped: a tilted sheet that rolls round like a dropped coin
        p = turned(xyz, TAU * spin * (-1 if other else 1), 0.55 + 0.25 * jog)
        return inside(slab(p, 0.19 + 0.10 * thump)), p[:, 0] > 0
    if kind == 2:    # stacked: one falls every beat, four to the pile, then the pile is cleared
        bar, y, mask = beats % 8, xyz[:, 1], np.zeros(len(xyz), np.float32)
        which = np.zeros(len(xyz), bool)
        for i in range(4):
            fell = bar - 1.5 * i
            if fell < 0:
                continue
            high = -1.15 + 0.62 * i
            high += (1.3 - high) * max(0.0, 1 - fell * 1.6) ** 2 - 3.2 * max(0.0, bar - 7) ** 2
            now = np.abs((-y if other else y) - high) < 0.15
            mask[now], which[now] = 1, i % 2 == 0
        return mask, which
    way = -1 if other else 1
    if kind == 4:    # a single with a big hole, tumbling
        p = turned(xyz, TAU * spin * way, TAU * 0.5 * spin + 0.6 * jog + (np.pi / 2 if other else 0.5))
        mask = inside(donut(p, 1.5, 0.36 + 0.12 * thump))
        # Its adaptor: two opposite posts, solid, that hop on to the next pair every four beats
        pole = s["at"].post & (np.abs((s["lap"] - np.floor(beats / 4) + 1) % 2 - 1) < 0.4) & (s["sides"] < 2)
        return np.maximum(mask, pole), (p[:, 0] > 0) | pole
    if kind == 5:    # a stuck groove: one side of the machine plays, moves on, and jumps back
        turn = np.floor(beats / 8) + (0, 0.5, 1, 0.5)[int(beats / 2) % 4] + (2 if other else 0)
        bite = (s["lap"] - turn) % 4 < 1.1
        # Solid posts and rails, and the far corner answers with one whole post
        far = s["at"].post & ((s["lap"] - turn - 1.8) % 4 < 0.9) & (s["sides"] < 2)
        return (bite | far).astype(np.float32), (np.abs(xyz[:, 1]) > 0.95) | far
    if kind == 6:    # a crate: upright records going by, which lean as the bass flicks them
        hop = np.floor(beats) + min(1.0, beats % 1 * 2.5)
        row = (xyz[:, 2 if other else 0] + 0.45 * jog * xyz[:, 1]) / 0.72 - way * hop / 4
        return (row % 1 < 0.42).astype(np.float32), np.floor(row) % 2 < 1
    if kind == 7:    # a warped disc with a ball rolling through it
        disc = slab(turned(xyz, TAU * spin * way, 0.75 + 0.3 * jog), 0.23)
        a = TAU * beats / 16 * way + (np.pi if other else 0)
        roll = ball(xyz - np.array([1.1 * np.cos(a), 0.9 * np.sin(a * 2), 1.1 * np.sin(a)]), 1.08 + 0.12 * thump)
        return inside(np.minimum(disc, roll)), roll < 0
    # scratched on its edge: an upright sheet that turns, and jerks back with the bass
    p = turned(xyz, TAU * (spin * 0.5 + 0.35 * jog + (0.25 if other else 0)), np.pi / 2)
    return inside(slab(p, 0.15 + 0.07 * thump)), xyz[:, 1] > 0


def render(f, rgb):
    s, c, xyz = f.state, f.colour, f.cube.xyz
    h, k = s["hero"], s["score"].follow(f, s["hero"])
    ear, alive = k.ear, min(1.0, 3 * f.energy)
    if f.discontinuity:
        s["rings"].clear()
        s.update(jog=0.0, sides=0, rested=False, turn=99.0)
        s["from"] = 0
    step = f.dt / k.span * (0 if f.freeze else -1 if f.reverse else 1)
    s["rested"] = s["rested"] or k.calm > 20
    if k.drop:
        # Only a drop out of a real breakdown turns the record over. Others just change it.
        if s["rested"] or not s["sides"]:
            s["sides"] += 1
        s["rested"] = False
        s["beats"], s["spin"] = 0.0, 0.0
        s["from"] = ear.beats + (f.audio.beat > 0.5)  # a drop can land a hair before the beat is counted
        s["rings"].clear()
    s["beats"] += step * (alive > 0.05)
    beats = s["beats"]
    s["thump"] = 1.0 if ear.beat else s["thump"] * np.exp(-abs(step) / 0.4)
    if f.pad["next"].pressed:
        s["skip"] += 1
    played = max(0, ear.beats - s["from"])  # beats of this side
    scene = played // 32 + s["skip"]
    second = s["sides"] > 1
    s["turn"] = min(99.0, s["turn"] + abs(step))
    if scene != s["scene"]:
        s["scene"], s["turn"] = scene, 0.0 if k.since > 8 else 99.0
    s["spin"] += step / 8 * (0.4 + 0.6 * k.drive)
    if h.note:
        s["count"] += 1
    push = 1.0 if f.pad["scratch"].held else h.level
    s["jog"] += (push * (1 if s["count"] % 2 else -1) * 0.5 - s["jog"]) * (1 - np.exp(-f.dt / 0.07))
    kind = ORDER[second][scene % 8]
    pair = LABELS[(scene + scene // 4 + (2 if second else 0)) % 4]
    one, two = c[pair[0]], c[pair[1]]
    calm = float(np.clip((k.calm - 2) / 6, 0, 1)) * (k.drops > 0)
    calm *= float(np.clip((k.togo - 24) / 8, 0, 1))
    on = float(np.clip((k.storm - 0.6) / 0.25, 0, 1))  # is a record playing, or are we still choosing?
    phrase = f.track.phrase.kind if f.track and f.track.phrase else ""
    if k.drops and k.calm < 16 and phrase in ("", "chorus"):
        on = max(on, 0.75)  # a gap in the music: the record stays on, turning slowly
    s["on"] += (on - s["on"]) * (1 - np.exp(-f.dt / (0.03 if k.since < 2 else 0.35)))
    on = s["on"]
    quiet = 1 - on

    # --- the rack and the selector arm ---------------------------------------
    if quiet > 0.02:
        rack = quiet * (1 - calm) * alive
        move = beats / 2
        # Three quick stops, then it thinks for a bar
        phase = move % 4
        stop = np.floor(move / 4) * 5 + sum(np.clip((phase - i * 0.5) * 5, 0, 1) for i in range(5))
        place = (stop * 2 + 0.5) / SPINES % 4
        gap = np.abs((s["lap"] - place + 1) % 2 - 1)  # two arms, on opposite sides of the machine
        # Before the first drop the machine has chosen: one arm stays, and the other spines go out one by one
        chosen = float(np.clip((28 - k.togo) / 4, 0, 1)) if not k.drops else 0.0
        if chosen > 0:
            gap = np.abs((s["lap"] - place + 2) % 4 - 2)
        spine = (s["lap"] * SPINES % 1 < 0.42) & s["floor"]
        rgb += (0.28 * rack * (spine & (s["lap"] >= 4 * chosen)))[:, None] * one
        picked = spine & (gap < 0.6 / SPINES + 0.05)
        rgb += (rack * picked * (0.75 + 0.25 * s["thump"]))[:, None] * two * 1.2
        arm = (gap < 0.13 - 0.04 * chosen) & ~s["floor"]
        rgb += (rack * arm)[:, None] * c["needle"]
        # The chosen record: out of the rack on its edge, up, and over flat
        near = float(np.clip(1 - k.togo / 32, 0, 1)) if k.togo < 90 else 0.0
        out = near if near else 0.0
        if out > 0 or k.opened >= 32 and calm < 0.5:
            over = np.clip((out - 0.35) / 0.55, 0, 1)
            over = over * over * (3 - 2 * over)
            p = turned(xyz, TAU * (beats / 32) * (1 - over), (1 - over) * np.pi / 2, at=(0, 1.15 * over, 0))
            sheet = inside(slab(p, 0.10 - 0.04 * chosen + 0.05 * out + 0.04 * s["thump"]))
            left = p[:, 0] > 0
            rgb += (sheet * rack * (0.6 + 0.25 * out))[:, None] * np.where(left[:, None], one, two)
    # --- the run-out groove ----------------------------------------------------
    if calm > 0.01:
        # The lid is the last groove. The dot takes eight beats to go round and clicks over the join.
        tail = (beats / 2 - s["lap"]) % 4
        dot = ((tail < 0.45) + 0.3 * ((tail >= 0.45) & (tail < 1.0))) * s["lid"]
        rgb += (calm * alive * dot)[:, None] * c["needle"]
        # and each post it passes over stands lit, whole, until the next one
        under = s["at"].post & ((np.floor(beats / 2) - s["lap"] + 0.5) % 4 < 1)
        rgb += (0.85 * calm * alive * under)[:, None] * one
        if k.calm > 48:  # the second turntable wakes up: its needle goes the other way round the floor
            tail = (s["lap"] + beats) % 4
            back = np.clip((k.calm - 48) / 4, 0, 1) * ((tail < 0.3) + 0.35 * ((tail >= 0.3) & (tail < 0.9)))
            rgb += (calm * alive * back * s["floor"])[:, None] * c["mint"]
        p = turned(xyz, TAU * beats / 64, 0.3, at=(0, 0.5 * np.sin(TAU * beats / 64), 0))
        rgb += (calm * alive * 0.6 * inside(slab(p, 0.09)))[:, None] * np.where((p[:, 0] > 0)[:, None], one, two)

    lifted = played % 32 == 31 and k.since > 8
    # --- a record playing ----------------------------------------------------
    if on > 0.02:
        play = on * f.knob["record"] * (0.62 + 0.38 * s["thump"]) * (1 - 0.35 * h.level) * alive
        half = (s["lap"] / 4) % 1 < 0.5
        if k.since < 1.0:  # it blazes at the lid, then falls to the platter
            high = 1.12 - 2.24 * max(0.0, (k.since - 0.3) / 0.7) ** 2
            down = np.abs(xyz[:, 1] - high) < 0.26
            if second:  # two halves that swap places
                up = (np.abs(xyz[:, 1] + high) < 0.26) & ~half
                down &= half
                rgb += down[:, None] * c["amber"] + up[:, None] * c["violet"]
                # each half pulls its colour along the posts behind it
                rgb += (0.8 * (s["at"].post & half & (xyz[:, 1] > high + 0.26)))[:, None] * c["amber"]
                rgb += (0.8 * (s["at"].post & ~half & (xyz[:, 1] < -high - 0.26)))[:, None] * c["violet"]
                meet = max(0.0, 1 - abs(high) / 0.35) > 0
                rgb += ((down | up) & (meet or k.since < 0.3))[:, None] * c["needle"]
            else:
                rgb += down[:, None] * np.where(half[:, None], c["needle"], one)
                rgb += (0.8 * (s["at"].post & (xyz[:, 1] > high + 0.26)))[:, None] * np.where(half[:, None], one, two)
        elif k.since < 1.6:  # it lands
            rgb += (s["floor"] & (half | (not second)))[:, None] * c["needle"]
            if second:
                rgb += (s["lid"] & ~half)[:, None] * c["needle"]
        else:
            mask, label = record(s, xyz, kind, beats, s["spin"], s["jog"], s["thump"], False)
            extra = None
            if second:
                extra, other = record(s, xyz, kind, beats, s["spin"], s["jog"], s["thump"], True)
            if s["turn"] < 1:  # the sleeve slides over and leaves the new record behind it
                v = xyz[:, 0 if scene % 2 else 2] * (1 if scene % 4 < 2 else -1)
                front = -1.2 + 2.8 * s["turn"]
                rgb += (on * alive * (np.abs(v - front) < 0.24))[:, None] * c["needle"]
                mask = mask * (v < front - 0.24)
                extra = extra * (v < front - 0.24) if second else None
            elif lifted:
                play *= 0.04  # the arm lifts: one dark beat before the next record
            rgb += (play * mask)[:, None] * np.where(label[:, None], one, two)
            if second:
                rgb += (play * extra)[:, None] * np.where(other[:, None], two, one)
                rgb += (play * mask * extra)[:, None] * c["needle"]
            if kind in (0, 3):  # bubbles go up both arches and meet at the top
                lit = np.clip((k.since - 1) / 3 * 1.5, 0, 1.5)
                hop = np.floor(beats) + min(1.0, (beats % 1) * 3)
                block = (s["arch"] * 2.5 - hop * 0.5) % 1 < 0.5
                other = np.floor(s["arch"] * 2.5 - hop * 0.5) % 2 < 1
                bubble = s["is_arch"] & block & (s["arch"] < lit) & ~(mask > 0.1)
                rgb += (0.75 * play * (s["turn"] >= 1) * bubble)[:, None] * np.where(other[:, None], two, one)
    rgb *= k.light

    # --- the needle ----------------------------------------------------------
    thud = k.since >= 1 > k.since - abs(step)  # the record lands
    needle = (0, 5, 1, 4)[scene % 4] if on > 0.3 else 0
    if (h.note or thud) and on > 0.3 and k.since > 0.9:
        s["rings"] = s["rings"][-2:] + [[0.0, needle, 1.0 if thud else 0.6 + 0.4 * h.level]]
    glow = 0.0
    for ring in s["rings"]:
        ring[0] += abs(step)
        r = 0.15 + 1.75 * ring[0]
        hit = np.abs(s["gap"][ring[1]] - r) < 0.10
        glow = np.maximum(glow, hit * ring[2] * max(0.0, 1 - ring[0] / 2.4))
    s["rings"] = [r for r in s["rings"] if r[0] < 2.4]
    tip = (s["gap"][needle] < 0.16 + 0.22 * h.level) * h.level * on
    glow = np.maximum(glow, tip) * k.hero_light * f.knob["needle"] * alive * (0.5 if lifted and on > 0.3 else 1)
    rgb *= (1 - 0.9 * np.minimum(glow, 1))[:, None]
    rgb += glow[:, None] * c["needle"]
    if f.pad["scratch"].held:  # a hand on the record: two mint wedges, corner to corner, sawing to and fro
        saw = 0.32 * (1 - 4 * abs(f.audio.beat % 1 - 0.5)) if alive > 0.05 else 0.0
        hand = np.abs((s["lap"] - 1 - saw + 1) % 2 - 1) < 0.36
        rgb *= np.where(hand, 0.0, 0.5)[:, None]
        rgb += hand[:, None] * c["mint"]
    np.clip(rgb, 0, 1, out=rgb)
