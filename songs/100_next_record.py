"""The cube is a jukebox, and somebody has just pushed a button.

Intro: a rack of record spines along the floor, almost dark. The selector arm steps along it a beat at a
time, one stop, a think, another stop, and the spine it stops at glows. When the drop is near the chosen
record comes out standing on its edge, rises, and tips over flat. Black. The drop: the record falls from
the lid to the platter in one beat, lands, and the machine's two bubble arches light from the feet up.
Every eight bars the next record comes on, with its own label colours and its own way of playing: on the
platter, warped, stacked one by one, or scratched on its edge. The growling bass is the needle: every note
throws a hard groove ring out of the corner where the needle sits, and jogs the record.
Breakdown: the run-out groove, one dot going round and round over a thin sleeping disc.
Second drop: both turntables. A second record in the other colours, hot white where the two cross.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Next Record", "artist": "Waeys", "bpm": 175, "seconds": 296}
SWATCHES = {"ruby": "#ff0a32", "amber": "#ff9a00", "mint": "#00e0a8", "violet": "#6a1cff",
            "needle": "#fff0d2"}
KNOBS = {"needle": Knob(1.0, 0, 1.4), "record": Knob(0.9, 0.2, 1.2)}
PADS = {"next": Pad("fire", "amber"), "scratch": Pad("hold", "mint")}
LABELS = (("ruby", "amber"), ("mint", "violet"), ("amber", "violet"), ("ruby", "mint"))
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
            "beats": 0.0, "spin": 0.0, "jog": 0.0, "thump": 0.0, "rings": [], "on": 0.0, "sides": 0, "rested": False, "skip": 0, "count": 0}


def record(s, xyz, kind, beats, spin, jog, thump, other):
    """How this record is playing: a mask of the lights it cuts, and which half of the label each is on."""
    if kind == 0:    # flat on the platter, or hung under the lid for the second deck
        mask = s["lid" if other else "floor"].astype(np.float32)
        part = (s["lap"] / 4 + (spin if not other else -spin) + jog) * 6 % 1
        return mask * (part < 0.62), (s["lap"] / 4 + spin) % 1 < 0.5
    if kind == 1:    # warped: a tilted sheet that rolls round like a dropped coin
        p = turned(xyz, TAU * spin * (-1 if other else 1), 0.55 + 0.25 * jog)
        return inside(slab(p, 0.13 + 0.09 * thump)), p[:, 0] > 0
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
    # scratched on its edge: an upright sheet that turns, and jerks back with the bass
    p = turned(xyz, TAU * (spin * 0.5 + 0.35 * jog + (0.25 if other else 0)), np.pi / 2)
    return inside(slab(p, 0.15 + 0.07 * thump)), xyz[:, 1] > 0


def render(f, rgb):
    s, c, xyz = f.state, f.colour, f.cube.xyz
    h, k = s["hero"], s["score"].follow(f, s["hero"])
    ear, alive = k.ear, min(1.0, 3 * f.energy)
    if f.discontinuity:
        s["rings"].clear()
        s.update(jog=0.0, sides=0, rested=False)
    step = f.dt / k.span * (0 if f.freeze else -1 if f.reverse else 1)
    s["rested"] = s["rested"] or k.calm > 20
    if k.drop:
        # Only a drop out of a real breakdown turns the record over. Others just change it.
        if s["rested"] or not s["sides"]:
            s["sides"] += 1
        s["rested"] = False
        s["beats"], s["spin"] = 0.0, 0.0
        s["rings"].clear()
    s["beats"] += step * (alive > 0.05)
    beats = s["beats"]
    s["thump"] = 1.0 if ear.beat else s["thump"] * np.exp(-abs(step) / 0.4)
    if f.pad["next"].pressed:
        s["skip"] += 1
    scene = k.scene + s["skip"]
    second = s["sides"] > 1
    s["spin"] += step / 8 * (0.4 + 0.6 * k.drive)
    if h.note:
        s["count"] += 1
    push = 1.0 if f.pad["scratch"].held else h.level
    s["jog"] += (push * (1 if s["count"] % 2 else -1) * 0.5 - s["jog"]) * (1 - np.exp(-f.dt / 0.07))
    pair = LABELS[(scene + (2 if second else 0)) % 4]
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
        gap = np.abs((s["lap"] - place + 2) % 4 - 2)
        spine = (s["lap"] * SPINES % 1 < 0.42) & s["floor"]
        rgb += (0.10 * rack * spine)[:, None] * one
        picked = spine & (gap < 0.6 / SPINES + 0.05)
        rgb += (rack * picked * (0.5 + 0.5 * s["thump"]))[:, None] * two * 1.2
        arm = (gap < 0.075) & ~spine
        rgb += (0.75 * rack * arm)[:, None] * c["needle"]
        # The chosen record: out of the rack on its edge, up, and over flat
        near = float(np.clip(1 - k.togo / 32, 0, 1)) if k.togo < 90 else 0.0
        out = near if near else 0.0
        if out > 0 or k.opened >= 32 and calm < 0.5:
            over = np.clip((out - 0.35) / 0.55, 0, 1)
            over = over * over * (3 - 2 * over)
            p = turned(xyz, TAU * (beats / 32) * (1 - over), (1 - over) * np.pi / 2, at=(0, 1.15 * over, 0))
            sheet = inside(slab(p, 0.05 + 0.08 * out + 0.04 * s["thump"]))
            left = p[:, 0] > 0
            rgb += (sheet * rack * (0.35 + 0.5 * out))[:, None] * np.where(left[:, None], one, two)
    # --- the run-out groove ----------------------------------------------------
    if calm > 0.01:
        # The lid is the last groove. The dot takes eight beats to go round and clicks over the join.
        tail = (beats / 2 - s["lap"]) % 4
        dot = np.clip(1 - tail / 1.1, 0, 1) ** 2 * s["lid"]
        rgb += (calm * alive * dot)[:, None] * c["needle"] * 0.9
        p = turned(xyz, TAU * beats / 64, 0.3, at=(0, 0.5 * np.sin(TAU * beats / 64), 0))
        rgb += (calm * alive * 0.4 * inside(slab(p, 0.07)))[:, None] * np.where((p[:, 0] > 0)[:, None], one, two)

    # --- a record playing ----------------------------------------------------
    if on > 0.02:
        play = on * f.knob["record"] * (0.62 + 0.38 * s["thump"]) * (1 - 0.35 * h.level) * alive
        if k.since < 1.0:  # it falls from the lid to the platter
            high = 1.18 - 2.36 * k.since ** 2
            down = np.abs(xyz[:, 1] - high) < 0.2
            half = (s["lap"] / 4) % 1 < 0.5
            rgb += (1.0 * down)[:, None] * np.where(half[:, None], one, two)
            if second:
                up = np.abs(xyz[:, 1] + high) < 0.2
                rgb += (1.0 * up)[:, None] * np.where(half[:, None], two, one)
        else:
            kind = scene % 4
            mask, label = record(s, xyz, kind, beats, s["spin"], s["jog"], s["thump"], False)
            rgb += (play * mask)[:, None] * np.where(label[:, None], one, two)
            if second:
                extra, label = record(s, xyz, kind, beats, s["spin"], s["jog"], s["thump"], True)
                rgb += (play * extra)[:, None] * np.where(label[:, None], two, one)
                rgb += (play * mask * extra)[:, None] * c["needle"]
            if kind in (0, 3) or k.since < 32:  # bubbles go up both arches and meet at the top
                lit = np.clip((k.since - 1) / 3 * 1.5, 0, 1.5)
                hop = np.floor(beats) + min(1.0, (beats % 1) * 3)
                block = (s["arch"] * 2.5 - hop * 0.5) % 1 < 0.5
                other = np.floor(s["arch"] * 2.5 - hop * 0.5) % 2 < 1
                bubble = s["is_arch"] & block & (s["arch"] < lit) & ~(mask > 0.1)
                rgb += (0.75 * play * bubble)[:, None] * np.where(other[:, None], two, one)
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
    glow = np.maximum(glow, tip) * k.hero_light * f.knob["needle"] * alive
    rgb *= (1 - 0.9 * np.minimum(glow, 1))[:, None]
    rgb += glow[:, None] * c["needle"]
    np.clip(rgb, 0, 1, out=rgb)
