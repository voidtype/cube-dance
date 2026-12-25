"""A desert race at night, seen from the dunes. Every light is part of a vehicle or its dust.

The riff is the ROLL BARS: a phrase flares one bar on the roof in acid halogen, the next phrase leaps
to the opposite side. One of its legs is a solid acid post that quick notes weld down to the ground, all
the way at full throttle, and every note drops a spark down the other leg. Loud
with the engines off, the floor edge straight across answers the bar instead. In a drop the bar tears loose and somersaults, one notch a note.
INTRO: one buggy alone on the floor in pitch black, two hard headlights, a short beam and a red tail.
More join as the kicks go by, and kicks throw hard-edged shells of violet dust from the back wheels.
BREAKDOWN: engines off. One searchlight pans slowly over the frame, then sheets of dust hang and tilt,
then far-off tail lights crawl along the roof.
THE START: red starting lights climb the posts while all else dims. Lights out, black, and go.
DROP 1: one huge high beam blasts out of a low corner and narrows as it lifts. The pack drives
loop-the-loops up two walls, then a buggy rolls, its cage tumbling in steps on the beat, white where
the loose bar cuts it. DROP 2 is head-on: two high beams from opposite corners, one halogen, one red,
white-hot where they meet. Then a pack on the floor against one on the roof, then crossed headlights,
then two cages rolling against each other. A smaller beam opens every new part.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, cone, inside, skin, slab, turned

API = 1
SONG = {"title": "Sandstorm - Dimension Remix", "artist": "Darude, Dimension", "bpm": 174.04, "seconds": 223}
SWATCHES = {"halogen": "#fff3c4", "acid": "#c8ff1e", "tail": "#ff0a12", "dust": "#8a2bff", "beam": "#ff8a1c"}
KNOBS = {"riff": Knob(1.0, 0, 1.4), "throttle": Knob(1.0, 0.3, 2.0), "dust": Knob(0.8, 0, 1.2)}
PADS = {"plume": Pad("fire", "dust"), "roll": Pad("hold", "acid")}

SIDES = (0, 2, 1, 3)  # a note on one side, the next across from it


def _track(a, b, c, side):
    """A square circuit on one face: how far round each light is (0-4), and which lights are on it."""
    far = np.stack((-b, a, b, -a))
    leg = far.argmax(axis=0)
    u = np.choose(leg, ((a + 1) / 2, 1 + (b + 1) / 2, 2 + (1 - a) / 2, 3 + (1 - b) / 2))
    idx = np.flatnonzero((c * side > 0.86) & (far.max(axis=0) > 0.86))
    return idx, np.clip(u[idx], 0, 3.9999).astype(np.float32)


def _where(p, axis, side):
    """The place in metres of a point p round a circuit."""
    leg, t = int(p % 4), 2 * (p % 1) - 1
    a, b = ((t, -1), (1, t), (-t, 1), (-1, -t))[leg]
    return 1.3 * np.array((a, side, b) if axis == 1 else (a, b, side), np.float32)


def setup(cube):
    g = Place(cube)
    arches, sills = [], []
    for v, sign in ((g.x, 1), (g.z, 1), (g.x, -1), (g.z, -1)):
        arches.append((v * sign > 0.86) & (g.post | (g.y > 0.86)))
        sills.append((v * sign < -0.86) & (g.y < -0.86))  # the floor edge straight across
    struts = []  # each roll bar's two legs
    for arch, v in zip(arches, (g.z, g.x, g.z, g.x)):
        struts.append((arch & g.post & (v > 0), arch & g.post & (v <= 0)))
    return {"struts": struts, "posts": [g.post & (g.quarter == q) for q in range(4)], "plumes": [],
            "hero": Hero("lead", 400, 900), "score": Score(), "at": g, "arches": arches, "sills": sills,
            "floor": _track(g.x, g.z, g.y, -1), "roof": _track(g.x, g.z, g.y, 1),
            "loops": (_track(g.x, g.y, g.z, 1), _track(g.x, g.y, g.z, -1)),
            "go": 0.0, "rev": 0.0, "roll": 0.0, "turn": 0.0, "drift": 0.0, "count": 0, "kicks": 0, "held": 9.0, "gap": 9.0, "weld": 0, "flip": 0.0, "angle": 0.0, "spark": 0.0,
            "loud": 0.0, "part": 0, "blast": 99.0, "small": False, "sparks": [],
            "bars": np.zeros(4), "legs": np.full(4, -1.0), "dust": []}


def drive(rgb, circuit, places, way, c, power, beam):
    """Draw buggies on a circuit: headlights, dark body, red tail, and a beam on the road ahead."""
    idx, u = circuit
    head, tail, road, wake = (np.zeros(len(u), np.float32) for _ in range(4))
    for p in places:
        behind = (p - u) * way % 4
        ahead = (4 - behind) % 4
        head = np.maximum(head, (behind < 0.2) * 1.0)
        tail = np.maximum(tail, (behind > 0.3) & (behind < 0.44))
        wake = np.maximum(wake, (behind > 0.5) * np.clip(1.4 - behind, 0, 1))
        road = np.maximum(road, np.clip(1 - ahead / beam, 0, 1) ** 1.5)
    rgb[idx] += (c["halogen"] * (head * 1.1)[:, None] + c["tail"] * (tail * 1.1)[:, None]
                 + c["beam"] * (road * (1 - head) * 0.6)[:, None]
                 + c["dust"] * (wake * (1 - head) * (1 - tail) * (1 - road))[:, None]) * power


def high_beam(xyz, corner, aim, spread):
    """A hard-edged beam from outside a corner towards a point."""
    start = 1.75 * np.asarray(corner, np.float32)
    way = np.asarray(aim, np.float32) - start
    way /= np.linalg.norm(way)
    off = xyz - start
    along = off @ way
    wide = np.sqrt(np.maximum(np.einsum("ij,ij->i", off, off) - along * along, 0))
    return inside(wide - spread * np.maximum(along, 0), 0.02).astype(np.float32)


def cage(xyz, roll, yaw, at=(0, 0, 0), wide=0.13):
    """The skin of a tumbling roll cage, a long box."""
    return skin(box(turned(xyz, yaw, roll, 0.35, at), 0.72, 0.62, 1.25), wide)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g, xyz = st["hero"], st["at"], f.cube.xyz
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["dust"].clear()
        st["plumes"].clear()
        st["sparks"].clear()
        st["bars"][:] = 0
        st["blast"], st["part"] = 99.0, 0
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    racing, storm = s.drive, s.storm
    calm = float(np.clip((s.calm - 2) / 6, 0, 1))
    big = storm > 0.45 or s.since < 32
    second = s.drops >= 2
    part = int(s.since // 16) % 4 if s.drops else 0  # a new picture every four bars
    st["blast"] += beats
    if s.drop or (big and part != st["part"]):
        st["blast"], st["small"] = 0.0, not s.drop
    st["part"] = part
    # Full throttle or not, by loudness: the roll bars only grow legs when the song is flat out
    st["loud"] += (f.energy - st["loud"]) * (1 - np.exp(-beats / 4))
    flat_out = st["loud"] > 0.93 and s.opened >= 16 and calm < 0.5
    # The start: all else sinks while the red lights climb, then they go out
    start = s.togo < 32 and s.since > 19 and not big
    hush = float(np.clip((s.togo - 1) / 8, 0.3, 1)) if start else 1.0

    # The throttle: every kick is a gear change that throws the pack forward
    st["rev"] = 1.8 if s.drop else 1.0 if ear.beat or ear.kick else st["rev"] * np.exp(-beats / 0.5)
    st["go"] += way * beats * k["throttle"] * (0.10 + racing * (0.16 + 0.5 * st["rev"]) + 0.12 * big)
    st["turn"] += way * beats
    # The rolling cage lurches round an eighth of a turn on each beat, then hangs there
    st["roll"] += (st["turn"] // 1 * np.pi / 4 - st["roll"]) * (1 - np.exp(-beats / 0.16))
    st["drift"] += way * beats / 32
    go = st["go"]

    # --- the race ---
    if big:
        power = alive * (0.75 + 0.35 * st["rev"])
        if not second and part % 2 == 0:
            for n, loop in enumerate(st["loops"]):
                drive(rgb, loop, [(go if part == 0 or n else -go) + 2 * n + d for d in (0, 0.62, 2)],
                      1 if part == 0 or n else -1, c, power, 0.45)
        elif second and part == 0:
            drive(rgb, st["floor"], [go, go + 0.6, go + 2], 1, c, power, 0.45)
            drive(rgb, st["roof"], [-go, -go - 0.6, -go - 2], -1, c, power, 0.45)
        else:
            drive(rgb, st["floor"], [go, go + 2], 1, c, power, 0.45)
    elif calm < 1:
        pack = min(3, 1 + s.opened // 32) if not s.drops else 2
        drive(rgb, st["floor"], [go + 1.33 * n for n in range(pack)], 1, c,
              alive * (1 - calm) * (0.6 + 0.4 * st["rev"]), 0.7)

    rolling = None
    if big and part == (2 if second else 1) or big and part == 3:
        rolling = cage(xyz, st["roll"], 0.4, wide=0.15 if second else 0.24)
        if second:  # a second one the other way, and white where they crash
            other = cage(xyz, -st["roll"], 1.97)
            both = np.minimum(rolling, other)
            rgb += (c["tail"] * (other - both)[:, None] + c["halogen"] * both[:, None]) * alive
            rgb += c["dust"] * ((rolling - both) * alive)[:, None]
        else:
            rgb += c["dust"] * (rolling * alive)[:, None]
    if big and second and part == 1:
        # Two headlight beams swing past each other. Where they cross it goes white.
        swing = 0.7 * np.sin(np.pi * st["turn"] / 8)
        a = inside(cone(turned(xyz, 0.785 + swing, np.pi / 2 - 0.35, 0, (-1.5, -1.3, -1.5)), 0.22), 0.03)
        b = inside(cone(turned(xyz, -0.785 + swing, np.pi / 2 - 0.35, 0, (1.5, -1.3, -1.5)), 0.22), 0.03)
        both = np.minimum(a, b)
        rgb += (c["beam"] * (np.maximum(a, b) - both)[:, None] * 0.5 + c["halogen"] * both[:, None]) * alive

    if big and s.since > 4 and (second or part % 2):
        # The cage lands on a corner every other beat: that post takes the weight, and the one across from it
        land = int(st["turn"] // 2)
        hit = alive * (0.6 + 0.4 * np.exp(-(st["turn"] % 2) / 0.6))
        for post, paint in ((land % 4, "tail" if second else "dust"), ((land + 2) % 4, "dust")):
            rgb[st["posts"][post]] = c[paint] * hit

    # --- dust: a hard shell thrown up from the back wheels ---
    if (ear.beat and (racing > 0.4 or big)) or s.drop:
        st["kicks"] += 1
        if st["kicks"] % 2 or s.drop:
            if big and not second and part % 2 == 0:
                at = _where(go - 0.35, 2, 1)
            else:
                at = _where(go - 0.35, 1, -1)
            st["dust"] = st["dust"][-2:] + [[0.0, at, 3.2 if s.drop else 1.3]]
    for one in st["dust"]:
        one[0] += beats
        age, at, size = one
        r = size * (1 - np.exp(-age / 1.4))
        left = np.exp(-age / (2.0 if size > 2 else 1.3))
        if left < 0.03:
            continue
        off = xyz - at
        gap = np.einsum("ij,ij->i", off, off)
        shell = (gap < r * r) & (gap > 0.36 * r * r)
        grit = 0.35 + 0.65 * (g.grain > 0.45)
        rgb += c["dust"] * (shell * grit * left * k["dust"] * (1.7 if size > 2 else 1.2))[:, None]
    st["dust"] = [d for d in st["dust"] if d[0] < 8]

    # --- engines off ---
    if calm > 0 and not big:
        # The lamp always finds something: a hard bar of light climbs one post, then the next
        leg = 4 * st["drift"]
        lit = st["posts"][int(leg // 1) % 4] & (np.abs(g.up - 0.15 - 0.7 * (leg % 1)) < 0.28)
        lamp = 0.9 * calm * min(1.0, max(alive, 25 * f.energy))
        night = calm * alive
        act = int(s.calm // 32) % 3
        if act == 0:  # a searchlight, looking for the track
            p = turned(xyz, 2 * np.pi * st["drift"], np.pi / 2 - 0.25 * np.sin(5 * st["drift"]))
            d = cone(p, 0.36)
            rgb += c["beam"] * (inside(d, 0.03) * 0.6 * night)[:, None]
            rgb += c["halogen"] * (skin(d, 0.06) * 0.6 * night)[:, None]
        elif act == 1:  # dust hanging in sheets
            for n in (-1, 1):
                p = turned(xyz, 2 * np.pi * st["drift"], 0.45 * n, 0, (0, 0.75 * np.sin(4 * st["drift"] + n), 0))
                rgb += c["dust"] * (inside(slab(p, 0.10), 0.02) * 0.9 * night)[:, None]
        else:  # tail lights far away along the ridge
            idx, u = st["roof"]
            for n in range(3):
                rgb[idx] += c["tail"] * (((4 * st["drift"] + 0.3 * n - u) % 4 < 0.12) * night)[:, None]
            p = turned(xyz, 0.6, 0.3 * np.sin(4 * st["drift"]), 0, (0, -0.7, 0))
            rgb += c["dust"] * (inside(slab(p, 0.08), 0.02) * 0.7 * night)[:, None]

        rgb[lit] = np.maximum(rgb[lit], c[("beam", "dust", "tail")[act]] * lamp)

    rgb *= (1 - (0.25 if big else 0.55) * h.shine) * s.light * hush
    if start:  # a rung for every four beats to go, all red for the last bar, then lights out
        rungs = np.floor((32 - s.togo) / 4 + 1) / 8
        lit = g.post & (g.up < rungs) & (g.up * 8 % 1 < 0.6)
        newest = (g.up > rungs - 0.125) & (s.togo > 4)
        rgb[lit] = np.where(newest[lit, None], c["acid"], c["tail"]) * (0.9 * alive)

    # --- the high beams: the first thing you see when the flag drops ---
    age = st["blast"]
    if age < (2.0 if st["small"] else 5.0):
        if st["small"]:
            corner = ((1, -1, 1), (-1, -1, 1), (-1, -1, -1), (1, -1, -1))[part]
            lamps = [(corner, 0.36 * np.exp(-age / 1.2), 0.9)]
        elif second:
            lamps = [((-1, -1, 1), 0.48 * np.exp(-max(age - 1, 0) / 1.6), 1.1),
                     ((1, 1, -1), 0.48 * np.exp(-max(age - 1, 0) / 1.6), 1.1)]
        else:
            lamps = [((1, -1, 1), 0.48 * np.exp(-max(age - 1, 0) / 1.8), 1.0)]
        power = alive * min(1.0, 1.2 * np.exp(-max(age - 1, 0) / 2.0))
        hits = [high_beam(xyz, at, (0, 0.25 * age * -at[1], 0), wide) * level for at, wide, level in lamps]
        if len(hits) == 2:
            both = np.minimum(*hits)
            light = c["halogen"] * hits[0][:, None] + c["tail"] * (hits[1] - both)[:, None]
        else:
            light = c["halogen"] * hits[0][:, None]
        np.maximum(rgb, light * power, out=rgb)

    # --- the riff: roll bars. A phrase starts one, and each quick note after it welds on more ---
    bars = st["bars"]
    st["held"] += beats
    fresh = h.note and (st["held"] > 1.9 or st["gap"] > 0.8)
    st["gap"] = 0.0 if h.on else st["gap"] + beats
    if h.note:
        st["spark"] = 1.0
        if fresh:
            st["count"] += 1
            st["held"], st["weld"] = 0.0, 0
        else:
            st["weld"] = min(4, st["weld"] + 1)
        st["flip"] += way * np.pi / 8
    newest = SIDES[st["count"] % 4]
    if h.note:
        bars[newest] = 1.0
        st["legs"][newest] = 0.62 - 0.32 * st["weld"] if flat_out else 0.86
        st["sparks"] = st["sparks"][-2:] + [[newest, 0.0, st["count"] // 4 % 2]]
    fade = np.full(4, np.exp(-beats / 0.8))
    if h.on:
        fade[newest] = 1.0
    bars *= fade
    st["spark"] *= np.exp(-beats / 0.5)
    show = k["riff"] * s.hero_light * alive * max(hush, 0.45)
    if big:
        # In the air the bar comes loose: a hoop somersaulting an eighth of a half turn per note
        st["sparks"].clear()  # none left waiting to fall when the bar lands again
        st["angle"] += (st["flip"] - st["angle"]) * (1 - np.exp(-beats / 0.12))
        glow = max(float(h.shine), 0.45)
        tone = (c["acid"] * (1 - 0.6 * st["spark"]) + c["halogen"] * 0.6 * st["spark"]) * glow * show
        thick = 0.10 + 0.02 * st["weld"] if second else (0.28 if part % 2 else 0.20) + 0.04 * st["weld"]
        hoops = ((0.0, 1),) if not second else ((0.785, 1), (-0.785, -1))
        for yaw, spin in hoops:
            lit = inside(slab(turned(xyz, yaw, spin * st["angle"] + 0.3), thick), 0.02)[:, None]
            rgb *= 1 - lit * glow
            rgb += lit * tone
            if rolling is not None:  # white where the loose bar cuts the cage
                rgb += lit * (rolling * show)[:, None] * c["halogen"]
    else:
        for n, arch in enumerate(st["arches"]):
            level = max(bars[n], 0.5 if n == newest and st["gap"] < 8 else 0.0)  # it glows between notes
            if level > 0.03:
                # One solid leg, down to the ground at full throttle, or a weld at a time
                foot = -2.0 if flat_out else 0.2 - 0.45 * st["weld"] if n == newest else 0.2
                lit = arch & (g.y > st["legs"][n]) | st["struts"][n][st["count"] // 4 % 2] & (g.y > foot)
                hot = st["spark"] * (n == newest)
                tone = c["acid"] * (1 - 0.6 * hot) + c["halogen"] * 0.6 * hot
                rgb[lit] = np.maximum(rgb[lit] * (1 - level), tone * level ** 1.3 * show)
                if calm >= 0.5 and st["loud"] > 0.93:  # engines off but the riff roaring: the ground answers
                    rgb[st["sills"][n]] = c["halogen"] * bars[n] ** 1.3 * show
        for one in st["sparks"]:  # every note runs down the legs and hits the ground
            one[1] += beats
            y = 1 - 0.9 * one[1]
            lit = st["struts"][one[0]][1 - one[2]] & (np.abs(g.y - y) < 0.14)
            rgb[lit] = c["halogen"] * show
        st["sparks"] = [d for d in st["sparks"] if d[1] < 2.2]
    if start and s.togo < 1.3 and not getattr(s, "_looped", False):
        rgb[:] = 0  # lights out

    # --- the pads, on top of everything, so they show in any part of the song ---
    if f.pad["roll"].held:
        mine = cage(xyz, st["roll"], 0.4, wide=0.16)[:, None]
        rgb *= 1 - mine
        rgb += mine * c["acid"]
    if f.pad["plume"].pressed:
        st["plumes"] = st["plumes"][-1:] + [[0.0, _where(go - 0.35, 1, -1)]]
    for one in st["plumes"]:
        one[0] += beats
        r = 0.5 + 3.2 * (1 - np.exp(-one[0] / 1.2))
        off = xyz - one[1]
        gap = np.einsum("ij,ij->i", off, off)
        shell = (gap < r * r) & (gap > max(r - 0.8, 0) ** 2)
        rgb[shell] = np.maximum(rgb[shell], c["dust"] * np.exp(-one[0] / 2))
    st["plumes"] = [d for d in st["plumes"] if d[0] < 5]
