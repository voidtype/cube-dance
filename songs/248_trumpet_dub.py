"""A brass section bolted to the corners of the cube, playing through a dub delay.

Horn: each trumpet note makes a corner glow like a bell and blasts a hard gold wedge across the frame. The
wedge is as long as the note: let go and it leaves the bell and flies out of the far side. High notes are
narrow and aim up, low ones are wide. Delay: the next corners answer three quarters of a beat later, each
smaller and further into smoke blue. Valves: three posts are the pistons of a trumpet, pushed down in the
fingering of the note, and the fourth post stays dark. Bass horns: red wedges from the floor corners.

The intro is one player in one corner, a slim horn and three valve caps, nearly all of the cube dark. A breakdown
is a muted solo: a thin dashed blue beam swings in the smoke, and every note blows a smoke ring that widens as it
floats through the cube, brass where two rings cut each other. When the trumpet rests and the bass takes over, the
floor horns fire on every other kick, each with its blue echo.

The first drop is the mouth of the horn itself: a white-hot ball in one top corner that hollows into a thick gold
wall crossing the cube, and red answers from the floor corner across from it. Then the scenes change: bass horns
trading left and right, the valves pumping, the red rim of a gramophone horn turning in the middle. The second
drop is a horn battle: gold and red set off together, collide on the next beat and stand as one white-hot sheet.
In the third they no longer fight: gold and red walls pass through each other, white-hot only where they cross.
After the battle the trumpet has a partner too, a red horn blowing each note back from the corner across.

Under it all stand the trombones, so the verses have a body: two posts on opposite corners, solid red from end to
end while the bass plays and gold while the trumpet does. Their slides move in and out every two beats, one from the
floor and one from the roof, and a white-hot collar marks the end of each. In a muted solo only one is left, gold.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Trumpet Dub", "artist": "NVADRZ & ALIAS", "bpm": 175, "seconds": 155}
SWATCHES = {"brass": "#ff9a12", "hot": "#ffe0a0", "velvet": "#e00a1e", "smoke": "#1450c8", "haze": "#0a9090"}

# Which valves are down, the way a player fingers a scale
FINGERS = np.array([[1, 1, 1], [1, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]], np.float32)
SPEED = 5.0           # metres the sound travels in a beat
CLASH = 1.7           # and the big waves of the drop, so that two of them meet on the next beat
CALLS = 16            # beats the drop goes on calling and answering


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    corners = np.asarray(cube.corner_xyz, np.float32)
    top = [i for i in range(8) if corners[i, 1] > 0]
    ring = sorted(top, key=lambda i: np.arctan2(corners[i, 2], corners[i, 0]))
    floor = [int(np.argmin(np.linalg.norm(corners - corners[i] * [1, -1, 1], axis=1))) for i in ring]
    at = Place(cube)
    # The posts in the same order as the ring
    post = np.stack([(np.linalg.norm(xyz[:, [0, 2]] - corners[i][[0, 2]], axis=1) < 0.3) for i in ring])
    # How far the sound has to go from each corner's bell to each light
    reach = np.linalg.norm(xyz[:, None] - corners[None], axis=2).astype(np.float32).T.copy()
    return {"reach": reach, "waves": [], "call": 99, "hero": Hero("lead", 330, 850), "score": Score(), "at": at, "xyz": xyz, "corners": corners,
            "ring": ring, "floor": floor, "post": post, "blasts": [], "seat": 0,
            "press": np.zeros(3), "goal": np.zeros(3), "turn": 0.0, "bell": np.zeros(8), "bass": 0.0,
            "pump": np.zeros(2), "side": 0, "rest": 0.0, "rings": [], "puff": 0.0,
            "slide": np.full(2, 0.8), "gold": 0.0}


def wedge(p, tip, aim, spread):
    """Distance from the tip along the beam, and a hard mask of the lights within it."""
    q = p - tip
    along = q @ aim
    off = np.sqrt(np.maximum(np.einsum("ij,ij->i", q, q) - along * along, 0))
    return along, np.clip((0.05 + spread * along - off) / 0.05, 0, 1) * (along > 0)


def unit(v):
    v = np.asarray(v, np.float32)
    return v / (np.linalg.norm(v) + 1e-6)


def blow(st, corner, pitch, colour, power, wait=0.0, length=None, echoes=0, slim=1.0):
    """Queue one blast. Without a length it lasts as long as the player holds it."""
    c = st["corners"][corner]
    # Low notes go down the diagonal of the cube, high ones skim along the side they start on
    aim = unit(np.array([-c[0], -c[1] * (1.0 - 0.95 * pitch), -c[2] * (0.35 + 0.65 * (1 - pitch))]))
    spread = (0.42 - 0.20 * pitch) * slim
    along, on = wedge(st["xyz"], c * 1.12, aim, spread)  # it stays put, so work it out once
    lights = np.flatnonzero(on > 0)
    st["blasts"].append({"lights": lights, "along": along[lights], "on": on[lights], "corner": corner, "age": -wait, "off": length, "colour": colour, "power": power, "pitch": pitch,
                         "echoes": echoes, "held": length is None})
    del st["blasts"][:-14]


def wave(st, rgb, w, colours):
    """One wall of sound: a thick shell with a hot front, then one thin blue echo a long way behind."""
    hot, echo = colours
    gap = w["age"] * CLASH - st["reach"][w["corner"]]  # metres behind the front
    if w["foe"] is not None:  # it can't get past the other horn
        gap = np.where(st["reach"][w["corner"]] > st["reach"][w["foe"]], -1.0, gap)
    thick, heat = (1.30 if w["alone"] else 0.95, 0.45) if w["big"] else (0.70, 0.12)
    if w["big"]:  # the first beat is all white heat, then it cools from the back
        heat += 1.6 * max(0.0, 1 - w["flown"] / 0.8)
    body = (gap > 0) & (gap < thick)
    rgb[body] = np.maximum(rgb[body], w["colour"])
    rgb[body & (gap < heat)] = hot
    line = (gap > thick + 0.55) & (gap < thick + 0.85)
    rgb[line] = np.maximum(rgb[line], echo)
    return body


def smoke_rings(st, rgb, c, power):
    """Rings of smoke floating out of the horn. They widen, so the frame cuts them into travelling dots."""
    many = np.zeros(len(rgb), np.int8)
    for o in st["rings"]:
        on = np.hypot(o["off"] - (0.40 + 0.27 * o["age"]), o["along"] - 0.35 - 0.62 * o["age"]) < 0.17
        many += on
        fade = min(1.0, (6.5 - o["age"]) / 2.5)
        rgb[on] = np.maximum(rgb[on], (c["haze"] if o["age"] < 2 else c["smoke"]) * (fade * power))
    rgb[many > 1] = c["brass"] * power


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g, p = st["hero"], st["at"], st["xyz"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["blasts"].clear()
        st["bell"][:] = 0
        st["waves"].clear()
        st["rings"].clear()
        st["call"] = 99
    beats = dt / s.span * (0 if f.freeze else 1)
    alive = min(1.0, 3 * f.energy)
    ring, floor = st["ring"], st["floor"]
    way = -1 if f.reverse else 1
    scene = (s.scene + 3 * (s.drops - 1)) % 4 if s.drops else -1
    calm = 1 - min(1.0, s.drive * 1.6)
    calling = s.since < CALLS  # the first bars of a drop belong to the big waves alone
    strong = (0.85 + 0.15 * s.storm) * (1 - calm)  # the bass horns leave the breakdown to the soloist
    st["rest"] = 0.0 if h.note else st["rest"] + beats
    solo = s.drops > 0 and s.drive > 0.6 and st["rest"] > 3  # the bass alone
    st["turn"] += way * beats / 16
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-dt / 0.06))
    st["bell"] *= np.exp(-beats / 0.5)
    st["pump"] *= np.exp(-beats / 0.55)

    # --- the bass horns, from the floor ------------------------------------------------
    if ear.beat and s.drive > 0.4:
        st["side"] = ear.beats % 2
        st["pump"][st["side"]] = 1.0
        if solo and not calling and st["side"] == 0:  # floor horns, thrown across and echoed in blue
            n = ear.beats // 2 * way * (1 if s.drops == 1 else 3)
            low = 0.95 if ear.beats // 2 % 2 else 0.80  # along the frame, where there are lights to hit
            blow(st, floor[n % 4], low, c["velvet"], 1.0, length=1.0, slim=1.1)
            blow(st, floor[(n + 2) % 4], low, c["velvet"], 1.0, length=1.0, slim=1.1)
            blow(st, ring[(n + 1) % 4], low, c["smoke"], 0.7, wait=0.75, length=0.6)
    duck = 1 - 0.3 * h.shine
    if calling:
        pass
    elif scene == 0:  # left and right trade places on the kick and the snare
        for k in range(2):
            v = st["pump"][k]
            if v > 0.03:
                corner = st["corners"][floor[2 * k + (ear.beats // 8) % 2]]
                along, on = wedge(p, corner * 1.1, unit([-corner[0], 1.5, -corner[2] * 0.2]), 0.36)
                on = on * (along < 1.2 + 3.4 * v)
                rgb += c["velvet"] * (on * v * strong * duck)[:, None]
    elif scene == 2:  # one gramophone horn in the middle, round once in two bars
        a = 4 * np.pi * st["turn"]
        aim = unit([np.cos(a), 0.45 * np.sin(a * 0.5), np.sin(a)])
        _, on = wedge(p, np.zeros(3, np.float32), aim, 1.35)
        _, inner = wedge(p, np.zeros(3, np.float32), aim, 0.80)
        _, core = wedge(p, np.zeros(3, np.float32), aim, 0.28)
        rgb += c["velvet"] * (on * (1 - inner) * (0.6 + 0.4 * ear.thump) * strong * duck)[:, None]
        rgb += c["brass"] * (core * st["pump"][0] * strong * duck)[:, None]  # the kick lights its throat
    elif scene == 3:  # a battle: two horns face to face, and the clash where they cross
        a, b = (ring[0], floor[2]) if ear.beats // 16 % 2 == 0 else (ring[1], floor[3])
        lean = 0.45 * np.sin(2 * np.pi * st["turn"] * 2)
        ca, cb = st["corners"][a], st["corners"][b]
        far, one = wedge(p, ca * 1.1, unit(-ca + [lean, 0.9 + lean, -lean]), 0.40)
        gone, two = wedge(p, cb * 1.1, unit(-cb + [lean, 0.6 + lean, -lean]), 0.40)
        one = one * (far < 1.5 + 3.7 * st["pump"][0])  # they reach out on the kick and pull back, at full colour
        two = two * (gone < 1.5 + 3.7 * st["pump"][1])
        both = one * two
        rgb += c["brass"] * (one * (1 - both) * 0.95 * strong * duck)[:, None]
        rgb += c["velvet"] * (two * (1 - both) * strong * duck)[:, None]
        rgb += c["hot"] * (both * (0.35 + 0.65 * ear.thump) * strong)[:, None]

    # --- the valves -----------------------------------------------------------------------
    if h.note:
        st["goal"] = FINGERS[int(np.clip(h.pitch * 6.99, 0, 6))].copy()
    elif not h.on and h.since > 0.6:
        st["goal"] = np.zeros(3)
    goal = st["goal"]
    if scene == 1 and not h.on:
        goal = np.eye(3)[ear.beats % 3] * (st["pump"].max() > 0.25)
    st["press"] += (goal - st["press"]) * (1 - np.exp(-dt / 0.035))
    valves = 0.75 * (scene < 0) + 1.0 * (scene == 1)
    if valves:
        valves *= alive * (1 - 0.8 * calm * (s.drops > 0))
        for i in range(3):
            down = st["press"][i]
            cap = 0.80 - 0.50 * down
            on = st["post"][i] * (np.abs(g.up - cap) < 0.10)
            rod = st["post"][i] * (g.up < cap - 0.10) * g.post
            rgb += (c["haze"] * (1 - down) * (0.6 if s.drops else 0.3) + c["brass"] * down) * (on * valves)[:, None]
            if s.drops:
                rgb += c["velvet"] * (rod * valves * ((0.45 if scene == 1 else 0.05) + 0.35 * st["bass"] * (scene == 1) + 0.2 * down))[:, None]

    # --- the trombones: one solid post, or two across from each other --------------------------
    st["gold"] += ((st["rest"] < 4) - st["gold"]) * (1 - np.exp(-beats / 0.5))
    if s.drops and scene != 1 and s.since > 4:  # scene 1 has the valves on the posts
        long = (ear.beats // 2 + np.arange(2)) % 2
        goal = 0.62 + 0.38 * long if calm < 0.5 else np.full(2, 0.6 + 0.4 * h.pitch)
        st["slide"] += (goal - st["slide"]) * (1 - np.exp(-beats / 0.18))
        first = way * (ear.beats // 8)
        tone = c["velvet"] + (c["brass"] - c["velvet"]) * (1.0 if calm > 0.5 else round(st["gold"]))
        for i in range(1 if calm > 0.5 else 2):
            on = st["post"][(first + 2 * i) % 4] & g.post
            reach = g.up if i == 0 else 1 - g.up
            end = st["slide"][i]
            rgb[on & (reach < end)] = tone * (0.85 * alive)
            rgb[on & (np.abs(reach - end + 0.05) < 0.05)] = c["hot"] * alive

    # --- the muted solo ---------------------------------------------------------------------
    if calm > 0.02:
        a = 0.9 * np.sin(2 * np.pi * st["turn"])
        corner = st["corners"][ring[3]]
        aim = unit([-corner[0] * np.cos(a) + a, -1.1 + 0.9 * np.cos(2.3 * a), -corner[2] * np.cos(a) - a])
        along, on = wedge(p, corner * 1.12, aim, 0.10 + 0.22 * h.level)
        puff = np.sin(9 * along - 2 * np.pi * st["turn"] * 8) > -0.2  # dashes that run down the beam
        on = np.flatnonzero(on * puff)
        rgb[on] += (c["smoke"] + (c["haze"] - c["smoke"]) * h.level) * (calm * alive * 0.8)
    rgb *= s.light

    # --- the trumpet and its echoes ------------------------------------------------------------
    if s.drop:
        st["blasts"].clear()
        st["waves"].clear()
        st["bell"][:] = 0
        st["call"] = -1
    battle = s.drops % 2 == 0
    cross = s.drops % 2 == 1 and s.drops > 1
    call = int(s.since)
    if calling and call > st["call"] and alive > 0.2:
        st["call"] = call
        turn = way * (call // (2 if battle else 4))
        gold = ring[(turn + 2) % 4]
        red = floor[turn % 4]  # straight across, through the middle of the cube
        new = [(gold, red, "brass"), (red, gold, "velvet")]
        if call % 2:
            new = []  # room for the wave to cross, or for the crash
        elif cross:  # they set off side by side and go through each other
            new = [(gold, None, "brass"), (floor[(turn + 1) % 4], None, "velvet")] if call % 4 == 0 else [
                (ring[turn % 4], None, "brass")]
        elif not battle:  # one calls, the other answers two beats later
            new = [new[call // 2 % 2]]
        for corner, foe, name in new:
            st["waves"].append({"corner": corner, "foe": foe if battle else None, "colour": c[name],
                                "gold": name == "brass", "big": call == 0, "alone": not battle and not cross, "flown": 0.0,
                                "age": s.since - call + (1.18 if call == 0 and not battle and not cross else 0.35)})
            st["bell"][corner] = 1.0
    if s.drop:
        pass
    elif h.note and alive > 0.2:
        for b in st["blasts"]:
            if b["held"]:
                b["held"], b["off"] = False, max(b["age"], 0.2)
        if s.drops or s.opened >= 32 and ear.beats // 8 != st.get("bar"):  # before the drop he strolls
            st["seat"] += way
        st["bar"] = ear.beats // 8
        # In the scenes with room for it, every other player stands on the floor and blows up
        row = floor if scene in (1, 3) and st["seat"] % 2 else ring
        corner = row[(st["seat"] * (1 if scene != 2 else 2) + st["seat"] // 4) % 4]
        tune = 0.25 + 0.75 * float(np.clip((h.pitch - 0.10) / 0.55, 0, 1))  # where this tune really lies
        duet = s.drops >= 2 and not calling and calm < 0.5
        slim = 0.2 if calling else 0.45 if not s.drops or calm > 0.5 else 0.8 if duet else 1.0
        blow(st, corner, tune, c["brass"], 1.0, slim=slim,
             echoes=0 if calling else 1 if duet or not s.drops else 2)
        if duet:
            blow(st, (floor if corner in ring else ring)[(st["seat"] + 2) % 4], 1 - tune, c["velvet"], 1.0, slim=slim)
    # In a breakdown each note, and every other beat of a long one, blows a ring of smoke
    st["puff"] += beats
    if calm > 0.5 and alive > 0.2 and h.on and (h.note and st["puff"] > 1 or st["puff"] > 2):
        st["puff"] = 0.0
        out = st["corners"][ring[(st["seat"] + st["seat"] // 4) % 4]]
        q = p - out
        along = q @ unit(-out * [1, 0.4 + h.pitch, 1])
        off = np.sqrt(np.maximum(np.einsum("ij,ij->i", q, q) - along * along, 0))
        st["rings"].append({"along": along, "off": off, "age": 0.0})  # it floats straight, so work it out once
        del st["rings"][:-5]
    for o in st["rings"]:
        o["age"] += beats
    st["rings"][:] = [o for o in st["rings"] if o["age"] < 6.5 and not s.drop]
    rgb_hero = np.zeros_like(rgb)
    smoke_rings(st, rgb_hero, c, 0.35 + 0.65 * calm)
    walls = {True: False, False: False}
    for w in st["waves"]:
        w["age"] += beats
        w["flown"] += beats
        body = wave(st, rgb_hero, w, (c["hot"], c["smoke"]))
        walls[w["gold"]] = walls[w["gold"]] | body
        if w["foe"] is not None and w["age"] > 1.3 and w["gold"]:
            # Where they met: a sheet standing across the cube, thinning as it cools
            apart = np.abs(st["reach"][w["corner"]] - st["reach"][w["foe"]])
            sheet = apart < 0.55 * max(0.0, 2.35 - w["age"])
            rgb_hero[sheet] = c["hot"]
    if cross and len(st["waves"]) > 1:
        rgb_hero[walls[True] & walls[False]] = c["hot"]
    st["waves"][:] = [w for w in st["waves"] if w["age"] < (2.35 if w["foe"] is not None else 2.6)]
    for b in list(st["blasts"]):
        was = b["age"]
        b["age"] += beats
        if b["held"] and (not h.on and b["age"] > 0.25 or b["age"] > (8 if calm > 0.5 else 4)):
            b["held"], b["off"] = False, b["age"]
            for e in range(b["echoes"]):  # the delay throws it to the next corners
                n = (ring if b["corner"] in ring else floor).index(b["corner"]) + way * (e + 1)
                blow(st, (ring if e else floor)[n % 4], b["pitch"], c["haze"] if e == 0 else c["smoke"],
                     0.60 - 0.22 * e, wait=0.75 * (e + 1), length=0.3)
        if b["age"] <= 0:
            continue
        if was <= 0:
            st["bell"][b["corner"]] = b["power"]
        front = b["age"] * SPEED
        tail = 0.0 if b["held"] or b["age"] < b["off"] else (b["age"] - b["off"]) * SPEED
        if tail > 4.8:
            b["power"] = 0.0  # it has flown out of the far side
            continue
        lights, along = b["lights"], b["along"]
        on = b["on"] * (along < front) * (along >= tail)
        lip = on * (along > front - 0.35)  # the front of the sound is the brightest
        glow = b["colour"] * (on * b["power"] * 0.85)[:, None]
        if b["power"] > 0.9:
            blaze = c["brass"] if b["colour"][1] < 0.3 else c["hot"]
            glow = np.maximum(glow, blaze * lip[:, None])
        rgb_hero[lights] = np.maximum(rgb_hero[lights], glow)
        if b["held"]:
            st["bell"][b["corner"]] = max(st["bell"][b["corner"]], 0.5 + 0.5 * h.level)
    st["blasts"][:] = [b for b in st["blasts"] if b["power"]]
    mouth = g.corner * st["bell"][g.near]
    rgb_hero = np.maximum(rgb_hero, c["hot"] * (mouth * 0.9)[:, None])
    shown = rgb_hero.max(axis=1, keepdims=True)
    rgb *= 1 - 0.8 * np.minimum(1, shown)
    rgb += rgb_hero * (s.hero_light**2 * alive)  # squared: really dark on the beat before a drop
