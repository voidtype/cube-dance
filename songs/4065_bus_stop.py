"""Waiting for the bus. One post with a round yellow sign on top, and a queue of coconut-white and turquoise people
along the kerb. Every toot, the next one leans right out to see if it's coming. Far off at the back, two headlamps
wobble along, vanish round a bend and come out nearer.

At the drop it pulls in, far too wide for the frame: yellow skirt, turquoise windows, blinding lamps. The doors fold
open from the middle, the queue hops in one by one, then the sign and the post, and it goes. After that the bus
drives round the frame itself: along the floor, looping the loop on the front face, and over the roof, a toot
lighting the next window, with a party stop in between where the passengers bounce on the four posts.
The second time there are two buses, chasing each other.
While the beat plays the whole street parties: white road markings rush by along the floor and yellow hazard stripes jump
up two posts on the kick, pink indicators drop down the other two on the snare, and a row of lit windows opens along the
roof as wide as the bass.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "We like to Party! (The Vengabus)", "artist": "Vengaboys", "bpm": 135.98, "seconds": 222}
SWATCHES = {"sign": "#ffd000", "coconut": "#fff4dc", "turquoise": "#00e0d0", "pink": "#ff2a8a", "lamp": "#fff0b0",
            "tail": "#ff1c10"}
QUEUE = 5
LONG = 1.55  # the bus, in edges


def setup(cube):
    x, y, z = cube.xyz.T
    round_ = np.select([(z >= np.abs(x)), (x >= np.abs(z)), (-z >= np.abs(x))],
                       [(x / 1.35 + 1) / 2, 1 + (1 - z / 1.35) / 2, 2 + (1 - x / 1.35) / 2], 3 + (z / 1.35 + 1) / 2) % 4
    up = cube.xyz01[:, 1]
    floor, roof = np.flatnonzero(up < 0.15), np.flatnonzero(up > 0.85)
    face = np.flatnonzero(z > 0.9)
    fx, fy = x[face] / 1.35, y[face] / 1.35
    loop = np.select([(-fy >= np.abs(fx)), (fx >= np.abs(fy)), (fy >= np.abs(fx))],
                     [(fx + 1) / 2, 1 + (fy + 1) / 2, 2 + (1 - fx) / 2], 3 + (1 - fy) / 2) % 4
    # Three roads: which lights, how far round, and whether it's the wheel side or the window side
    roads = [(floor, round_[floor], y[floor] < -1.16), (face, loop, np.maximum(np.abs(fx), np.abs(fy)) > 0.86),
             (roof, round_[roof], y[roof] < 1.16)]
    posts = []
    for n in range(4):
        i = np.flatnonzero((np.abs((round_ - n + 2) % 4 - 2) < 0.2) & (up > 0.13) & (up < 0.87))
        posts.append((i, up[i]))
    corner = np.array([1.2, 1.2, 1.2])
    far = np.linalg.norm(cube.xyz - corner, axis=1)
    sign = np.flatnonzero(far < 0.62)
    stem = np.flatnonzero((x > 1.24) & (z > 1.2) & (up > 0.03) & (far >= 0.62) & (far < 2.8))
    walk = []
    for part in (floor, roof):
        u = round_[part].astype(np.float32)
        walk.append((part, u, np.abs(u % 1 - 0.5), np.where(z[part] > 0, 1.0, 0.65).astype(np.float32)))
    return {"walk": walk, "front": z > 0.9, "road": 0.0, "stomp": 0.0, "blink": 0.0, "blinks": 0, "stomps": 0, "bass": 0.0,
            "hero": Hero("lead", 300, 1300), "score": Score(), "roads": [(a, b.astype(np.float32), c) for a, b, c in roads],
            "floor": floor, "fu": round_[floor].astype(np.float32), "fh": ((y[floor] + 1.33) / 0.36).astype(np.float32),
            "face": face, "fx": x[face], "fy": y[face], "posts": posts, "sign": sign, "far": far[sign], "stem": stem,
            "stem_up": up[stem], "lean": np.zeros(QUEUE), "n": 0, "toot": 0.0, "way": 0.0, "at": 0.0,
            "win": np.zeros(8), "party": np.zeros(4)}


def street(f, rgb, s, q, much, front=True):
    """Everybody else on the road, in whatever is still dark: as loud as the drums."""
    c, ear, beats = f.colour, q.ear, f.dt / q.span
    s["road"] += beats * (0.5 + 1.0 * ear.thump)
    if ear.kick:
        s["stomp"], s["stomps"] = 1.0, s["stomps"] + 1
    if ear.snap:
        s["blink"], s["blinks"] = 1.0, s["blinks"] + 1
    s["stomp"] *= np.exp(-beats / 0.75)
    s["blink"] *= np.exp(-beats / 0.75)
    s["bass"] += (ear.rumble - s["bass"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > s["bass"] else 0.12)))
    go = q.drive * min(1.0, 3 * f.energy) * much
    if q.drive < 0.3 or go < 0.02:
        return
    dark = rgb.max(axis=1) < 0.10
    if not front:
        dark &= ~s["front"]
    if not q.drops:
        dark &= s["front"]  # before the first bus, only the crowd's side of the street
    k, u, mid, near = s["walk"][0]
    mark = ((u * 5 + s["road"]) % 1 < 0.36) & dark[k]
    rgb[k] += c["coconut"] * (mark * near * (0.24 + 0.50 * s["stomp"]) * go)[:, None].astype(np.float32)
    k, u, mid, near = s["walk"][1]
    pane = (mid < 0.02 + 0.38 * s["bass"]) & ((u * 8 + 0.2) % 1 < 0.60) & dark[k]
    rgb[k] += c["turquoise"] * (pane * near * (0.28 + 0.55 * s["bass"]) * go)[:, None].astype(np.float32)
    for n, (i, up) in enumerate(s["posts"]):
        near = 1.0 if n < 2 else 0.65
        if (n + s["stomps"]) % 2:
            on = (up < 0.13 + 0.80 * s["stomp"]) & ((up * 7 - s["road"]) % 1 < 0.45) & dark[i]
            rgb[i[on]] += c["sign"] * (near * (0.35 + 0.50 * s["stomp"]) * go)
        if (n + s["blinks"]) % 2:
            on = (up > 0.90 - 0.62 * s["blink"]) & dark[i] & (rgb[i].max(axis=1) < 0.10)
            rgb[i[on]] += c["pink"] * (near * (0.35 + 0.60 * s["blink"]) * go)


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    q = s["score"].follow(f, h)
    ear, beats, since = q.ear, f.dt / q.span, q.since
    alive = min(1.0, 3 * f.energy)
    if h.note:
        s["n"] += 1
        s["toot"] = 1.0
        s["lean"][s["n"] % QUEUE] = 1.0
        s["win"][s["n"] % 5] = 1.0
        s["party"][(1, 0, 2, 3)[s["n"] // 2 % 4]] = 1.0
    if q.drop:
        s["at"] = 4.0
    s["toot"] *= np.exp(-beats / 0.6)
    s["lean"] *= np.exp(-beats / 0.9)
    s["win"] *= np.exp(-beats / 0.8)
    s["party"] *= np.exp(-beats / 0.7)
    white, colours = c["coconut"], (c["coconut"], c["turquoise"])
    hero = alive * q.hero_light

    def person(u, lean, tone, bright, wide=0.045):
        """One of the queue: a short bar standing on the kerb, tilted along it."""
        on = np.abs(s["fu"] - u - lean * s["fh"]) < wide * f.size
        k = s["floor"][on]
        rgb[k] = np.maximum(rgb[k], tone * min(1.2, bright))

    riding = q.drops > 0 and (since < 32 or q.drive > 0.5)
    if not riding:
        # --- the bus stop ------------------------------------------------------------
        world = alive * q.light
        hum = 0.75 + 0.25 * ear.thump
        rim = s["far"] > 0.40
        rgb[s["sign"]] += c["sign"] * (np.where(rim, 0.85, 0.28) * hum * world)[:, None]
        rgb[s["stem"]] += c["sign"] * (0.13 * world)
        # The headlamps: a bar's worth of road at a time, gone while they're behind the bend
        s["way"] = (s["way"] + beats / 40) % 1.0
        w = s["way"]
        u = 2.12 + 1.70 * w + 0.03 * np.sin(2.1 * np.pi * w * 9)
        if abs(u - 3.0) > 0.17:
            apart, size = 0.05 + 0.13 * w, 0.018 + 0.035 * w + 0.03 * s["toot"]
            for side in (-1, 1):
                on = np.abs(s["fu"] - u - side * apart) < size
                rgb[s["floor"][on]] += c["lamp"] * ((0.55 + 0.5 * s["toot"]) * hero)
        # The queue. Those behind lean out further than those in front.
        for i in range(QUEUE):
            out = s["lean"][i]
            nudge = 0.05 * ear.thump * ((ear.beats + i) % 2)
            u = 1.20 + 0.155 * i
            person(u, -(0.02 + nudge + (0.08 + 0.035 * i) * out), colours[i % 2], (0.30 + 0.85 * out) * hero)
        street(f, rgb, s, q, 0.95 * q.light)
        return

    shut = 16.0
    if since < shut:
        # --- it pulls in, far too wide -------------------------------------------------
        k, x, y = s["face"], s["fx"], s["fy"]
        t = min(1.0, since / 1.1)
        nose = 1.6 - 3.2 * (1 - (1 - t) ** 2)          # from the right, braking hard
        gone = max(0.0, since - 14.6) / 1.4
        rear = 1.6 - 3.4 * gone**2
        door = np.clip((since - 4) / 1.5, 0, 1) - np.clip((since - 13) / 1.0, 0, 1)
        rock = 0.05 * np.exp(-since / 2) * np.sin(2 * np.pi * since)
        body = (x > nose) & (x < rear) & (np.abs(x) > 1.02 * door)
        high = y > 0.8
        low = y < -0.8
        pane = np.abs((x + rock) / 0.52 % 1.0 - 0.5) < 0.36
        thump = 0.55 + 0.35 * ear.thump
        rgb[k] += c["turquoise"] * (body * high * pane * thump)[:, None]
        rgb[k] += c["sign"] * (body * ~high * np.where(low, 0.9, 0.62) * thump)[:, None]
        if since < 1.2:                                  # what its lamps light up before it's there
            beam = (x <= nose) * ((x * 3 + y * 3 + 2 * since) % 1 < 0.55) * np.clip(1.0 - 0.15 * (nose - x), 0, 1)
            rgb[k] += c["lamp"] * (0.75 * beam * min(1.0, (1.2 - since) * 4))[:, None]
        if since < 3:                                    # the lamps, full in the face
            rgb[k] += c["lamp"] * ((np.abs(x - nose - 0.18) < 0.18) * 1.2 * np.clip(3 - since, 0, 1))[:, None]
        if door > 0.05:                                  # folded doors, and the light inside
            leaf = (np.abs(np.abs(x) - 1.02 * door) < 0.07) & (high | low)
            rgb[k] += c["coconut"] * (0.9 * leaf)[:, None]
            rgb[k] += c["pink"] * ((np.abs(x) < 1.0 * door - 0.05) * low * 0.16)[:, None]
        # All aboard: the queue, then the sign, then the post
        for i in range(QUEUE):
            go = np.clip((since - 5.5 - 0.9 * i) / 2.4, 0, 1)
            if go < 1:
                hop = np.floor(go * 6) / 6 + np.clip((go * 6 % 1) * 2 - 1, 0, 1) / 6
                u = 1.20 + 0.155 * i
                person(u + (0.5 - u) * hop, -0.06, colours[i % 2], 0.7 + 0.5 * s["lean"][i], 0.05)
        drop = np.clip((since - 10) / 2.5, 0, 1)
        if drop < 1:
            i, up = s["posts"][1]
            if drop < 0.05:
                rgb[s["sign"]] = c["sign"] * np.where(s["far"] > 0.40, 1.0, 0.3)[:, None].astype(np.float32)
            else:
                rgb[i] = np.maximum(rgb[i], (np.abs(up - 0.9 * (1 - drop**2)) < 0.11)[:, None] * c["sign"])
        if s["toot"] > 0.05 and since > 3:               # it toots while it waits
            lamps = low & (np.abs(np.abs(x) - 1.18) < 0.17)
            rgb[k] = np.maximum(rgb[k], c["lamp"] * (lamps * s["toot"] * 1.1)[:, None])
        street(f, rgb, s, q, 0.9, front=False)
        rgb *= alive
        return

    # --- and off it goes ----------------------------------------------------------------
    act = q.scene % 4
    if act == 2:
        # Party stop: four passengers bounce on the posts, by turns
        phase = float(f.audio.beat)
        tones = (c["turquoise"], c["pink"], c["sign"], c["coconut"])
        for n, (i, up) in enumerate(s["posts"]):
            mine = (ear.beats + n) % 2
            jump = abs(np.sin(np.pi * phase)) * (0.52 if mine else 0.16)
            tall = 0.13 + 0.05 * s["party"][n]
            on = np.abs(up - 0.28 - jump) < tall
            rgb[i[on]] += (tones[n] + white * 0.5 * s["party"][n]) * ((0.42 + 0.7 * s["party"][n]) * hero)
        # and a dance floor of four tiles, two at a time
        tile = (np.floor(s["fu"] * 2 + ear.beats).astype(int) % 4 == 0) & (np.abs(s["fu"] * 2 % 1 - 0.5) < 0.42)
        rgb[s["floor"][tile]] += c["pink"] * (0.10 + 0.40 * ear.thump) * alive
        street(f, rgb, s, q, 0.9)
        return
    road, u, wheels = s["roads"][(0, 1, 0, 2)[act]]
    s["at"] = (s["at"] - beats * (0.26 + 0.22 * ear.thump)) % 4  # it lurches with the kick
    two = q.drops >= 2
    for bus in range(2 if two else 1):
        behind = (u - s["at"] + 2 * bus) % 4 * np.float32(1)
        body = behind < LONG
        pane = behind / 0.27
        which = pane.astype(int)
        glass = body & ~wheels & (pane % 1 > 0.20) & (which < 5) & (behind > 0.13)
        paint, window = (c["sign"], c["turquoise"]) if bus == 0 else (c["pink"], c["coconut"])
        arch = np.abs(np.abs(behind - LONG / 2) - 0.48) > 0.10
        skirt = body & wheels & arch
        rgb[road] += paint * (skirt * (0.40 + 0.40 * ear.thump) * alive)[:, None]
        lit = s["win"][np.minimum(which, 7)]
        rgb[road] += window * (glass * (0.20 + 0.9 * lit) * hero)[:, None] + white * (glass * 0.55 * lit * hero)[:, None]
        lamp = (behind < 0.10) | (behind > 4 - 0.62 * s["toot"]) & (s["toot"] > 0.15)
        rgb[road] += c["lamp"] * (lamp * (0.55 + 0.6 * s["toot"]) * hero)[:, None]
        rgb[road] += c["tail"] * ((np.abs(behind - LONG - 0.03) < 0.045) * 0.8 * alive)[:, None]
        if act != 1:  # street lamps go by
            for n, (i, up) in enumerate(s["posts"]):
                past = (n - s["at"] + 2 * bus) % 4
                if past < 0.9:
                    end = np.abs(up - (0.78 if act == 0 else 0.22)) < 0.10
                    rgb[i[end]] += c["turquoise"] * (0.8 * (1 - past / 0.9) * alive)
    street(f, rgb, s, q, 1.0)
