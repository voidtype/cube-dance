"""A spirograph. The top square is the big toothed ring, and a small toothed wheel rolls round inside it.
Its pen, a white point, goes once round the cube a bar and leaves one fine magenta loop, a tilted ring. Each
bar's loop is turned an eighth from the last, so eight bars build a neat flower; then the page is wiped.

Until the drop there is no turquoise at all. Then the wheel jumps its teeth and a hard turquoise frame snaps on,
full-length posts and floor, and is struck again every eight beats on another side. From it the pen flies off in
dead straight lines, one for each stab of the synth, each just grazing the circle the flower sits in, so they
pile up into a fence round it: upright first, then on its side, then the other side.
In the second drop all the posts burst at once, crossing pairs of them are struck every four beats with white
tips shooting up, the lines come in parallel pairs and the whole fence turns with the kick."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Tangents", "artist": "Culture Shock", "bpm": 174, "seconds": 254}
SWATCHES = {"loop": "#ff1493", "line": "#00f0d8", "pen": "#ffffff", "wheel": "#7a3cff"}
PETALS, TURN = 8, 3          # each loop is three eighths on, so neighbours never sit side by side
LINES = 5


def visit(f):
    """Which chorus of the song this is, if the deck knows: a jump into the last one still gets the last one's look."""
    song, count, was = f.track, 0, False
    if song and song.elapsed is not None:
        for part in song.phrases:
            if part.time > song.elapsed + 0.2:
                break
            count, was = count + (part.kind == "chorus" and not was), part.kind == "chorus"
    return count


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    x, y, z = p.T
    th = np.arctan2(z, x)
    loops = []
    for i in range(PETALS):
        a = TAU * i * TURN / PETALS
        away = 0.70 * y - 0.72 * (x * np.cos(a) + z * np.sin(a))
        loops.append(np.clip(1.6 - np.abs(away) / 0.032, 0, 1))
    top = (y > 0.95)
    # the frame: posts by corner in the order you'd walk round, and the floor side after each
    skin = np.maximum(np.abs(x), np.abs(z)) > 1.31   # only the outside strips, so there's dark between them
    post = [np.flatnonzero((x * a > 0.93) & (z * b > 0.93) & skin) for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    low = [np.flatnonzero((y < -0.93) & (q > 1.31) & (np.abs(w) < 0.93)) for q, w in ((z, x), (x, z), (-z, x), (-x, z))]
    return {"post": post, "low": low, "hero": Hero("stab"), "score": Score(), "at": Place(cube), "p": p,
            "around": (th / TAU % 1.0).astype(np.float32), "loops": np.array(loops, np.float32), "on": [np.flatnonzero(v) for v in loops],
            "teeth": (top & (np.maximum(np.abs(x), np.abs(z)) > 1.24)).astype(np.float32),
            "comb": (np.where(np.abs(x) > np.abs(z), z, x) / 0.26 % 1.0 < 0.45).astype(np.float32), "top": top,
            "go": 0.0, "lines": [], "shot": 0, "wipe": 0.0, "fence": 0.0, "kick": 0.0, "wild": 0.0, "flash": 0.0}


def render(f, rgb):
    s_, c = f.state, f.colour
    h, p = s_["hero"], s_["p"]
    s = s_["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        s_["lines"].clear()
        s_["go"] = s_["wild"] = s_["fence"] = 0.0
    if s.drop:
        s_["lines"].clear()
        s_.update(wild=1.0, fence=0.0)
    if ear.beat:
        s_["kick"] = 1.0
    s_["kick"] *= np.exp(-beats / 0.4)
    storm = s.storm if s.drops else 0.6 * s.storm
    second = s.drops >= 2 or visit(f) >= 2
    free = s.drops > 0 and s.storm > 0.7         # the chorus: the only place turquoise is allowed
    s_["flash"] = 1.0 if h.note else s_["flash"] * np.exp(-beats / 0.3)

    # --- the flower. The pen is the clock: a loop a bar, eight loops a page.
    s_["go"] = (s_["go"] + way * beats / 4 * (0.0 if alive < 0.05 else 1.0)) % (2 * PETALS)
    go = s_["go"]
    n, at = int(go) % PETALS, float(go % 1.0)
    page = go < PETALS                           # draw for eight bars, then unpick it, oldest first
    done = [(0.42 + 0.10 * (i % 2)) * (i < n if page else i > n) for i in range(PETALS)]
    ink = np.asarray(done, np.float32) @ s_["loops"]
    now = s_["on"][n]                            # the loop under the pen
    turn = s_["around"][now]
    fresh = np.exp(-((at - turn) % 1.0) / 0.12)
    ink[now] += s_["loops"][n][now] * (((turn < at) == page) * (0.42 + 0.9 * fresh + 0.5 * s_["flash"]))
    calm = 1 - s.drive
    rgb += c["loop"] * (np.minimum(ink, 1.3) * alive * (0.62 + 0.38 * calm + 0.35 * s_["kick"] * s.drive) * (1 - 0.72 * storm * (s.drops > 0))).astype(np.float32)[:, None]

    # --- the ring's teeth and the wheel that rolls in them. At the drop it skids.
    s_["wild"] *= np.exp(-beats / 6)
    skid = s_["wild"] * np.sin(go * TAU * 3)
    a = TAU * (at + 0.5 * skid)
    wx, wz = float(0.92 * np.cos(a)), float(0.92 * np.sin(a))
    dx, dz = p[:, 0] - wx, p[:, 2] - wz
    near = np.flatnonzero(s_["top"] & (dx * dx + dz * dz < 0.62**2))
    cogs = np.sin(9 * np.arctan2(dz[near], dx[near]) + a * 9 * 2) > 0
    rgb += c["wheel"] * (s_["teeth"] * s_["comb"] * 0.34 * alive * (1 - 0.8 * storm))[:, None]
    rgb[near] += c["wheel"] * (cogs * (0.95 * alive * (1 - 0.4 * storm))).astype(np.float32)[:, None]

    # --- the pen, on the loop it's drawing
    b = TAU * n * TURN / PETALS
    px, pz = float(np.cos(TAU * at)), float(np.sin(TAU * at))
    out = 1.30 / max(abs(px), abs(pz))
    high = float(np.clip(1.03 * out * np.cos(TAU * at - b), -1.3, 1.3))
    gap = np.square(p[:, 0] - px * out) + np.square(p[:, 1] - high) + np.square(p[:, 2] - pz * out)
    rgb += c["pen"] * (np.clip(1.5 - gap / 0.05, 0, 1) * alive * (1 - storm))[:, None]
    rgb *= s.light * (1 - 0.35 * h.shine * storm)

    # --- the tangents: the hero. Upright planes that touch a circle, so on the frame they're dead straight.
    s_["fence"] += way * beats * TAU / 64 * (0.6 + 2.2 * s_["kick"]) * second
    if h.note and free or s.drop:
        keep = LINES
        for k in range(2 if s.drop else 1):              # on the drop, two at once
            s_["shot"] += 6 if s.drop else 1
            k = s_["shot"]
            s_["lines"] = s_["lines"][-(keep - 1):] + [[0.0, TAU * (k * 3 % 8) / 8 + 0.21, k % 2 * 2 - 1]]
    lying = s.scene % 3 if storm > 0.3 else 0    # which way the circle faces
    u, v = ((0, 2), (0, 1), (2, 1))[lying]
    pu, pv = p[:, u], p[:, v]
    big = 1.12                                   # the circle: a post is grazed as a line swings by it
    bar = np.zeros(len(p), np.float32)
    tip = np.zeros(len(p), np.float32)
    for i, one in enumerate(s_["lines"]):
        one[0] += beats
        old = one[0]
        fade = float(np.exp(-max(0.0, old - 1.0) / 1.7))
        if fade < 0.04:
            continue
        ca, sa = float(np.cos(one[1] + s_["fence"])), float(np.sin(one[1] + s_["fence"]))
        off = pu * ca + pv * sa - big
        along = (pv * ca - pu * sa) * one[2]
        head = -2.0 + 9.0 * old                  # crosses in half a beat
        line = np.clip(1.5 - np.abs(off) / 0.085, 0, 1)
        if second:
            line = np.maximum(line, np.clip(1.5 - np.abs(off + 2 * big) / 0.085, 0, 1))
        line = line * (along < head)
        np.maximum(bar, line * fade, out=bar)
        if old < 0.6:
            np.maximum(tip, line * (along > head - 0.7), out=tip)
    loud = alive * s.hero_light * (0.30 + 0.80 * storm)
    rgb += c["line"] * (bar * float(loud * (0.75 + 0.45 * h.level)))[:, None]
    rgb += c["pen"] * (tip * loud * 0.9)[:, None]

    # --- the frame, struck like the ring itself. All of it on the drop, then a side at a time.
    if free and s.since < 900:
        gap = 4 if second else 8
        turn, old = int(s.since // gap), s.since % gap
        glow = float(np.exp(-max(0.0, old - (2.5 if turn == 0 else 1.0)) / (1.2 if second else 2.5)))
        if turn == 0:
            sides = s_["post"] if second else s_["post"][:3] + s_["low"][:2]
        elif second:
            sides = [s_["post"][turn % 2], s_["post"][turn % 2 + 2]]
        else:                                    # one face: two posts and the floor between them
            k = turn % 4
            sides = [s_["post"][k], s_["post"][(k + 1) % 4], s_["low"][k]]
        if glow > 0.04:
            loud = np.float32(alive * s.hero_light * glow)
            for on in sides:
                rgb[on] = np.maximum(rgb[on], c["line"] * loud)
        if second and old < 1.6:                 # the white tips, up from the floor
            high = -1.4 + 2.9 * old / 1.2
            for on in sides:
                tip = on[np.abs(p[on, 1] - high) < 0.22]
                rgb[tip] = c["pen"] * np.float32(alive * s.hero_light)
