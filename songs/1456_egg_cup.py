"""A boiled egg at breakfast. A duck-egg blue cup stands on the floor with a bright rim, and in it a cream egg,
speckled, its dome just touching the middle of each top edge. A silver spoon taps it on every other beat, a
different place each time, and each tap leaves a small crooked crack with orange showing through. The cracks
stay, and lengthen as the drop comes near. After the opening only one line of the shell is left over the cup.

The drop takes the top clean off: the cream slides away sideways and tumbles down one side, and thick orange
yolk wells over the rim, heaving with the bass and running down the posts in fat slow drips, each strand at its
own pace. Toast fingers plunge in from above, left, right, left, one whole post at a time, on the bass notes.
In later drops the cube goes nearly black for a beat, then the egg splits from the crown: solid yolk pours down
all four posts at once and floods the cup, and the toast comes in pairs. When it goes quiet there's a new egg."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Egg Cup", "artist": "Cursa", "bpm": 174, "seconds": 334}
SWATCHES = {"cup": "#38c8d8", "shell": "#ffe2b8", "yolk": "#ff7a00", "toast": "#ffc060", "crust": "#7a2800",
            "spoon": "#e8f2ff"}
RIM = -0.62
CRACKS = 12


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
    rng = cube.rng
    outer = np.maximum(np.maximum(np.abs(x), np.abs(y)), np.abs(z)) > 1.31
    egg = np.sqrt((x * x + z * z) / 1.90**2 + np.square(y + 0.1) / 2.22**2)
    speck = rng.random(cube.n) > 0.90
    dome = (egg < 1) & (y > RIM + 0.05) & outer
    # taps land on the dome: the middles of the top edges, and the posts just above the cup
    spots = np.array([[0.1, 1.3, 1.3], [1.25, -0.05, 1.25], [1.3, 1.3, -0.1], [-1.25, 0.1, 1.25],
                      [-0.35, 1.3, 1.3], [1.25, 0.25, 1.25], [1.3, 1.3, 0.4], [-0.1, 1.3, -1.3],
                      [0.5, 1.3, 1.3], [1.25, -0.3, -1.25], [-1.3, 1.3, 0.2], [-1.25, -0.2, -1.25]], np.float32)
    cracks = []
    for spot in spots:
        d = p - spot
        far = np.sqrt(np.square(d).sum(1))
        along = d[:, 1] if abs(spot[1]) < 1 else d[:, 0] if abs(spot[2]) > 1.2 and abs(spot[0]) < 1 else d[:, 2]
        across = d.sum(1) - along
        # a zigzag in and out over the strands, wandering off along the frame
        zig = np.abs((along / 0.22 + rng.random()) % 1.0 - 0.5) * 0.9 - 0.22
        on = np.flatnonzero((np.abs(across - zig) < 0.11) & (far < 1.1) & (egg < 1.12) & (y > RIM))
        cracks.append((on, far[on]))
    post = (x > 0) * 2 + (z > 0)                 # which corner post, from above
    is_post = (np.abs(x) > 0.93) & (np.abs(z) > 0.93)
    top = np.flatnonzero(y > 0.93)
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "p": p, "outer": outer,
            "dome": np.flatnonzero(dome), "speck": np.where(speck, 0.0, 1.0)[dome].astype(np.float32),
            "edge": np.clip((egg[dome] - 0.93) / 0.03, 0, 1).astype(np.float32),
            "cup": np.flatnonzero((y < RIM) & outer), "lip": np.flatnonzero(np.abs(y - RIM) < 0.06),
            "spots": spots, "cracks": cracks, "top": top, "ring": Place(cube).around[top],
            "posts": [np.flatnonzero(is_post & (post == i)) for i in (1, 3, 0, 2)],
            "drop_on": np.flatnonzero(is_post), "tap": 0, "made": 0, "open": 0.0, "hit": 0.0, "level": 0.0,
            "run": np.zeros(len(cube.runs) + 1, np.float32), "ooze": 0.0, "gone": 99.0, "was": True, "bare": 0.0,
            "line": ((np.abs(y) > 1.25) & (z > 1.2))[dome].astype(np.float32), "fingers": [], "turn": 0, "glow": 0.0}


def render(f, rgb):
    s_, c = f.state, f.colour
    h, g, p = s_["hero"], s_["at"], s_["p"]
    s = s_["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else 1
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        s_["fingers"].clear()
        s_.update(open=0.0, made=0, ooze=0.0, level=0.0)
    # A chorus the ears let slip by still has to crack it: go by the deck's as well
    song = f.track if f.track and f.track.phrase else None
    chorus = bool(song and song.phrase.kind == "chorus")
    came = chorus and not s_["was"] and alive > 0.3
    s_["was"] = chorus
    s_["gone"] = min(999.0, s_["gone"] + beats)
    hit = (s.drop or came) and not (s_["open"] and s_["gone"] < 8)
    if hit:
        s_["open"], s_["ooze"], s_["gone"] = 1.0, 0.0, 0.0
        s_["fingers"].clear()
    elif chorus and not s_["open"] and s.storm > 0.85 and s.calm == 0 and s.since > 40:
        s_["open"], s_["gone"] = 1.0, 16.0       # joined halfway through one: it's been open a while
    if s.calm > 10 and s_["open"] and s_["gone"] > 8:               # quiet: somebody boils another
        s_["open"], s_["made"] = 0.0, 0
    whole = s_["open"] == 0
    second = s.drops >= 2 or visit(f) >= 2
    gone = s_["gone"]
    dark = 1.0 if gone < 16 else s.light         # a landing is never held back by the fade
    dark = 0.03 if s.togo < 1.5 else dark        # the held breath
    hero_dark = 1.0 if gone < 16 else s.hero_light
    s_["glow"] += (h.level - s_["glow"]) * (1 - np.exp(-beats / 0.25))
    glow = float(s_["glow"])
    y = p[:, 1]

    # --- the cup
    s_["level"] += ((0.0 if whole or not second else 1.0 if gone < 14 else 0.45) - s_["level"]) * (1 - np.exp(-beats / 1.6))
    cup, lip = s_["cup"], s_["lip"]
    body = np.float32((0.20 + 0.22 * ear.thump * s.drive) * alive)
    # once it's open only the cup's upper line stays blue: the dark under it is where the yolk goes
    rgb[cup] += c["cup"] * (body if whole else (y[cup] > -1.1) * body * 1.5)[..., None]
    rgb[lip] += c["cup"] * np.float32(0.95 * alive)

    if whole:
        # --- the egg
        dome = s_["dome"]
        # past the opening it's only a line across the crown, so the drops have room
        past = s.opened >= 64 or s.drops > 0 or bool(song and song.phrase.kind != "intro")
        s_["bare"] += (float(past) - s_["bare"]) * (1 - np.exp(-beats / 4))
        warm = 0.17 + 0.13 * h.level + 0.10 * (1 - s.drive)
        rgb[dome] += c["shell"] * (s_["speck"] * ((warm + 0.45 * s_["edge"]) * (1 - s_["bare"]) + 0.75 * s_["bare"] * s_["line"]) * alive).astype(np.float32)[:, None]
        rgb *= np.float32(dark)
        # --- the spoon, on every other beat. It swings back in between.
        if ear.beat:
            s_["tap"] += 1
            if s_["tap"] % 2 == 0 and alive > 0.1:
                s_["hit"] = 0.0
                s_["made"] += 1
        s_["hit"] += beats
        made = s_["made"]
        near = float(np.clip(1 - s.togo / 32, 0, 1))
        first = max(0, made - (2 + int(3 * (1 - s_["bare"]) + 4 * near)))   # old cracks close as new ones come, fewer near the start
        for i in range(first, made):
            on, far = s_["cracks"][i % CRACKS]
            new = i == made - 1
            reach = (0.42 + 0.7 * near) * (min(1.0, s_["hit"] / 0.35) if new else 1.0)
            fresh = float(np.exp(-s_["hit"] / 0.5)) if new else 0.0
            tone = c["yolk"] * (0.55 + 0.45 * glow + 0.3 * near) + c["spoon"] * fresh
            rgb[on] += tone * ((far < reach) * np.float32(alive * (dark if s.togo < 1.5 else max(s.light, s.hero_light))))[:, None]
        if made:
            swing = s_["hit"] if s_["hit"] < 1 else max(0.0, 2 - s_["hit"])
            gone = 0.0 if s_["hit"] < 0.12 else min(1.0, swing) ** 0.8
            spot = s_["spots"][(made - (s_["hit"] < 1)) % CRACKS]
            pull = spot * (1 + 0.0 * gone) + np.array([0.0, 0.55 * gone if spot[1] < 1 else 0.0, 0.0], np.float32)
            if spot[1] > 1:                      # it draws back along the edge it tapped
                pull[0 if abs(spot[0]) < 1 else 2] += 0.75 * gone
            gap = np.square(p - pull).sum(1)
            bowl = (gap < (0.30 - 0.12 * gone) ** 2).astype(np.float32)
            rgb += c["spoon"] * (bowl * np.float32((0.35 + 0.9 * np.exp(-s_["hit"] / 0.3)) * alive * dark))[:, None]
        return

    # --- the yolk. It heaves with the bass and never lies still.
    s_["ooze"] += way * beats * (0.35 + 1.1 * glow)
    ooze = float(s_["ooze"])
    top, ring = s_["top"], s_["ring"]
    lump = (np.sin(TAU * (3 * ring - 0.045 * ooze)) + np.sin(TAU * (5 * ring + 0.07 * ooze) + 1) + 0.8 * np.sin(TAU * (2 * ring + 0.03 * ooze)))
    full = 1.6 - 2.2 * min(1.0, gone / 6) + 1.5 * glow - (0.9 if second else 0.35) * min(1.0, gone / 2)  # all of it at first, then blobs that swell on a note
    if gone < 1.2:                                          # the top slides off to the right and uncovers it
        cut = p[top, 0] < -1.45 + 2.9 * gone / 1.0
    else:
        cut = np.ones(len(top), bool)
    blob = (lump > -full) & cut
    skin = blob & (lump < -full + 0.55)
    rgb[top] += (c["yolk"] * (blob * np.float32(0.42 + 0.55 * glow))[:, None] + c["toast"] * (skin * np.float32(0.35))[:, None])
    # drips: every strand of every post at its own pace, a fat bright head and a thinning tail
    dn, lane = s_["drop_on"], g.lane[s_["drop_on"]]
    down = (1.33 - y[dn]) / 2.66
    fall = (ooze * 0.055 * (0.6 + 0.8 * lane) + lane * 0.75 * min(1.0, gone / 8)) % 1.35
    behind = fall - down
    head = (behind > 0) & (behind < 0.10)
    tail = (behind > 0) & (behind < 0.42)
    few = lane < 0.72
    rgb[dn] += c["yolk"] * ((head * 0.95 + tail * np.clip(0.5 - behind, 0, 1) * 0.8) * few).astype(np.float32)[:, None]
    if second and gone < 9:                      # it lets go all at once, solid, then runs out from the top
        front, back = 0.35 + gone / 0.9, max(0.0, gone - 2.5) / 4
        solid = (down < front) & (down > back)
        rgb[dn[solid]] = c["yolk"]
        lead = solid & (down > front - 0.06)
        rgb[dn[lead]] = c["toast"]
    if s_["level"] > 0.01:                       # it fills the cup from the floor
        fill = y[cup] < -1.36 + (RIM + 1.36) * s_["level"]
        rgb[cup] += (c["yolk"] * (0.95 if gone < 14 else 0.6) - rgb[cup]) * fill[:, None]
    # the shell's top: still whole, sliding off, then falling down the right side
    if gone < 1.0:
        lid = p[top, 0] > -1.45 + 2.9 * gone + 0.08
        rgb[top] += c["shell"] * (lid * np.float32(0.95))[:, None]
    elif gone < 3.0:
        at = 1.2 - 2.9 * ((gone - 1) / 2) ** 1.7
        lid = (np.abs(y - at - 0.25 * p[:, 2] * (gone - 1)) < 0.22) & (p[:, 0] > 0.9)
        rgb += c["shell"] * (lid * np.float32(1.0))[:, None]
    rgb *= np.float32(alive * dark * (1 - (0.25 * h.shine if gone > 6 else 0)))

    # --- the toast: the hero. One post each, in from above, left, right, left.
    if h.note or hit or ear.snap and h.since > 0.8 * s.span:
        last = s_["fingers"][-1][0] if s_["fingers"] else 9.0
        if last > 0.45:
            k = s_["turn"]
            s_["turn"] += 1
            s_["fingers"] = s_["fingers"][-3:] + [[0.0, (0, 1, 2, 3)[k % 4], 0.35 + 0.65 * h.level]]
            if second:                           # with a partner across the cube
                s_["fingers"].append([0.0, (3, 2, 1, 0)[k % 4], 0.8])
    for one in s_["fingers"]:
        one[0] += beats
        old = one[0]
        if old > 1.8:
            continue
        deep = min(1.0, old / 0.16) if old < 0.7 else max(0.0, 1 - (old - 0.7) / 1.1) ** 1.5
        end = 1.40 - 2.15 * deep * one[2]
        on = s_["posts"][one[1]]
        py = y[on]
        body = py > end
        tip = body & (py < end + 0.30)           # the dipped end
        crust = ~s_["outer"][on]
        loud = np.float32(alive * hero_dark)
        rgb[on] *= (1 - body * 0.9).astype(np.float32)[:, None]
        rgb[on] += c["toast"] * ((body & ~tip & ~crust) * loud)[:, None] + c["crust"] * ((body & ~tip & crust) * loud)[:, None]
        rgb[on] += (c["yolk"] + 0.35 * c["spoon"]) * (tip * loud)[:, None]
    s_["fingers"] = [v for v in s_["fingers"] if v[0] < 1.8]
