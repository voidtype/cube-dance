"""An acid house smiley, dissolving. The cube wears the face: two top corners are the eyes, and the
bottom edge is a mouth that tears open and curls up the posts. Its outline is eaten into holes and
runs down the posts as heavy drips.

The 303 is the hero. Its square wave is wrapped round the frame (up a post, along the top, down a
post, along the bottom) and a white-hot squiggle is pushed through it, a shove for every note. As
the filter opens the squiggle is chopped finer. The intro is one drip at a time. In a breakdown the
face is only its eyes, half shut, weeping over a violet pool. At the drop the grin rips open from
the middle. Every drop lands as one solid stamp for a beat (the whole smile, the whole head in its
pool, or a snapped wave), goes black, and only then starts to move. Later drops turn the face on its head, drown it in a sloshing bath, or run two square
waves against each other, sparking violet where they cross.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, turned

API = 1
SONG = {"title": "That Acid - Dimension & Subsonic Remix", "artist": "Marie Vaunt, Dimension, Subsonic",
        "bpm": 174, "seconds": 175}
SWATCHES = {"smiley": "#ffd800", "acid": "#66ff00", "hot": "#f4ffb0", "pool": "#6a00ff"}
KNOBS = {"squiggle": Knob(1.0, 0, 1.5), "melt": Knob(1.0, 0.2, 2.0)}
PADS = {"grin": Pad("fire", "smiley"), "drip": Pad("fire", "acid")}
WAVE = (0, 2, 6, 4, 5, 7, 3, 1)      # the square wave: up, over, down, along...
OTHER = (0, 2, 3, 1, 5, 7, 6, 4)     # the same wave on the rails the first one skips
# What a drop shows, eight bars at a time. Each new drop starts one further on, face reversed.
ACTS = ("grin", "bath", "wave")


def wrap(cube, loop):
    """How far along the wave each light is, 0 to 8, or -99 if the wave doesn't go there."""
    at = np.full(cube.n, -99.0, np.float32)
    for i, a in enumerate(loop):
        idx, along = cube.route(a, loop[(i + 1) % 8])
        mine = (at[idx] < 0) | ~np.asarray(cube.corners)[idx]
        at[idx[mine]] = i + along[mine]
    return at


def setup(cube):
    p = Place(cube)
    # The four sides, each with its grin (0 mid-mouth, 1 a corner, 3 the top) and its two eyes
    mouths, eyes = [], []
    for y in (p.y, -p.y):  # the right way up, then on its head
        for out, side in ((p.z, p.x), (p.x, p.z), (-p.z, p.x), (-p.x, p.z)):
            front = out > 0.72
            q = np.where(y < -0.82, np.abs(side), np.where(np.abs(side) > 0.72, 2 + y, 9.0))
            mouths.append(np.where(front, q, 9.0).astype(np.float32))
            eyes.append((front & (np.abs(side) > 0.62) & (y > 0.42)).astype(np.float32))
    # Blobby holes for the acid to eat, smooth along the frame and equally common at every level
    way = cube.rng.normal(size=(7, 3)) * 3.2
    blob = np.sin(cube.xyz @ way.T + cube.rng.random(7) * 6.28).sum(axis=1)
    blob = (np.argsort(np.argsort(blob)) / cube.n).astype(np.float32)
    upright = (np.abs(p.x) > 0.8) & (np.abs(p.z) > 0.8)
    return {"posts": [np.flatnonzero(upright & (p.quarter == i)) for i in range(4)],
            "floor": np.flatnonzero(p.up < 0.09), "hero": Hero("stab", 330, 1900), "score": Score(), "at": p, "mouth": mouths, "eye": eyes,
            "blob": blob, "wave": wrap(cube, WAVE), "other": wrap(cube, OTHER), "xyz": np.array(cube.xyz),
            "push": 0.0, "head": 0.0, "chop": 0.3, "drips": [], "n": 0, "grin": 99.0, "act": "calm", "blink": 0.0,
            "kick": 0.0, "slosh": 0.0, "look": 0, "beats": 0.0, "hit": 99.0, "swell": 0.0}


def worm(at, head, length, chop):
    """A piece of the wave behind the head, cut into hard dashes."""
    behind = (head - at) % 8.0
    on = (at > -1) & (behind < length)
    dash = (behind * (2 + np.round(chop * 6))) % 1.0 < 0.62
    return on * np.where(behind < 0.22, 1.0, dash * (0.85 - 0.5 * behind / length))


def render(f, rgb):
    s, c, k = f.state, f.colour, f.knob
    h, g = s["hero"], s["at"]
    score = s["score"].follow(f, h)
    ear, d = score.ear, f.dt / score.span
    if f.discontinuity:
        s["drips"].clear()
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive, storm, drive = min(1.0, 3 * f.energy), score.storm, score.drive
    s["beats"] += d
    s["kick"] = 1.0 if ear.beat else s["kick"] * np.exp(-d / 0.4)
    s["blink"] = 1.0 if ear.snap else s["blink"] * np.exp(-d / 0.3)
    drops = max(1, score.drops)
    turn_no = score.scene + drops - 1
    act = ACTS[turn_no % 3] if storm > 0.45 else "calm"
    flipped = (score.scene // 3 + drops) % 2 == 0  # the face hangs upside down
    if ear.beat:
        s["n"] += 1
        if s["n"] % 8 == 0:
            s["look"] += 1                        # the face turns to another side
    if score.drop or f.pad["grin"].pressed or act == "grin" != s["act"]:
        s["grin"] = 0.0
    if score.drop or f.pad["grin"].pressed:
        s["hit"], s["grin"] = 0.0, -1.25          # the stamp comes first, the tear after it
    s["act"] = act

    # --- drips: they hang, stretch, then let go -------------------------------------
    every = 4 if not score.drops and score.opened < 16 else 2 if storm < 0.5 else 1
    if ear.beat and s["n"] % every == 0 or f.pad["drip"].pressed or drive < 0.4 and s["beats"] > 4:
        s["beats"] = 0.0
        s["drips"] = s["drips"][-6:] + [[0.0, (s["n"] // every * 3 + len(s["drips"])) % 4]]
    for one in s["drips"]:
        one[0] += d * k["melt"]
    s["drips"] = [one for one in s["drips"] if one[0] < 5]
    wet = np.zeros(g.n, np.float32)
    for age, post in s["drips"]:
        fall = 0.12 * min(age, 1) + 0.42 * max(0.0, age - 1) ** 2   # in units of the cube's height
        head, tail = 1 - fall, 1 - max(0.0, fall - 0.10 - 0.25 * min(fall, 1.0))
        idx = s["posts"][post]
        up = g.up[idx]
        wet[idx] += ((up > head) & (up < tail)) * (0.45 + 0.55 * (up < head + 0.09))
        splash = fall - 1
        if 0 < splash < 0.9:                      # it spreads along the floor from the foot of the post
            foot = g.gaps[s["floor"], (5, 1, 0, 4)[post]]
            wet[s["floor"]] += (np.abs(foot - 0.6 * splash) < 0.05) * (1 - splash)
    rgb += c["acid"] * (np.minimum(wet, 1) * alive * (0.9 - 0.45 * storm))[:, None]

    # --- the melting outline, between the drops ---------------------------------------
    s["slosh"] += way * d
    bare = drive * (1 - storm) * alive
    if bare > 0.02 and (score.opened >= 16 or score.drops):
        eaten = 0.62 + 0.30 * ((s["n"] % 16) / 16)  # more of it is gone each beat, then it's back
        lid = (g.up > 0.92) & (((s["blob"] + 0.01 * s["slosh"]) % 1.0) > eaten - 0.22 * s["kick"])
        rgb += c["smiley"] * (lid * bare * (0.35 + 0.65 * s["kick"]))[:, None]

    # --- a breakdown: sleepy eyes above a violet pool ----------------------------------
    calm = (1 - drive) * alive * (1 - storm)
    side = s["look"] % 4
    if calm > 0.02:
        shut = 0.62 + 0.30 * (0.5 + 0.5 * np.sin(0.35 * s["slosh"]))
        lids = s["eye"][side] * (g.y < 1.75 - shut * 0.9)
        rgb += c["smiley"] * (lids * calm * 0.8)[:, None]
        pool = -0.86 + 0.10 * np.sin(2.4 * g.x + 0.4 * s["slosh"]) * np.cos(2 * g.z - 0.3 * s["slosh"])
        rgb += c["pool"] * ((g.y < pool) * calm * 0.55)[:, None]

    # --- the drops ---------------------------------------------------------------------
    s["grin"] += d
    main = c["acid"] if flipped else c["smiley"]
    if act == "grin":
        # Tears open from the middle, then chews: wide on the kick, slack between
        rip = min(1.0, max(0.0, s["grin"] / 1.5))
        wide = 2.15 * rip * (0.62 + 0.38 * s["kick"]) + 0.25 * h.level
        for turn in (0, 2):
            face = (side + turn) % 4 + 4 * flipped
            q, e = s["mouth"][face], s["eye"][face]
            lip = (q < wide) * (0.65 + 0.35 * (q > wide - 0.28))
            rgb += main * (lip * storm)[:, None]
            if rip >= 1:
                rgb += main * (e * storm * (1 - 0.75 * s["blink"]))[:, None]
    elif act == "bath":
        # A tilted, sloshing surface. The head bobs in it: yellow in air, violet where it's under
        t = s["slosh"]
        top = -0.15 + 0.5 * np.sin(t * np.pi / 8) + 0.38 * (g.x * np.sin(t * np.pi / 4) + g.z * np.cos(t * np.pi / 4))
        head = ball(turned(s["xyz"], at=(0.5 * np.sin(t * 0.39), 0.5 * np.sin(t * np.pi / 8) + 0.3, 0)),
                    1.42 + 0.14 * s["kick"])
        shell, under = skin(head, 0.24), g.y < top
        rgb += c["smiley"] * (shell * ~under * storm)[:, None]
        rgb += c["pool"] * (inside(head) * under * storm)[:, None]
        rgb += c["acid"] * ((np.abs(g.y - top) < 0.07) * storm * (0.5 + 0.5 * s["kick"]))[:, None]

    # The grin's first moment: two torn ends race away from the middle of the mouth
    if 0 <= s["grin"] < 2:
        for q in s["mouth"][4 * flipped:4 + 4 * flipped]:
            rgb += c["hot"] * ((np.abs(q - 1.5 * s["grin"]) < 0.16) * (1 - s["grin"] / 2))[:, None]

    s["hit"] += d
    if s["hit"] < 1.25:
        rgb[:] = 0                                # nothing else during the stamp and the black after it
    rgb *= (1 - (0.45 - 0.25 * storm) * h.shine) * score.light

    # --- the 303 ---------------------------------------------------------------------
    crossing = act == "wave"
    if h.note:                                    # three long waves share the frame, so shorter shoves there
        s["push"] += way * (0.5 + 0.5 * h.pitch) * (0.6 if crossing else 1.0)
    move = (s["push"] - s["head"]) * (1 - np.exp(-d / 0.12))  # it slides into each note
    s["head"] += move + way * d * 0.12 * h.level
    s["chop"] += (h.pitch - s["chop"]) * (1 - np.exp(-d / 0.3))
    loud = k["squiggle"] * alive * score.hero_light * min(1.0, 0.15 + 1.1 * h.level)
    size = ((0.7 if act in ("grin", "bath") else 1.5) * h.level + (2.0 if act == "wave" else 0.7)) * f.size
    # The two crossing waves cover most of the frame, so they stay lit between notes: each note shoves
    # them and whitens their heads, and only the sound's slow swell changes their length and light
    s["swell"] += (h.level - s["swell"]) * (1 - np.exp(-d / (1.0 if h.level > s["swell"] else 6.0)))
    if crossing:
        loud = k["squiggle"] * alive * score.hero_light * (0.75 + 0.25 * s["swell"])
        size = (2.1 + 1.1 * s["swell"]) * f.size
    line = worm(s["wave"], s["head"], size, s["chop"])
    if act == "wave":
        # Two square waves in opposite directions, and violet sparks where they cross
        line = np.maximum(line, worm(s["wave"], s["head"] + 4, size * 0.7, s["chop"]))
        # The one coming back is unbroken yellow, so the two are easy to tell apart
        back = ((s["other"] > -1) & ((-s["head"] - s["other"]) % 8.0 < size)) * 1.0
        rgb += c["smiley"] * (back * loud * 0.9)[:, None]
        cross = np.minimum(line, back) > 0.2
        rgb[cross] = c["pool"] * loud
        eye = s["eye"][side] * (0.4 + 0.6 * s["blink"])
        rgb += c["smiley"] * (eye * storm * 0.8)[:, None]
    white = (np.clip(line * 2.5 - 1.5, 0, 1) * h.level)[:, None]
    rgb += (c["acid"] * (1 - white) + c["hot"] * white) * (line * loud * 1.2)[:, None]
    # --- the stamp: a drop's first beat, one hard still picture -------------------------
    if s["hit"] < 1:
        lit = 1.0 if s["hit"] < 0.75 else 0.6
        kind = act if act != "calm" else ACTS[(drops - 1) % 3]
        if kind == "grin":
            for turn in (0, 2):
                face = (side + turn) % 4 + 4 * flipped
                rgb[s["mouth"][face] < 2.3] = c["smiley"] * lit
                rgb[s["eye"][face] > 0] = c["acid" if flipped else "smiley"] * lit
        elif kind == "bath":
            rgb[g.y < -0.35] = c["pool"] * lit
            rgb[(g.y > -0.2) & (skin(ball(s["xyz"], 1.55), 0.42) > 0.5)] = c["smiley"] * lit
        else:
            rgb[s["wave"] > 3.5] = c["smiley"] * lit
            rgb[(s["other"] > -1) & (s["other"] < 2)] = c["pool"] * lit
    f.light("grin", c["smiley"], 0.2 + 0.8 * storm)
    f.light("drip", c["acid"], 0.2 + 0.8 * s["kick"])
