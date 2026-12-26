"""Herringbone cloth, stared at until it moves. It starts as a narrow selvedge: big cream Vs on the two front posts and
nothing else, marching a stripe on every kick. The drop bursts a huge diamond out of the middle of the top and bottom
bars, through the corners and along the posts until they meet, and there's a new one every bar, cream, coral, ink and plum
in turn. Between the bursts the whole front is woven in broad stripes, two or three to a bar, that zigzag with the kick.
Later the cloth comes undone: one thread is pulled right round the front and the stripes unravel behind it, then are
woven back from the other end. The second drop is dyed over: ink and plum have the front, the diamonds
close inwards as well as open, and cream is only the thread between them."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hypnotized", "artist": "Sebastien Leger Feat. Gia Mellish", "bpm": 126.55, "seconds": 235}
SWATCHES = {"cream": "#ffe4b4", "coral": "#ff3414", "ink": "#1830ff", "plum": "#c0109a"}
TAU = 2 * np.pi
FIRST = ("coral", "cream", "ink", "plum")
SECOND = ("ink", "plum")


def setup(cube):
    p = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (p.x, p.y, p.z))
    front = z > 0.65
    side = ~front & (np.abs(x) > 0.75)
    post = (np.abs(x) > 0.75) & (np.abs(z) > 0.65)
    ax, ay = np.abs(x), np.abs(y)
    # Along the thread: from the middle of the top or bottom bar, out through the corner and to the middle of the post
    bar = front & ~post
    reach = np.where(bar, ax, np.where(front, 1.0 + (1.0 - ay), 1.0 + (1.0 - z)))
    # Once round the front from the bottom left, 0 to 1, for the thread that's pulled out
    lap = np.where(front & (y < 0) & ~post, (x + 1) / 8, np.where(post & (x > 0), 0.25 + (y + 1) / 8,
                   np.where(front & (y > 0) & ~post, 0.5 + (1 - x) / 8, 0.75 + (1 - y) / 8)))
    return {
        "hero": Hero("voice", 320, 1100), "score": Score(), "x": x, "y": y, "z": z, "ax": ax, "ay": ay,
        "front": front, "side": side, "back": ~front & ~side, "post": front & post, "bar": bar,
        "reach": reach.astype(np.float32), "lap": np.clip(lap, 0, 1).astype(np.float32),
        "goal": 0.0, "pull": 0.0, "voice": 0.0, "body": 0.0, "clock": 0.0, "kicks": 0, "zig": 1.0, "zag": 0.0, "in": 0.0,
    }


def stripes(phase, half, sharp=9.0):
    """Hard-sided stripes, one to each whole number of the phase."""
    return np.clip((half - np.abs(phase - np.rint(phase))) * sharp + 0.5, 0, 1)


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear = s.ear
    beats = 0.0 if f.freeze else f.dt / s.span
    way = -1 if f.reverse else 1
    if f.discontinuity:
        m.update(goal=0.0, pull=0.0, kicks=0)

    def ease(name, to, up, down=None):
        m[name] += (to - m[name]) * (1 - np.exp(-beats / (up if to > m[name] else down or up)))

    m["clock"] = (m["clock"] + way * beats) % 64
    ease("voice", h.level if h.on else 0.0, 0.15, 0.7)
    ease("body", s.drive, 0.4, 0.8)
    playing = m["body"]
    dyed = s.drops > 1 or bool(s.drops and f.track and (f.track.progress or 0) > 0.55)
    since = s.since

    # Every kick marches the cloth on by half a stripe, and flips which way the zigzag leans
    if ear.beat and playing > 0.3 and not f.freeze:
        m["goal"] += way * 0.5
        m["kicks"] += 1
        m["zig"] = -m["zig"]
    if abs(m["goal"]) > 64:
        k = 64 * np.sign(m["goal"])
        m["goal"] -= k
        m["pull"] -= k
    m["pull"] += (m["goal"] - m["pull"]) * (1 - np.exp(-beats / 0.13))
    ease("zag", m["zig"], 0.12)

    x, y, ax, ay, z = m["x"], m["y"], m["ax"], m["ay"], m["z"]
    front, side, post = m["front"], m["side"], m["post"]
    thump = ear.thump
    fine = min(1.0, 4 * f.energy)
    light = np.zeros((f.cube.n, 3), np.float32)

    def paint(mask, colour, power=1.0):
        """Cloth over cloth: what's painted last covers what was there."""
        light[:] = light * (1 - mask[:, None]) + (mask * power)[:, None] * colour

    lean = 0.16 * m["zag"]
    bend = 0.22 * m["voice"] * np.sin(TAU * (0.5 * x - m["clock"] / 4))

    if s.drops == 0 and since > 900:
        # The selvedge. Only the two posts, and only cream: Vs pointing at each other across the gap.
        quiet = playing < 0.45
        phase = 1.15 * y - 0.35 * ax + m["pull"] * 0.5 + bend + lean * np.sign(x)
        cream = stripes(phase, 0.25 + 0.05 * thump * playing) * post
        if quiet:  # no drums: one V hangs there and breathes, and closes up before the drop
            size = (0.36 + 0.10 * np.sin(TAU * m["clock"] / 8) + 0.16 * m["voice"]) * np.clip(s.togo / 10, 0.0, 1)
            cream = np.clip((size - np.abs(y - 0.25 * np.sin(TAU * m["clock"] / 16))) * 12, 0, 1) * post
        paint(cream, c["cream"], 0.80 + 0.20 * thump)
    else:
        names = SECOND if dyed else FIRST
        beat = since if since < 900 else m["clock"]
        turn, into = int(beat // 4), beat % 4
        lost = playing < 0.45 and since > 8  # the drums have gone
        act = int(since // 32) if since < 900 else 1  # eight bars each
        unravel = not dyed and since > 95 and since < 900
        if lost:
            gap = np.clip(s.togo / 10, 0, 1)
            size = (0.34 + 0.08 * np.sin(TAU * m["clock"] / 8) + 0.20 * m["voice"]) * gap
            near = np.abs(m["reach"] - 0.0 if not dyed else m["reach"] - 1.0)
            paint(np.clip((size - near) * 12, 0, 1) * front, c["ink"] if unravel else c["cream"], 0.9)
        elif unravel:
            # One thread is pulled right round the front and takes the weave with it; the next eight bars weave it back
            where = (since - 95) % 64
            back = where >= 32
            head = (where % 32) / 32
            head = (np.floor(head * 32) + min(1.0, 2.5 * (head * 32 % 1))) / 32  # a tug on every beat
            cloth = m["lap"] > head if not back else m["lap"] < head
            phase = 1.15 * (np.where(m["bar"], ax, 0) + np.where(post, y, 0)) + 0.5 * m["pull"] + lean
            weave = stripes(phase, 0.29)
            paint(weave * cloth * front, c["coral"] if not back else c["cream"], 0.75 + 0.25 * thump)
            # the bare frame it leaves shows one stripe in three, slack and ink blue, swaying to her voice
            slack = stripes(0.8 * (x + y) + 0.4 * np.sin(TAU * m["clock"] / 8) + 2 * bend, 0.13)
            paint(slack * ~cloth * front, c["ink"], 0.85)
            tip = np.abs((m["lap"] - head + 0.5) % 1.0 - 0.5)
            paint(np.clip((0.055 - tip) * 60, 0, 1) * front, c["cream"] if not back else c["plum"], 1.0)
            tail = np.clip((0.30 - np.abs(z - (1 - 2 * ((m["clock"] / 4) % 1.0)))) * 12, 0, 1) * side  # and runs off down the sides
            paint(tail, c["coral"] if not back else c["plum"], 0.8)
        else:
            # The weave: broad Vs, two or three to a bar, that lean over on every kick
            one, two = (c[names[turn % len(names)]], c[names[(turn - 1) % len(names)]])
            fold = act % 2 if since > 32 else 0
            shape = m["reach"] if fold == 0 else np.where(m["bar"], x, np.where(front, y * np.sign(x), z))
            phase = 1.10 * shape - 0.5 * m["pull"] * (1 if fold == 0 else -1) + bend + lean * np.sign(y)
            weave = stripes(phase, 0.24 + 0.03 * thump) * front
            thin = 0.38 if since < 32 else 0.95
            paint(weave, c["cream"] if not dyed and since > 32 else two, thin)
            other = stripes(phase + 0.5, 0.09) * front
            paint(other, c["cream"] if dyed else c["coral"] if since > 32 else c["ink"], 0.9 if dyed else thin)
            # The diamond: out from the middle of the top and bottom, through the corners, till it shuts on the posts
            if since < 32 or turn % 2 == 0:
                run = 2.25 * (1 - np.exp(-into * 1.15))
                thick = 0.62 if since < 32 else 0.42
                if dyed and turn % 2:  # every other one closes in instead
                    run = 2.25 - run
                off = np.abs(m["reach"] - run + 0.30)
                gem = np.clip((thick - off) * 12, 0, 1) * (front | side)
                paint(np.clip((thick + 0.13 - off) * 12, 0, 1) * (front | side), 0 * c["ink"], 0.0)  # a dark hem
                fade = 1.0 if into < 3 else 1.0 - 0.6 * (into - 3)
                paint(gem, one, fade)
                rim = np.clip((0.10 - np.abs(off - thick + 0.10)) * 20, 0, 1) * front
                paint(rim, c["cream"], fade)
            # The walls behind slip the other way, seen through the front
            wall = stripes(0.9 * (z + ay) + 0.5 * m["pull"], 0.17) * side * (z > -0.55)
            if since >= 32:
                paint(wall, c["plum"] if fold else c["ink"], 0.75)
        if since < 0.7:  # the flash of the shears
            paint(np.clip((0.75 - m["reach"]) * 12, 0, 1) * front, c["plum"] if dyed else c["cream"], 1.0)
    rgb += light
    np.clip(rgb, 0, 1, out=rgb)
    rgb *= max(s.light, 0.0) * fine
