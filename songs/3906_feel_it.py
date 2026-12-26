"""A page of Braille read by one warm finger. Small raised ivory dots run along the frame's edges, almost too faint
to notice, and an apricot fingertip slides over them with the voice, each dot swelling as it's touched and keeping
some of the heat. Then the finger presses: the front face itself is one Braille cell, two columns of three, a corner
at each end and the middle of each post, and huge round amber dots rise there to spell F E E L  I T. Kicks press
them bigger, claps raise the top line, the bass raises the bottom one."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Feel It", "artist": "Röyksopp feat. Maurissa Rose", "bpm": 117.0, "seconds": 494}
SWATCHES = {"amber": "#ff7a00", "ivory": "#fff0c8", "skin": "#ff9a5c", "ember": "#b81c00"}
# Braille numbers its dots 1 2 3 down the left, 4 5 6 down the right
LETTERS = [np.array([i + 1 in on for i in range(6)], float) for on in
           ((1, 2, 4), (1, 5), (1, 5), (1, 2, 3), (), (2, 4), (2, 3, 4, 5), ())]


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    spot = np.array([(sx * 1.15, sy * 1.15, sz * 1.15) for sz in (1, -1) for sx in (-1, 1) for sy in (1, 0, -1)], np.float32)
    far = np.sqrt(np.square(p[:, None] - spot[None]).sum(2)).astype(np.float32)
    near = far.argmin(1)
    # small dots, one every 26 cm along the rails, in clusters with gaps like words
    run = np.where(np.abs(z) > .96, x, z)
    n = np.floor(run / 0.235 + 0.5)
    face = np.where(np.abs(z) > .96, np.sign(z), 2 * np.sign(x))
    keep = (n * 7 + face * 5 + (y > 0) * 3).astype(int) % 5 != 0
    small = np.abs(run - n * 0.235)
    return {"hero": Hero("voice", 280, 1100), "score": Score(fade=False), "at": Place(cube), "x": x, "y": y, "z": z,
            "far": far[np.arange(cube.n), near], "near": near, "small": np.where(keep, small, 9).astype(np.float32),
            "front": z > .96, "top": y > .96, "low": y < -.96, "post": np.abs(y) <= .96,
            "size": np.zeros(12), "speed": np.zeros(12), "heat": np.zeros(cube.n, np.float32), "press": 0.0, "go": 0.0,
            "slot": 0, "clap": 0.0, "bass": 0.0, "was": -1, "ring": 9.0}


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    h, sc = s["hero"], s["score"].follow(f, s["hero"])
    ear, span = sc.ear, sc.span
    beats = dt / span
    alive, storm, drive = min(1.0, 3 * f.energy), sc.storm, sc.drive
    if f.discontinuity:
        s["heat"][:] = 0
        s["size"][:] = s["speed"][:] = 0
    x, y, front = s["x"], s["y"], s["front"]
    phase = min(1.0, max(0.0, float(f.audio.beat)))
    count = max(0, ear.beats)
    scene = sc.scene % 4 if sc.drops else 1

    def add(v, colour, much):
        if much > 0.004:
            v = np.asarray(v, np.float32)
            for k in range(3):
                if colour[k] > 0.01:
                    rgb[:, k] += v * float(much * colour[k])

    ear_ease = lambda k: 1 - np.exp(-dt / k)
    s["press"] = 1.0 if ear.beat else s["press"] * np.exp(-beats / 0.35)
    s["clap"] = 1.0 if ear.snap else s["clap"] * np.exp(-beats / 0.3)
    s["bass"] += (ear.rumble - s["bass"]) * ear_ease(0.05)

    # --- which big dots are up
    want = np.zeros(12)
    if sc.drop:
        s["slot"], s["was"], s["ring"] = count, -1, 0.0
    s["ring"] += beats
    k = max(0, count - s["slot"])
    if drive > 0.35 or storm > 0.4:
        if scene in (0, 2):                                      # the word, a letter every two beats
            at = k // 2 % 8
            letter, new = LETTERS[at], at
            want[:6], want[6:] = letter, LETTERS[(at + 4) % 8]
            if at in (4, 7):                                     # a space: the finger has the page
                want[:6] = 0
        elif scene == 1:                                         # reading down the cell, a new pair every two beats
            k //= 2
            new = k
            row = (0, 1, 2, 1)[k % 4]
            want[[row, 3 + (row if k // 8 % 2 else 2 - row)]] = 1
            want[[6 + (row + 1) % 3, 9 + (row + 1) % 3]] = 1
        else:                                                    # one letter against its opposite
            new = k // 2
            letter = LETTERS[(0, 1, 3, 6)[k // 16 % 4]]
            want[:6] = letter if k // 2 % 2 == 0 else 1 - letter
            want[6:] = 1 - want[:6]
        if new != s["was"]:                                      # every letter is pressed afresh
            s["was"] = new
            s["size"] *= 0.45
            s["speed"][:] = 0
    # dots rise on a spring, so they overshoot and settle
    for _ in range(2):
        d = min(dt, 0.05) / span / 2
        s["speed"] += ((want - s["size"]) * 190 - s["speed"] * 15) * d
        s["size"] = np.clip(s["size"] + s["speed"] * d, 0, 1.35)
    swell = 0.44 + 0.09 * storm + 0.13 * s["press"] * drive
    radius = (s["size"] * swell)[s["near"]]
    rise = s["size"][s["near"]] > 0.06
    face = np.where(s["z"] > 0, 1.0, 0.55)
    deep = radius - s["far"]
    disc = np.clip(deep / 0.03, 0, 1) * rise
    rim = np.clip(1.5 - np.abs(deep - 0.045) / 0.035, 0, 1) * rise
    if scene == 2:                                               # embossed: only the round edges and a dot of heat
        disc = disc * (0.22 + 0.78 * (deep > radius * 0.62))
    lit = alive * (0.45 + 0.55 * max(drive, storm))
    glow = np.clip(1 - s["far"] / np.maximum(radius, 0.05), 0, 1)
    add(disc * face, c["amber"], lit * 0.72)
    add(disc * glow * face, c["ivory"], lit * (0.25 + 0.45 * s["press"]))
    add(rim * face, c["ivory"], lit * 0.55)

    # --- the small print: claps raise the top line, the bass the bottom one
    faint = 0.045
    up = np.where(s["top"], faint + 0.05 * s["clap"] * drive, np.where(s["low"], faint + 0.055 * s["bass"] * drive, 0))
    dots = np.clip((up - s["small"]) / 0.012, 0, 1) * (1 - disc)
    strength = np.where(s["top"], 0.22 + 0.50 * s["clap"] * drive, 0.16 + 0.70 * s["bass"] * drive) * np.where(front, 1.0, np.where(s["z"] > 0, 0.45, 0.0))
    add(dots * strength * s["top"], c["ivory"], alive)
    add(dots * strength * s["low"], c["amber"], alive)

    # --- the finger, last: along the top line, back along the bottom one, faster as the song goes on
    pace = 0.25 if drive < 0.4 else 0.5 if scene != 1 else 1.0  # lines a beat over two
    s["go"] = (s["go"] + beats * pace / 2) % 2
    line = s["go"] % 1
    on_top = s["go"] < 1
    there = -1.45 + 2.9 * line
    row = s["top"] if on_top else s["low"]
    tip = np.clip(1 - np.square((x - there) / (0.20 + 0.10 * h.level)) - 0, 0, 1) * (row & front)
    s["heat"] *= np.exp(-beats / 2.5)
    np.maximum(s["heat"], tip * (0.55 + 0.45 * h.level), out=s["heat"])
    warm = s["heat"] * np.clip((0.10 - s["small"]) / 0.015, 0, 1)
    rgb[:] *= (1 - 0.7 * tip)[:, None]
    much = min(1.0, 4 * f.energy) * (0.6 + 0.4 * h.level)
    add(warm, c["amber"], much * 0.9)
    add(tip, c["skin"], much)
    add(tip * tip, c["ivory"], much * 0.35)
    # the press at a drop: a ripple through the page, out from the middle of the front
    if s["ring"] < 3:
        off = np.sqrt(x * x + y * y + np.square(s["z"] - 1.15))
        wave = np.clip(1.4 - np.abs(off - 1.5 * s["ring"]) / 0.12, 0, 1)
        add(wave, c["ivory"], (1 - s["ring"] / 3) * 0.9)
