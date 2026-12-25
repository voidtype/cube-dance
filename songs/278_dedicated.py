"""A flower pressed under glass, printed in three inks that won't stay in register.

Five thin petals radiate from the cube's long diagonal, so the frame cuts each one into a hard-sided dash.
Every petal is printed three times, in rose, ochre and blue. Lined up they make pale petal pink. Tape wobble
slides the plates apart and the edges of each dash fringe into raw colour. Each clear note presses one petal.
1. Bud: the intro is a closed bud in one corner, a petal or two reaching along its edges.
2. Press: the kick squeezes two glass panes, small cold points either side of the flower.
3. The drop: panes rush in from two opposite corners, the petals squash outwards, and the inks burst apart,
   then creep back into register over sixteen beats.
4. The second drop presses a second flower across the first, turning against it, bright where petals overlap.
In a breakdown the inks come unstuck and float off, each its own ghost flower. Every eight bars the page
turns: the flower is pressed along another diagonal.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, skin, TAU

API = 1
SONG = {"title": "Dedicated", "artist": "Sweet Trip", "bpm": 101.99, "seconds": 350}
SWATCHES = {"rose": "#FF2458", "ochre": "#A8620C", "blue": "#1838F0", "glass": "#9CE8E0"}
PETALS = 5
DIAGONALS = ((1, 1, 1), (-1, 1, 1), (1, 1, -1), (-1, 1, -1))


def setup(cube):
    pages = []
    for d in DIAGONALS:
        n = np.array(d) / np.sqrt(3)
        a = np.cross(n, [0, 1, 0])
        a /= np.linalg.norm(a)
        b = np.cross(n, a)
        x, y = cube.xyz @ a, cube.xyz @ b
        pages.append(((cube.xyz @ n).astype(np.float32), np.hypot(x, y).astype(np.float32),
                      (np.arctan2(y, x) / TAU * PETALS).astype(np.float32)))
    return {"hero": Hero("voice", 330, 900), "score": Score(fade=False), "pages": pages,
            "env": np.zeros(PETALS), "next": 0, "t": 0.0, "turn": 0.0, "slip": 0.2, "knock": 0.0,
            "open": 0.0, "squeeze": 0.0, "loose": 0.0}


def flower(page, turn, env, base, cup, thick, wide, slide, lean):
    """One ink's print: hard petals on a shallow cone. The rim is brighter than the body, like thin paper."""
    h, r, around = page
    u = around - turn - lean
    k = np.floor(u + 0.5)
    side = np.abs(u - k) / wide
    off = np.abs(h - base - slide - cup * r) / thick
    d = np.maximum(side, side * side * 0.5 + off)  # pointed where the petal thins out
    lit = np.clip((1 - d) * 14, 0, 1) * (0.55 + 0.45 * np.clip((d - 0.45) * 4, 0, 1))
    return lit * env[k.astype(int) % PETALS]


def render(f, rgb):
    m = f.state
    h = m["hero"]
    s = m["score"].follow(f, h)
    if f.discontinuity:
        m["env"][:] = 0
        m["knock"] = m["squeeze"] = 0.0
    beats = f.dt / s.span
    m["t"] += beats
    t, env = m["t"], m["env"]

    def ease(name, goal, time):
        m[name] += (goal - m[name]) * (1 - np.exp(-beats / time))
        return m[name]

    # Each note presses the petal two places on, so they answer across the flower
    env *= np.exp(-beats / 2.2)
    if h.note:
        env[m["next"]] = 1.0
        m["next"] = (m["next"] + 2) % PETALS
        m["knock"] = min(1.0, m["knock"] + 0.35)
    if h.on:
        last = (m["next"] - 2) % PETALS
        env[last] = max(env[last], 0.75 * h.level)
    m["knock"] *= np.exp(-beats / 0.8)
    if s.ear.beat:
        m["squeeze"] = 1.0
    m["squeeze"] *= np.exp(-beats / 0.45)

    playing = min(1.0, f.energy * 3)
    loose = ease("loose", 1.0 if s.calm > 6 and s.opened > 8 else 0.0, 3.0)
    grown = ease("open", min(1.0, 0.25 + s.opened / 24) if s.since > 900 else 1.0, 3.0)
    fresh = np.exp(-s.since / 5) if s.since < 40 else 0.0
    wow = np.sin(t * TAU / 7.3) + 0.45 * np.sin(t * TAU / 2.9 + 1) + 0.16 * np.sin(t * TAU / 0.61)
    slip = 0.10 + 0.13 * m["knock"] + 0.45 * loose + 0.75 * fresh
    m["turn"] += beats * (0.03 + 0.05 * s.storm + 0.25 * fresh)

    first = (s.scene + s.drops) % 4
    base = -2.1 * (1 - grown) + 0.25 * wow * grown
    cup = 0.62 * (1 - grown) + 0.12 * np.sin(t * TAU / 32) * grown
    slam = np.exp(-s.since * 2.2) if s.since < 8 else 0.0
    thick = 0.31 + 0.09 * s.storm + 0.12 * loose - 0.08 * m["squeeze"]
    wide = 0.27 + 0.06 * s.storm + 0.05 * m["squeeze"] - 0.2 * slam
    rest = (0.07 + 0.11 * s.storm + 0.55 * fresh) * playing + 0.02
    shown = np.clip(rest + env, 0, 1)

    inks = [f.colour["rose"], f.colour["ochre"], f.colour["blue"]]
    flowers = [(first, m["turn"], base, cup, 1.0)]
    if s.drops >= 2 and s.storm > 0.15:
        flowers.append(((first + 2) % 4, -m["turn"] * 1.3 + 0.5, -base, -cup, s.storm))
    for i, ink in enumerate(inks):
        off = (i - 1) * slip
        lag = np.sin(t * TAU / 5.1 + i * 2.1) * (0.4 + loose)
        prints = [flower(m["pages"][p], turn, np.roll(shown, j * 2) * amount, b, c, thick, wide,
                         off * (1 + 0.5 * wow) + 0.12 * lag * slip, off * 0.35)
                  for j, (p, turn, b, c, amount) in enumerate(flowers)]
        lit = prints[0]
        if len(prints) > 1:
            both = np.minimum(prints[0], prints[1])
            lit = np.maximum(prints[0], prints[1] * 0.8) + 0.8 * both
        rgb += lit[:, None] * ink

    # The glass: in from the two far corners on the drop, then breathing with the kick
    height = m["pages"][first][0]
    gap = 0.72 - 0.16 * m["squeeze"] + 1.55 * slam + 0.9 * loose
    pane = skin(np.abs(height - base) - gap, 0.07 + 0.12 * slam)
    glass = (0.12 + 0.6 * m["squeeze"] * s.drive + slam) * playing * grown * (1 - 0.7 * loose)
    rgb += (pane * min(1.0, glass))[:, None] * f.colour["glass"]
    np.clip(rgb, 0, 1, out=rgb)
