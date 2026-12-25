"""A flower pressed under glass, printed in three inks that won't stay in register.

Five thin petals radiate from the cube's long diagonal, so the frame cuts each one into a hard-sided dash.
Every petal is printed three times, in rose, ochre and blue. Lined up they make pale petal pink. Tape wobble
slides the plates apart and the edges of each dash fringe into raw colour. Each clear note presses one petal
and shakes a grain of pollen loose, which runs off along the frame. Under the petals lies the stem, in one ink:
it climbs half a post, bends over the corner and droops along the next edge, both ends cut on the slant, with
one short leaf at the bend. It creeps over the corner, then is pulled out root first. A second lies opposite.
1. Bud: the intro is a closed bud in one corner, a petal or two reaching along its edges.
2. Verse: one slender flower, one pane of glass that taps it on the kick.
3. Before a drop the page goes dark but for a bud in the corner where the next flower will open.
4. The first drop lands in perfect register, one huge pale flower with hard sides. A beat later the inks burst
   apart. Then it clicks round half a petal on every kick, and every other eight bars each petal keeps one ink.
5. The second drop presses two flowers across each other, a warm one and a blue one, turning against each
   other. Where they cross the frame goes pale.
6. The verse after it keeps one ink to a petal, and every other page is still two flowers.
In a breakdown the plates come right off, and each ink is the hollow outline of its own ghost flower. Every
eight bars the page turns: the flower is pressed along another diagonal.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Walkers, skin, TAU

API = 1
SONG = {"title": "Dedicated", "artist": "Sweet Trip", "bpm": 101.99, "seconds": 350}
SWATCHES = {"rose": "#FF2458", "ochre": "#A8620C", "blue": "#1838F0", "glass": "#9CE8E0"}
PETALS = 5
GRAINS = 4
SLANT = 1.3
DIAGONALS = ((1, 1, 1), (-1, 1, 1), (1, 1, -1), (-1, 1, -1))
ONE_EACH = np.array([[1, 0, 0, 1, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 1]], float)  # the ink each petal keeps
BENDS = ((3, 4), (1, 1), (5, 4), (7, 1))  # the corner each stem bends over, and the axis it droops along (4 = x, 1 = z)


def bent(cube, corner, droop):
    """A stem's LEDs and how far along it each is: the post is below 0, the drooping end above, then the leaf's."""
    away = np.abs(cube.xyz01 - [corner >> 2 & 1, corner >> 1 & 1, corner & 1])
    x = {4: 0, 1: 2}[droop]
    post, arm, leaf = (cube.route(corner, corner ^ to)[0] for to in (2, droop, 5 - droop))
    far = np.full(len(away), np.nan)
    far[post] = -away[post, 1] - SLANT * away[post, x]
    far[arm] = away[arm, x] + SLANT * away[arm, 1]
    far[cube.corner[corner]] = 0
    stem = np.flatnonzero(~np.isnan(far))
    leaf = np.setdiff1d(leaf, stem)
    return stem, far[stem], leaf, away[leaf, 2 - x] + SLANT * away[leaf, 1]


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
    return {"hero": Hero("voice", 330, 900), "score": Score(), "pages": pages, "pollen": Walkers(cube, GRAINS),
            "stems": [[bent(cube, c, a) for c, a in BENDS], [bent(cube, 7 - c, a) for c, a in BENDS]], "second": 0.0,
            "env": np.zeros(PETALS), "grain": np.zeros(GRAINS), "next": 0, "shed": 0, "t": 0.0, "turn": 0.0,
            "goal": 0.0, "knock": 0.0, "open": 0.0, "squeeze": 0.0, "loose": 0.0, "wild": 0.0, "raw": 0.0}


def flower(page, turn, env, base, cup, thick, wide, slide, lean, body=0.55):
    """One ink's print: hard petals on a shallow cone. The rim is brighter than the body, like thin paper."""
    h, r, around = page
    off = np.abs(h - base - slide - cup * r) / thick
    near = np.flatnonzero(off < 1)  # the rest stays dark, so leave it out
    u = around[near] - turn - lean
    k = np.floor(u + 0.5)
    side = np.abs(u - k) / wide
    d = np.maximum(side, side * side * 0.5 + off[near])  # pointed where the petal thins out
    lit = np.clip((1 - d) * 14, 0, 1) * (body + (1 - body) * np.clip((d - 0.45) * 4, 0, 1))
    out = np.zeros(len(h), np.float32)
    out[near] = lit * env[k.astype(int) % PETALS]
    return out


def render(f, rgb):
    m = f.state
    h = m["hero"]
    s = m["score"].follow(f, h)
    if f.discontinuity:
        m["env"][:] = m["grain"][:] = 0
        m["knock"] = m["squeeze"] = 0.0
    beats = f.dt / s.span
    m["t"] += beats
    t, env, grain = m["t"], m["env"], m["grain"]

    def ease(name, goal, time):
        m[name] += (goal - m[name]) * (1 - np.exp(-beats / time))
        return m[name]

    # Each note presses the petal two places on, so they answer across the flower
    env *= np.exp(-beats / 1.8)
    grain *= np.exp(-beats / 1.6)
    if h.note:
        env[m["next"]] = 1.0
        m["next"] = (m["next"] + 2) % PETALS
        m["knock"] = min(1.0, m["knock"] + 0.35)
        grain[m["shed"]] = 1.0
        m["shed"] = (m["shed"] + 1) % GRAINS
    if h.on:
        last = (m["next"] - 2) % PETALS
        env[last] = max(env[last], 0.75 * h.level)
    m["knock"] *= np.exp(-beats / 0.8)
    if s.ear.beat:
        m["squeeze"] = 1.0
    m["squeeze"] *= np.exp(-beats / 0.45)

    playing = min(1.0, f.energy * 3)
    # The first beat of a drop is in register, then the inks burst apart and creep back
    landed = 1.0 if s.since < 1 else np.exp(1 - s.since) if s.since < 9 else 0.0
    fresh = min(1.0, np.exp((1 - s.since) / 5)) if s.since < 40 else 0.0
    burst = fresh * (1 - landed)
    wild = m["wild"] = 1.0 if s.drop else ease("wild", float(s.storm > 0.7), 1.5)
    if s.drop:
        m["loose"], m["open"] = 0.0, 1.0
    loose = ease("loose", 1.0 if s.calm > 6 and s.opened > 8 else 0.0, 2.0)
    grown = ease("open", min(1.0, 0.25 + s.opened / 24) if s.since > 900 else 1.0, 3.0)
    pair = s.drops >= 2 and s.drops % 2 == 0 and (wild > 0.3 or s.scene % 2 == 1)
    split = pair and s.scene % 2 == 0  # one flower warm, the other blue
    one_each = s.since > 20 and (s.scene % 2 == 1 if wild > 0.5 else s.drops >= 2)
    raw = ease("raw", float(one_each), 0.8)

    wow = np.sin(t * TAU / 7.3) + 0.45 * np.sin(t * TAU / 2.9 + 1) + 0.16 * np.sin(t * TAU / 0.61)
    slip = (0.10 + 0.13 * m["knock"]) * (1 - landed) + 0.8 * burst
    way = -1 if s.scene % 2 else 1
    m["goal"] += way * beats * (0.03 + 0.2 * burst)
    if s.ear.beat and wild > 0.5 and not s.drop:
        m["goal"] += 0.5 * way  # half a petal on each kick
    ease("turn", m["goal"], 0.12)

    first = (s.scene + s.drops) % 4
    base = (-2.1 * (1 - grown) + 0.25 * wow * grown) * (1 - landed)
    cup = 0.62 * (1 - grown) + 0.12 * np.sin(t * TAU / 32) * grown
    slam = np.exp(-s.since * 2.2) if s.since < 8 else 0.0
    ghost = np.clip(loose * 2 - 1, 0, 1)
    shut = max(0.02, min(1.0, abs(loose - 0.5) * 3))  # the petals close to change plates
    thick = 0.29 + 0.17 * wild + 0.35 * loose - 0.06 * m["squeeze"] + 0.45 * fresh + (0.24 - 0.02 * wild) * raw
    wide = (0.25 + 0.07 * wild + 0.05 * loose + 0.04 * m["squeeze"] + 0.05 * fresh) * shut
    rest = (0.09 + 0.09 * wild + (0.17 + 0.13 * wild) * raw + 0.10 * loose + 0.9 * fresh) * playing + 0.02
    shown = np.clip(rest + env, 0, 1)
    body = 0.55 * (1 - ghost) + 0.45 * landed

    inks = [f.colour["rose"], f.colour["ochre"], f.colour["blue"]]
    flowers = [(first, m["turn"], base, cup)]
    if pair:
        flowers.append(((first + 2) % 4, -m["turn"] + 0.5, -base, -cup))
    whole = []
    for j, (p, turn, b, c) in enumerate(flowers):
        most = 0.0
        for i, ink in enumerate(inks):
            if split and (i == 2) != (j == 1):
                continue
            off = (i - 1) * slip
            lag = np.sin(t * TAU / 5.1 + i * 2.1) * (0.4 + loose)
            petals = np.roll(shown, j * 2) * (1 - raw * (1 - ONE_EACH[i]))
            page = m["pages"][(p + i) % 4 if ghost > 0 else p]
            lit = flower(page, turn + ghost * i * 0.33, petals, b, c, thick, wide,
                         off * (1 + 0.5 * wow) + 0.12 * lag * slip, off * 0.35, body)
            rgb += lit[:, None] * ink
            most = np.maximum(most, lit)
        whole.append(most)
    if pair:
        rgb += np.minimum(whole[0], whole[1])[:, None] * (0.4 + 0.6 * f.colour["glass"])

    # The stems hold a clear line under the scraps. Each lasts two bars and the second is a bar behind,
    # so there's always one standing. A chorus has only the one, and a fresh drop has none.
    second = ease("second", float(s.opened > 16 and wild < 0.5), 1.0)
    strength = playing * max(0.0, 1 - 2 * fresh) * (0.7 + 0.3 * max(m["squeeze"] * s.drive, m["knock"]))
    for j, much in enumerate((1.0, second)):
        n, age = divmod(t + 4 * j, 8.0)
        pixels, along, leaf, reach = m["stems"][j][int(n) % 4]
        pulled = max(0.0, age - 7)
        root = -0.62 + 0.02 * age
        tip = root + 1.25 * min(1.0, age / 1.5)
        root += 1.3 * pulled
        line = np.clip((tip - along) * 60, 0, 1) * np.clip((along - root) * 60, 0, 1)
        blade = np.clip((0.5 * min(1.0, max(0.0, age - 0.75)) * (1 - pulled) - reach) * 60, 0, 1)
        i = (int(n) + j) % 3  # never the same ink twice at once
        ink = inks[i] * (strength * much * (1.5 if i == 1 else 1.0))
        rgb[pixels] += line[:, None] * ink
        rgb[leaf] += blade[:, None] * ink

    # The glass: in from the two far corners on the drop, then on the kick. A verse has one pane.
    height = m["pages"][first][0]
    gap = 0.80 - 0.18 * m["squeeze"] + 1.4 * slam
    from_flower = height - base
    pane = skin(np.abs(from_flower) - gap, 0.10 + 0.14 * slam)
    if wild < 0.5:
        pane = pane * (from_flower * way > 0)
    glass = (0.75 * m["squeeze"] ** 1.5 * s.drive + slam) * playing * grown * (1 - loose)
    rgb += (pane * min(1.0, glass))[:, None] * f.colour["glass"]

    # Pollen: each note sends one grain off along the frame, and it slows as it settles
    pollen = m["pollen"]
    pollen.move(beats * (0.04 + 0.55 * grain))
    if s.opened > 16 and grain.max() > 0.02:
        rgb += (pollen.light(0.17) @ grain.astype(np.float32) * (1 - 0.8 * fresh))[:, None] * (f.colour["ochre"] * 1.5)

    rgb *= s.light
    # Before a drop only a bud is left, in the corner where the next flower will open
    if s.light < 0.95 and s.since > 4:
        tip = m["pages"][(s.drops + 1) % 4][0]
        rgb += (np.clip((tip - 1.95) * 20, 0, 1) * (1 - s.light) * s.hero_light)[:, None] * (0.5 * inks[0] + 0.4)
    np.clip(rgb, 0, 1, out=rgb)
