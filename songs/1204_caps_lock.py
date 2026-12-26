"""A tiny green lamp has come on at the top of the near post, and nobody has noticed.

Small grey type runs politely along the floor and the front's top, a few letters to each hit. Then a word comes out at
double height, then the sentence: every growl of the bass types one bone-white slab, and the whole line is
shoved along like a typewriter carriage to make room, so the slabs elbow round the corners with hard black
gaps between them. The drop is a fist coming down through the frame. Every eight bars the fist lands
again: lamp off, two beats of small grey letters, fist, and the shouting is back in another way: from both
ends at once, or stuck on key repeat. In the second drop the slabs are planks taller than the cube.
The machine works as hard as the drums: the bass types across the top of the front and down round its side, a grey
carbon copy comes out at the back, the kick slams a key down under the lamp and the snare throws the carriage across.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Caps Lock (with Black Sun Empire)", "artist": "Noisia", "bpm": 172.0, "seconds": 290}
SWATCHES = {"lamp": "#00ff48", "type": "#93a0b0", "bone": "#fff0d2"}

# The sentence goes round six edges, the outline of the two near sides. The near post is left for the lamp.
LINE = (3, 7, 6, 4, 5, 1, 3)
SMALL = ((1, 5), (5, 4), (3, 7), (0, 1), (2, 6))  # where the grey type runs
CARET = 0.92  # how far round the line the typing happens: the right end of the front's top
COPY = ((2, 6, 0), (4, 0, 4), (0, 2, 5))  # the carbon copy at the back, and which part of the line each edge repeats


def _letters(rng, t):
    """Lower case: short ticks in words with spaces between. Gives which lights are ink."""
    ink, at = np.zeros(len(t), bool), 0.03
    while at < 0.97:
        for _ in range(int(rng.integers(2, 7))):
            wide = rng.uniform(0.012, 0.030)
            ink |= (t >= at) & (t < at + wide)
            at += wide + 0.016
        at += 0.045
    return ink


def setup(cube):
    rng, g = cube.rng, Place(cube)
    where, mark, second = np.full(cube.n, -1.0, np.float32), np.zeros(cube.n, bool), np.zeros(cube.n, bool)
    for k, (a, b) in enumerate(zip(LINE, LINE[1:])):
        pix, t = cube.route(a, b)
        axis = {4: 0, 2: 1, 1: 2}[a ^ b]
        # a corner piece belongs half to the edge coming in and half to the one going out
        mine = (t > 0.055) & (t < 0.945) | (where[pix] < 0)
        where[pix[mine]] = k + t[mine]
        p, sides = np.abs(cube.xyz[pix]), [j for j in range(3) if j != axis]
        second[pix[p[:, sides[0]] > 1.2]] = True  # the outer half of the bars, for double height
    line = np.flatnonzero(where >= 0)
    copy = np.full(cube.n, -1.0, np.float32)
    for a, b, k in COPY:
        pix, t = cube.route(a, b)
        mine = (t > 0.055) & (t < 0.945) | (copy[pix] < 0)
        copy[pix[mine]] = k + t[mine]
    carbon = np.flatnonzero(copy >= 0)
    small = []
    for a, b in SMALL:
        pix, t = cube.route(a, b)
        axis = {4: 0, 2: 1, 1: 2}[a ^ b]
        p, sides = np.abs(cube.xyz[pix]), [j for j in range(3) if j != axis]
        one = (p[:, sides[0]] < 1.12) & (t > 0.12) & (t < 0.88)  # half height
        pix, t = pix[one], (t[one] - 0.12) / 0.76
        ink = _letters(rng, t)
        small.append((pix[ink], t[ink]))
    top = cube.corner_xyz[7] * np.array([0.87, 0.66, 0.87], np.float32)
    lamp = np.flatnonzero(g.post & (np.abs(cube.xyz[:, 1] - top[1]) < 0.055) & (g.x > 0) & (g.z > 0))
    return {
        "hero": Hero("bass", 50, 420), "score": Score(), "up": g.up, "line": line, "pos": where[line],
        "outer": second[line], "small": small, "carbon": carbon, "copied": copy[carbon], "x": g.x.astype(np.float32),
        "keys": np.flatnonzero(cube.posts & (g.x * g.z > 0)), "bass": 0.0, "key": 9.0, "carriage": 9.0, "lamp": lamp, "glass": np.flatnonzero(cube.posts & (g.x > 0) & (g.z > 0)),
        "wide": (g.x - g.z) / 2 + 0.12 * g.y, "typed": np.array([0.3, 0.0, 0.0, 0.0, 0.0]), "row": 0,
        "slabs": [], "slide": 0.0, "since": 9.0, "fist": 9.0, "hush": 9.0, "scene": 0, "erase": 0.0, "count": 0,
    }


def _shout(m, where, repeat, teeth, level):
    """Brightness of the typed slabs at this many edges back from the caret. Newest first."""
    q = where + m["slide"]
    ends = np.cumsum(m["slabs"])
    n = np.searchsorted(ends, q, side="right")
    n_ = np.minimum(n, len(ends) - 1)
    gap = 0.045 if repeat else 0.075
    on = (n < len(ends)) & (ends[n_] - q > gap)
    old = 0.27 + 0.45 * m["bass"]  # the bass keeps the ink of the older ones wet
    out = on * np.where(n == 0, 0.62 + 0.38 * level, np.where(n == 1, max(old, 0.60), np.where(n == 2, max(old, 0.42), old)))
    if teeth:  # an open growl cuts teeth in the newest slab
        out = out * np.where((n == 0) & (q * 11 % 1 > 0.72), 0, 1)
    return out


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["slabs"].clear(), m["typed"].fill(0.0)
        m.update(slide=0.0, fist=9.0, hush=9.0, scene=0, key=9.0, carriage=9.0)
    alive = min(1.0, 4 * f.energy)
    storm = float(np.clip((s.storm - 0.6) / 0.25, 0, 1))
    m["since"] += beats
    m["fist"] += beats
    m["hush"] += beats
    m["key"] += beats
    m["carriage"] += beats
    m["bass"] += (ear.rumble * s.drive - m["bass"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > m["bass"] else 0.14)))
    if ear.kick and s.drive > 0.4 and m["key"] > 0.7:
        m["key"] = 0.0
    if ear.snap and s.drive > 0.4 and m["carriage"] > 1.6 and m["key"] > 0.2 and m["fist"] > 1:
        m["carriage"] = 0.0

    # --- the fist on the key ------------------------------------------------------------
    if s.drop:
        m["fist"], m["hush"], m["scene"] = 0.0, 9.0, 0
        m["slabs"] = [0.8, 0.45, 0.7]
    elif s.scene != m["scene"]:
        m["scene"] = s.scene
        if storm > 0.5 and s.since > 24:
            m["fist"], m["hush"] = 0.0, 0.0
    before = m["hush"] - beats
    if before < 2 <= m["hush"] and storm > 0.5:  # and again: it's back on
        m["fist"] = 0.0
        m["slabs"] = [0.9, 0.5]
    quiet = m["hush"] < 2
    scene = m["scene"] % 4
    giant = storm > 0.5 and s.drops >= 2 and scene in (0, 2, 3)
    repeat = storm > 0.5 and not giant and scene == 2
    both = storm > 0.5 and scene == 1

    # --- how loud the writing is: nothing, one word, a sentence, shouting ------------------
    caps = 0
    if s.drive > 0.5:
        caps = 4 if storm > 0.5 else 1 if s.opened < 20 else 2 if s.opened < 44 else 3
        if s.opened < 12 and not s.drops:
            caps = 0
    room = {0: 0.0, 1: 0.9, 2: 1.9, 3: 2.9, 4: 3.6}[caps] * (0.65 if both else 1.0)
    m["slide"] *= np.exp(-beats / 0.13)
    least = 0.23 if repeat else 0.45 if storm > 0.5 else 0.9
    strike = h.note or ear.kick and storm > 0.5 or repeat and (ear.beat or ear.snap)
    if caps and not quiet and strike and m["since"] > least:
        size = 0.24 if repeat else float(np.clip(0.26 + 0.24 * min(2.0, m["since"]) + 0.25 * h.pitch, 0.3, 0.95))
        size *= 1.0 if storm > 0.5 else 0.7
        m["slabs"].insert(0, size)
        m["slide"], m["since"] = m["slide"] + size, 0.0
        m["count"] += 1
    while len(m["slabs"]) > 1 and sum(m["slabs"]) - m["slide"] > room + m["slabs"][-1]:
        m["slabs"].pop()
    if not caps and m["slabs"]:  # rubbed out, a slab each beat
        m["erase"] += beats
        if m["erase"] > 1:
            m["slabs"].pop()
            m["erase"] = 0.0

    # --- lower case ------------------------------------------------------------------------
    if (ear.kick or ear.snap or ear.beat or h.note) and alive > 0.1:
        row = m["row"]
        m["typed"][row] += 0.10 + 0.05 * ear.air
        if m["typed"][row] > 1.05:
            m["row"] = row = (row + 1) % len(m["small"])
            m["typed"][row] = 0.0  # a full page stays up, and is typed over line by line
    grey = (0.95 if quiet else 0.80 if storm < 0.5 else 0.25) * (0.35 + 0.65 * alive)
    for (pix, t), upto in zip(m["small"], m["typed"]):
        on = (t < upto) | quiet  # the whole page at once, just before the fist
        fresh = on & (t > upto - 0.12)
        rgb[pix] += c["type"] * (grey * (on + 0.7 * fresh))[:, None]

    # --- upper case -------------------------------------------------------------------------
    if m["slabs"] and not quiet:
        loud = 1.0 if storm > 0.5 else 0.72 if caps else 0.3
        teeth = h.pitch > 0.55 and storm > 0.5
        if giant:  # planks across the whole frame, shoved along by the same strokes
            x = m["wide"] + 1.2
            sizes = np.array(m["slabs"][:5])
            q = np.maximum((x if scene != 3 else 2.4 - x) * 1.15, 0)
            keep, m["slabs"] = m["slabs"], list(sizes * 0.85)
            slide, m["slide"] = m["slide"], m["slide"] * 0.85
            lit = _shout(m, q, False, teeth, h.level)
            m["slabs"], m["slide"] = keep, slide
            n = np.searchsorted(np.cumsum(sizes * 0.85), q + slide * 0.85, side="right")
            odd = (n + m["count"]) % 2 == 0  # a plank keeps its turn as it's shoved along
            if scene == 2:  # some hang from the top and the rest stand on the floor
                lit = lit * np.where(odd, m["up"] > 0.56, m["up"] < 0.44)
            else:
                lit = lit * odd
            rgb += c["bone"] * (lit * loud)[:, None]
        else:
            back = (CARET - m["pos"]) % 6
            lit = _shout(m, back, repeat, teeth, h.level)
            if both:
                lit = np.maximum(lit, _shout(m, (m["pos"] - CARET - 0.06) % 6, repeat, teeth, h.level))
            lit = lit * (np.minimum(back, 6 - back) < room if both else back < room)
            if caps and caps < 2:
                lit = lit * m["outer"]
            if caps > 1:  # the carbon copy, a shorter piece of the same sentence
                away = (CARET - m["copied"]) % 6
                under = _shout(m, away, repeat, False, h.level) * (away < (2.9 if storm > 0.5 else 1.0 + 1.2 * m["bass"]))
                rgb[m["carbon"]] = np.maximum(rgb[m["carbon"]], c["type"] * (np.minimum(under * 1.2, 0.8) * loud)[:, None])
            pix = m["line"]
            rgb[pix] = np.maximum(rgb[pix], c["bone"] * (lit * loud)[:, None])

    # The snare throws the carriage: a hard grey upright crosses the whole machine from right to left
    if m["carriage"] < 1.3 and not quiet:
        spot = 1.1 - 2.2 * (m["carriage"] / 1.1)
        hit = np.flatnonzero(np.abs(m["x"] - spot) < 0.15)
        rgb[hit] = np.maximum(rgb[hit], (0.35 * c["bone"] + 0.65 * c["type"]) * (0.95 * s.drive * alive))

    # The key going down: a hard bar of light from the top to the floor in half a beat
    if m["fist"] < 0.75:
        y = 1.05 - m["fist"] / 0.5
        rgb[np.abs(m["up"] - max(y, 0.04)) < 0.13] = c["bone"] * (1.0 if m["fist"] < 0.55 else 0.5)
    rgb *= s.light

    # --- the lamp: always the only colour, with darkness kept round it -------------------------
    if not giant:
        rgb[m["glass"]] = 0
    if m["key"] < 1.4 and not quiet:  # the kick: a key slammed down the posts, squashed on the floor and gone
        top = 0.60 - 0.42 * min(1.0, m["key"] / 0.25)
        tall = 0.26 * np.clip((1.4 - m["key"]) / 0.9, 0, 1)
        y = m["up"][m["keys"]]
        hit = m["keys"][(y < top + tall) & (y > top - 0.16)]
        rgb[hit] = np.maximum(rgb[hit], c["bone"] * (0.95 * s.drive * alive * s.light))
    glow = (not quiet) * (0.75 + 0.25 * h.level) * max(s.hero_light, 0.35)
    rgb[m["lamp"]] = c["lamp"] * glow
