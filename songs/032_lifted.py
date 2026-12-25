"""A paper lantern let go, then the sky full of them.

Each lantern is a real solid, wider at the crown, with dark bamboo ribs and a flame at its mouth. It's lit only
where the frame cuts it. The intro is one lantern on its thread over black water. Others join as the song
opens up. The voice is the flame: every syllable hands it to the next lantern, which burns white-gold.
In a breakdown the others leave and one floats, with its reflection broken on the bottom rails.
On the drop every flame flares at once, white-gold, every thread is let go and they shoot up together, then climb in lifts, one puff a beat.
Eight bars on, the wind changes: they wheel round the cube, or the cube itself becomes one huge swaying
lantern, or they stream away sideways. The order differs after each drop, and later drops hold more lanterns.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, turned

API = 1
SONG = {"title": "Lifted", "artist": "Ardalan/Claire George", "bpm": 172, "seconds": 231}
SWATCHES = {"flame": "#ffe2a0", "paper": "#ff7a18", "coral": "#ff2a20", "rose": "#f01860", "dusk": "#2416a8"}
KNOBS = {"lanterns": Knob(1.0, 0.3, 1.5), "lift": Knob(1.0, 0.2, 2.0), "water": Knob(1.0, 0, 1.5)}
PADS = {"let go": Pad("fire", "flame"), "one lantern": Pad("hold", "paper")}
MANY = 18
LOW, HIGH = -1.85, 1.95  # out of sight below and above


def setup(cube):
    rng = cube.rng
    return {
        "hero": Hero("voice", 280, 900), "score": Score(), "at": Place(cube),
        "xyz": cube.xyz.astype(np.float32),
        # Homes round the square, 0-8: even ones are posts, odd ones the middle of a side
        "home": np.array([4, 0, 2, 6, 1, 5, 3, 7, 0, 4, 2, 6, 3, 7, 1, 5, 0, 4], float),
        "y": np.concatenate(([-0.75], rng.uniform(LOW, HIGH, MANY - 1))),
        "pace": np.concatenate(([0.8], rng.uniform(0.75, 1.25, MANY - 1))),
        "sway": rng.random(MANY) * 6.28, "size": np.concatenate(([1.15], rng.uniform(0.8, 1.1, MANY - 1))),
        "here": np.arange(MANY) == 0, "glow": np.zeros(MANY), "with": 0,
        "clock": 0.0, "wind": 0.0, "lean": 0.0, "puff": 0.0, "rush": 0.0, "thread": 1.0, "giant": 0.0,
        "kick": 0.0, "snap": 0.0, "wait": 9.0, "rise": 0.0,
    }


def square(home):
    """A point on the square seen from above, for a place 0-8 round it."""
    a = home % 8
    k, u = (a // 2).astype(int), a % 2 - 1 + 1.0
    cx, cz = np.array([-1, 1, 1, -1, -1]), np.array([-1, -1, 1, 1, -1])
    return 1.2 * (cx[k] + (cx[k + 1] - cx[k]) * u / 2), 1.2 * (cz[k] + (cz[k + 1] - cz[k]) * u / 2)


def render(f, rgb):
    m, c, k = f.state, f.colour, f.knob
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        m["glow"][:] = 0
        m.update(rush=0.0, puff=0.0, giant=0.0, lean=0.0)
    live = min(1.0, 3 * f.energy)
    storm = s.storm

    def ease(name, to, over):
        m[name] += (to - m[name]) * (1 - np.exp(-beats / over))

    # --- which sky is it ---
    scene = (s.scene + s.drops - 1) % 4 if storm > 0.6 and s.drops else -1
    if s.since < 14:
        scene = 0  # every drop begins by letting go
    if f.pad["one lantern"].held:
        scene = 2
    if storm > 0.6:
        want = min(MANY, 9 + 3 * s.drops)
    elif s.drive > 0.5:
        want = min(8, 2 + s.opened // 24 + s.drops)
    else:
        want = 1 + (s.calm < 6) * s.drops
    want = int(np.clip(round(want * k["lanterns"]), 1, MANY))

    # --- what lifts them ---
    if ear.beat and s.drive > 0.4:
        m["puff"] = 1.0
    m["kick"] = 1.0 if ear.kick else m["kick"] * np.exp(-beats / 0.5)
    m["snap"] = 1.0 if ear.snap else m["snap"] * np.exp(-beats / 0.5)
    if s.drop or f.pad["let go"].pressed:
        m["rush"], m["thread"] = 1.0, 0.0
        m["here"][:want] = True
        # Held down along the ground in two rows, the posts first
        row = np.arange(want)
        m["y"][:want] = np.where(row < 4, -0.70, np.where(row < 8, -1.15, -1.35 - 0.10 * row))
        if s.drops >= 3:  # by now there's a second storey of them already up there
            m["y"][8:min(want, 12)] = 0.55
            m["y"][12:min(want, 16)] = 1.05
        m["lean"] = m["giant"] = m["wind"] = 0.0
    speed = 0.035 + 0.05 * s.drive + (0.05 + 0.42 * m["puff"]) * storm + 0.9 * m["rush"]
    m["puff"] *= np.exp(-beats / 0.35)
    m["rush"] *= np.exp(-beats / 1.2)
    ease("thread", float(storm < 0.3), 8)
    ease("giant", float(scene == 2), 1.0)
    ease("lean", 0.75 if scene == 3 else 0.0, 3)
    if scene == 1:
        m["wind"] += beats * 0.34 * (1 if s.drops % 2 else -1)
    else:  # the wind drops and they settle over the nearest posts
        ease("wind", 2 * round(m["wind"] / 2), 5)
    m["clock"] += beats
    m["rise"] += beats * (0.10 + 0.35 * m["puff"])
    y, here, t = m["y"], m["here"], m["clock"]
    climb = beats * speed * k["lift"] * m["pace"]
    if storm < 0.3 and s.drive < 0.5:  # alone, the first one hangs in the air
        climb[0] = beats * 0.12 * (0.1 + 0.35 * np.sin(t * 0.10) - y[0]) if s.drops else climb[0] * 0.7
        climb[1:] *= 3
    # Don't linger where there's nothing to light: outside the cube, or halfway up a side with no post
    bare = np.abs(m["home"] % 2 - 1) < 0.5
    y += climb * np.where(np.abs(y) > 1.45, 5.0, np.where(bare & (np.abs(y) < 0.7), 3.0, 1.0))
    over = y > HIGH
    y[over] = LOW
    here[over] = False
    here |= (np.arange(MANY) < want) & (y < LOW + 0.3)

    # --- the voice hands the flame on ---
    glow = m["glow"]
    m["wait"] += beats
    seen = np.flatnonzero(here & (np.abs(y) < 1.35))
    if h.note and m["wait"] > 0.45 and len(seen):
        later = seen[seen > m["with"]]
        m["with"], m["wait"] = int(later[0] if len(later) else seen[0]), 0.0
    glow *= np.exp(-beats / 0.8)
    if h.on or m["wait"] < 0.4:
        glow[m["with"]] = max(glow[m["with"]], 0.35 + 0.65 * h.level)

    # --- lanterns ---
    p = m["xyz"] if abs(m["lean"]) < 0.01 else turned(m["xyz"], roll=m["lean"])
    px, py, pz = p.T
    hx, hz = square(m["home"] + m["wind"])
    hx = hx + 0.10 * np.sin(t * 0.21 + m["sway"])
    hz = hz + 0.10 * np.cos(t * 0.17 + 2 * m["sway"])
    # Every flame flares as the threads are let go: full for a beat, then back to coloured paper. The crowns keep their colour
    flare = float(np.clip(1.4 - s.since / 2, 0, 1)) * live
    crowd = 1.0 - 0.28 * storm * (s.drops >= 3) * (1 - flare)
    hx, hz, high = hx.astype(np.float32), hz.astype(np.float32), y.astype(np.float32)  # keeps the sums quick
    hues = (c["paper"], c["coral"], c["paper"], c["rose"])
    away = 1 - 0.95 * m["giant"]
    voice = np.zeros_like(rgb)
    below = -1.6 if m["thread"] > 0.05 else 0.0
    for i in np.flatnonzero(here):
        if away < 0.1:
            break  # the huge one has taken over
        tall, wide = float(1.10 * m["size"][i] * crowd), float(0.62 * m["size"][i] * crowd)
        up = (py - high[i]) / tall + 0.5
        near = np.flatnonzero((up > below) & (up < 1.0) & (np.abs(px - hx[i]) < wide) & (np.abs(pz - hz[i]) < wide))
        q = up[near]
        out = np.hypot(px[near] - hx[i], pz[near] - hz[i])
        body = (q > 0) & (out < wide * (0.62 + 0.38 * np.clip(q, 0, 1)))
        a, q1 = near[body], q[body]
        ribs = np.where(np.abs(q1 * 4 % 1 - 0.5) < 0.38, 1.0, 0.06)
        flicker = 0.88 + 0.12 * np.sin(t * 2.3 + m["sway"][i] * 5)
        hit = m["kick"] if i % 2 == 0 else m["snap"]
        level = (0.75 + 0.15 * storm + 0.45 * hit * s.drive) * flicker * (0.35 + 0.65 * live)
        warm = np.clip(1.3 - 0.9 * q1, 0.35, 1) * ribs * level * away
        rgb[a] += (warm * (1 + 0.3 * flare) * (1 - flare * (q1 < 0.62 * flare)))[:, None] * hues[i % 4]
        if flare > 0.02:
            rgb[a] += (np.clip((0.62 * flare - q1) * 8, 0, 1) * ribs * flare)[:, None] * c["flame"]
        if glow[i] > 0.02:  # the flame fills it from the mouth up
            fill = np.clip((0.35 + 0.9 * glow[i] - q1) * 8, 0, 1) * ribs * glow[i]
            voice[a] += fill[:, None] * c["flame"]
        if m["thread"] > 0.05:
            line = near[(q <= 0) & (out < 0.17)]
            rgb[line] += 0.35 * m["thread"] * live * c["rose"]

    # --- one huge lantern, with the cube for its frame ---
    if m["giant"] > 0.02:
        q = turned(m["xyz"], roll=0.30 * np.sin(t * 0.196), pitch=0.30 * np.cos(t * 0.196))
        climbing = (q[:, 1] / 0.86 - m["rise"]) % 1.0
        rib = inside(np.abs(climbing - 0.5) - (0.10 + 0.07 * m["kick"]), 0.02)
        height = np.clip(q[:, 1] / 2.8 + 0.5, 0, 1)[:, None]
        rgb += (rib * m["giant"] * (0.7 + 0.3 * m["kick"]))[:, None] * (c["paper"] * (1 - height) + c["rose"] * height)
        heart = inside(np.abs(q[:, 1] + 0.1) - 0.42 * h.level, 0.03) * g.post * (g.quarter % 2 == m["with"] % 2)
        voice += (heart * m["giant"] * h.shine)[:, None] * c["flame"]

    # --- black water: broken reflections on the bottom rails, only when it's calm ---
    still = (1 - storm) * k["water"] * live
    if still > 0.03:
        x, yy, z = m["xyz"].T
        a = np.flatnonzero(yy < -1.12)
        mirror = np.zeros(len(a))
        for i in np.flatnonzero(here & (y > -1.2))[:5]:
            off = np.hypot(x[a] - hx[i], z[a] - hz[i])
            mirror += np.clip(1.5 - off / 0.8, 0, 1) * (0.35 + glow[i])
        ripple = np.sin((x[a] + z[a]) * 17 + t * 0.9) + np.sin((x[a] - z[a]) * 11 - t * 0.6) > 0.35
        rgb[a] += (0.9 * still * mirror * ripple)[:, None] * c["dusk"]

    rgb *= s.light * (1 - 0.3 * h.shine)
    # The flame replaces the paper's colour, so it reads as white heat
    cover = np.clip(voice.max(axis=1), 0, 1)[:, None] * s.hero_light
    rgb *= 1 - cover
    rgb += voice * s.hero_light
