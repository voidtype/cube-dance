"""A shelf of tiny monuments brought home. A leaning tower, a dome, a gate and a windmill, each in its own faded holiday
colour, sit thumb-high on different edges of the front, and the voice picks them up one after another. As the song
fills out they grow. At the drop each swells to the full size of the cube where it stands: storeys climb a tower that
sways with the beat, ribs open out over a dome, columns shoot up into a gate, sails swing round. Then it shrinks back to
its shelf with a gold glint left on top and the next one goes up. In the second drop two places are remembered at once."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Souvenirs", "artist": "Etherwood, Zara Kershaw", "bpm": 175.01, "seconds": 250}
SWATCHES = {"tower": "#f0602a", "dome": "#16b8a2", "gate": "#e8507c", "mill": "#4a8cff", "gold": "#ffb21f",
            "cream": "#ffe6bd"}
TOWER, DOME, GATE, MILL = range(4)
COLOURS = ("tower", "dome", "gate", "mill")
SHELF = np.array([[-0.86, -0.12], [0.30, 0.84], [-0.28, -0.84], [0.86, 0.22]])      # where each one lives, front on
SMALL = 0.27


def setup(cube):
    g = Place(cube)
    face = np.abs(g.z) > 0.7
    return {"score": Score(), "hero": Hero("voice", 280, 1200), "at": g, "front": np.flatnonzero(g.z > 0.7),
            "back": np.flatnonzero(g.z < -0.7), "side": np.flatnonzero(~face), "size": np.zeros(4), "gold": np.zeros(4),
            "told": np.zeros(4), "voice": np.zeros(6), "word": 0, "now": 0, "began": 0, "kick": 0.0, "snap": 0.0,
            "turn": 0.0, "sway": 0.0, "climb": 0, "walk": 0.0, "goal": 0.0, "was": 0}


def monument(kind, u, v, st):
    """One monument in its own frame, -1 to 1 each way: is it lit there, which part is it, and how brightly."""
    if kind == TOWER:                 # four storeys, all leaning
        level = (v + 0.30 * (0.7 + st["sway"]) * u + 1) * 2.0
        part = np.clip(level.astype(int), 0, 3)
        on = level % 1.0 < 0.62
        glow = np.where(part == st["climb"] % 4, 1.0, 0.0)
    elif kind == DOME:                # ribs from the middle of the floor, and the drum they stand on
        rib = (np.arctan2(u, v + 1.0) / np.pi + 0.5) * 7
        part = np.clip(rib.astype(int), 0, 6) % 6
        on = (rib % 1.0 < 0.56) & (v > -0.7) | (v < -0.7) & (np.abs(u) < 0.82)
        out = np.hypot(u, v + 1.0)
        glow = (np.abs(out - 2.3 * (1 - st["kick"])) < 0.28) * 1.0
    elif kind == GATE:                # two columns that shoot up on the kick, a toothed lintel, steps
        column, lintel = np.abs(u) > 0.62, v > 0.7
        part = np.where(lintel, 2 + (u > 0), np.where(column, u > 0, 4))
        on = np.where(lintel, (u * 4.5 + 0.3) % 1.0 < 0.62, np.where(column, True, np.abs(u) > 0.36))
        glow = (column & (np.abs(v + 1 - 2.6 * (1 - st["kick"])) < 0.40)) * 1.0
    else:                             # four broad sails
        sail = np.arctan2(v, u) / np.pi * 2 - st["turn"]
        part = np.floor(sail).astype(int) % 4
        on = sail % 1.0 < 0.46
        glow = (sail % 1.0 > 0.33) * 1.0
    return on, part, glow


def draw(rgb, lights, x, y, kind, size, st, c, light, words, burn):
    """Put a monument on these lights at any size from the shelf to the whole face."""
    k = SMALL + (1.02 - SMALL) * size
    mid = SHELF[kind] * (1 - size)
    u, v = (x - mid[0]) / k, (y - mid[1]) / k
    here = (np.abs(u) < 1) & (np.abs(v) < 1)
    idx, u, v = lights[here], u[here], v[here]
    if not len(idx):
        return
    on, part, glow = monument(kind, u, v, st)
    own = c[COLOURS[kind]]
    rgb[idx] += own * (on * light * (0.70 + burn * glow))[:, None]
    rgb[idx] += c["cream"] * (on * light * words[part] * 0.75)[:, None]
    cap = (v > 0.62) & (np.abs(u) < (0.55 if size < 0.5 else 0.16))
    rgb[idx[cap]] = c["gold"] * min(1.0, st["gold"][kind]) * min(1.0, 1.3 * light) + rgb[idx[cap]] * (1 - min(1.0, st["gold"][kind]))


def render(f, rgb):
    st, c = f.state, f.colour
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["size"][:], st["gold"][:] = 0, 0
    alive = min(1.0, 3 * f.energy)
    power = max(s.storm, 0.9 * s.drive)
    big = s.storm > 0.6 or s.drops > 0 and s.drive > 0.85
    hold = float(np.clip((s.togo - 11) / 6, 0, 1)) if s.togo < 90 else 1.0
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.55)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.45)
    kick, snap = st["kick"], st["snap"]

    # --- the voice picks things up. Each word lights the next part of what it's holding
    if h.note:
        st["voice"][st["word"] % 6] = 1.0
        st["word"] += 1
    st["voice"] *= np.exp(-beats / 1.1)
    st["was"] += int(ear.beat)
    stay = (4 if s.drops >= 2 and s.scene % 2 else 8) if big else 16
    if s.drop or st["was"] - st["began"] >= stay:
        if big or s.drop:
            st["gold"][st["now"]] = 1.4                  # it's been: leave a glint on it
        st["now"] = TOWER if s.drop and s.drops < 2 else (st["now"] + 1) % 4
        st["began"] = st["was"]
    now, other = st["now"], (st["now"] + 2) % 4
    st["gold"] = np.maximum(st["gold"] - beats * 0.02, np.minimum(st["gold"], 0.75))
    # How big each one stands
    goal = np.zeros(4)
    goal[now] = 1.0 if big else 0.30 + 0.35 * power + 0.15 * min(1.0, h.held)
    goal[now] *= hold
    if s.drop:
        st["size"][now] = 0.55
    st["size"] += (goal - st["size"]) * (1 - np.exp(-beats / (0.22 if big else 1.2)))
    st["told"] += ((np.arange(4) == now) - st["told"]) * (1 - np.exp(-beats / 0.5))

    # --- how they move
    if ear.beat:
        st["climb"] += 1
        st["goal"] += 1 / 3
    st["walk"] += (st["goal"] - st["walk"]) * (1 - np.exp(-beats / 0.15))
    st["sway"] = np.sin(np.pi * (st["was"] + min(1.0, 1 - kick)) / 2) * (0.4 + 1.2 * power)
    st["turn"] = (st["turn"] + beats * (0.10 + 0.55 * power * (0.35 + kick))) % 4

    x, y = g.x, g.y
    front, back, side = st["front"], st["back"], st["side"]
    # The shelf: those that aren't being held stand small and quiet on the front
    for kind in range(4):
        full = st["size"][kind]
        light = alive * (0.34 + 0.66 * st["told"][kind]) * (0.35 + 0.65 * hold) * (0.80 + 0.28 * kick * power)
        if kind != now and full < 0.1 and st["size"][now] > 0.5:      # tucked behind the big one: only its glint shows
            tip = (np.abs(x[front] - SHELF[kind, 0]) < 0.15) & (np.abs(y[front] - SHELF[kind, 1]) < 0.15)
            rgb[front[tip]] = c["gold"] * (min(1.0, st["gold"][kind]) * alive * 0.8)
            continue
        draw(rgb, front, x[front], y[front], kind, full, st, c, light, st["voice"], 0.55 * power)
    # The far side remembers the same place, and in the second drop a different one
    if power > 0.4:
        kind = other if s.drops >= 2 else now
        draw(rgb, back, x[back], y[back], kind, st["size"][now], st, c, (0.55 if s.drops >= 2 else 0.16) * alive * power * hold, st["voice"] * 0.3, 0.6)

    # --- the road between them: tiles down the sides, a step nearer the crowd on every kick
    tile = ((g.z[side] + 1) * 1.5 - st["walk"]) % 1.0
    tone = c[COLOURS[other if s.drops >= 2 else now]]
    rgb[side] += tone * ((tile < 0.30 + 0.15 * ear.rumble) * (0.09 + 0.86 * kick) * power * alive * hold)[:, None]
    # The backbeat is a flash of gold in the corners the crowd can see
    corner = f.cube.corners & (g.z > 0.7)
    top = (y > 0) if ear.beats % 4 < 2 else (y < 0)
    rgb += c["gold"] * (corner * top * snap * power * alive * hold * 0.85)[:, None]
    # The drop: a snapshot frame that shuts in from the outside for a beat and a half
    if s.since < 2:
        shut = np.abs(g.y) > 0.72 + 0.14 * s.since
        rgb += c["cream"] * (shut * np.clip(1 - s.since / 2, 0, 1) * 0.8)[:, None]
    rgb *= max(s.light, 0.0) + (1 - s.light) * s.hero_light * 0.4
