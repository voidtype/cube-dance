"""The machine in the shoe shop that let you see your own toes. Two stout brown shoes stand in the front
corners, and up on top the glass goes swampy green, with ten little bones wiggling on the hats inside a dotted line
of stitches. Each kick stamps one shoe and each backbeat the other, and the green climbs the shins as the beat goes on.
Before a drop it all drains back into the shoes. Then the dial goes past the end: shins, knees, thighs and ribs shoot
up into a skeleton as tall as the cube, hands over its head, dancing in nothing but the shoes. The second time the
plate comes out as a negative, flesh glowing and bones black, and it keeps flipping. The tune lights one bone at a time.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Brown Shoes", "artist": "Nu:Logic", "bpm": 174, "seconds": 297}
SWATCHES = {"leather": "#a83206", "sole": "#4a1604", "stitch": "#ffb050", "swamp": "#2f9a10", "bone": "#c8ff9a",
            "plate": "#f4ffe0"}

BONES = ((0.17, 0.45), (0.49, 0.79), (0.83, 1.02))  # shin, thigh, and the hip up to the shoulder


def add(rgb, where, colour, amount):
    rgb[where] += np.asarray(amount, np.float32)[:, None] * colour


def setup(cube):
    g = Place(cube)
    col = np.flatnonzero((np.abs(g.x) > 0.7) & (np.abs(g.z) > 0.7))   # four posts with their corners
    glass = np.flatnonzero((g.y > 0.7) & (g.z > 0.7) & (np.abs(g.x) < 0.98))
    ribs = np.flatnonzero((g.y > 0.7) & (np.abs(g.x) > 0.7) & (np.abs(g.z) < 0.72))
    shoe = np.flatnonzero((g.y < -0.1) & (np.abs(g.z) > 0.3))
    slot = np.flatnonzero((g.y < -0.7) & (g.z > 0.7))
    return {"hero": Hero("lead", 330, 1100), "score": Score(), "at": g,
            "col": col, "glass": glass, "ribs": ribs, "shoe": shoe, "slot": slot,
            "stamp": np.zeros(2), "climb": 0.2, "wig": 0.0, "toe": np.zeros(10), "lit": np.zeros(12),
            "scan": 0.0, "pick": 0}


def bone(u, wide):
    """A long bone: knobs at both ends, a thinner shaft between, dark at the joints."""
    out = np.zeros(len(u), np.float32)
    for a, b in BONES:
        here = (u > a) & (u < b)
        knob = (u < a + 0.055) | (u > b - 0.055)
        out[here & (knob | ~wide)] = 1.0
    return out


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(climb=0.2, scan=0.0)
        st["toe"][:] = st["lit"][:] = st["stamp"][:] = 0
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive, s.storm
    party = s.since < 200 and storm > 0.5
    # the last bars before a drop: everything drains down into the shoes
    hold = float(np.clip((s.togo - 1) / 11, 0, 1)) if s.togo < 12 else 1.0

    st["stamp"] *= np.exp(-beats / 0.55)
    if ear.beat and drive > 0.4:
        st["stamp"][ear.beats % 2] = 1.0
    hop = st["stamp"] * (0.09 + 0.10 * storm)
    st["wig"] += beats * (0.25 + 1.0 * ear.air + 0.5 * drive)
    st["scan"] = (st["scan"] + beats / 16) % 1.0
    goal = 1.08 if party else (0.40 + 0.10 * min(3, s.opened // 48) + 0.10 * ear.rumble if drive > 0.4 and s.opened >= 48 else 0.2)
    goal = 0.15 + (goal - 0.15) * hold
    st["climb"] += (goal - st["climb"]) * (1 - np.exp(-beats / (0.7 if s.since < 8 else 1.5)))
    climb = st["climb"]

    # each note of the tune lights one toe, and one bone of the skeleton
    st["toe"] *= np.exp(-beats / 1.1)
    st["lit"] *= np.exp(-beats / 1.0)
    if h.note:
        st["pick"] += 1
        k = int(np.clip(h.pitch, 0, 0.999) * 5)
        st["toe"][[4 - k, 5 + k]] = 1.0
        side = st["pick"] % 2
        st["lit"][side * 3 + int(np.clip(h.pitch * 3, 0, 2))] = 1.0

    # --- the skeleton, up the posts ---
    i = st["col"]
    side = (g.x[i] > 0).astype(int)
    front = np.where(g.z[i] > 0, 1.0, 0.45)
    # the back pair dances the other way round, like a shadow on the wall
    lift = hop[np.where(g.z[i] > 0, side, 1 - side)]
    u = g.up[i] - lift * (1.1 - 0.7 * g.up[i])
    shape = bone(u, np.abs(g.x[i]) < 0.86)
    shape[(g.z[i] < 0) & (np.abs(g.z[i]) < 0.86)] = 0  # the pair behind is thinner
    flip = party and (s.drops % 2 == 0) and s.scene % 2 == 0 or party and s.scene % 4 == 3
    flesh = np.clip((climb - g.up[i]) * 30, 0, 1) * (u > 0.16)  # nothing but leather below the ankle
    up = shape * flesh
    pulse = 0.20 + 0.28 * ear.rumble * drive
    if flip:
        body, bones = flesh * (1 - shape) * (0.62 + 0.3 * ear.rumble), up * 0.0
    else:
        body, bones = flesh * (1 - shape) * pulse * (g.z[i] > 0) * (g.up[i] < 0.86), up * (0.50 + 0.35 * st["stamp"][side])
    if drive < 0.4 and not party:  # a slow look: only the slice under the lamp shows its bones
        see = np.clip(1.4 - np.abs(g.up[i] - 0.5 + 0.55 * np.cos(2 * np.pi * st["scan"])) / 0.16, 0, 1)
        bones, body = shape * see * 0.7, 0.22 * see + 0.0 * body
    add(rgb, i, c["swamp"], body * front * alive)
    add(rgb, i, c["bone"], bones * front * alive)
    surge = np.clip(1 - np.abs(climb - g.up[i]) / 0.05, 0, 1) * drive * (climb < 1)
    add(rgb, i, c["bone"], surge * front * 0.8 * alive)

    # --- ribs along the sides of the roof, breathing with the bass ---
    r = st["ribs"]
    if party or drive > 0.4:
        breath = 0.35 + 0.35 * ear.rumble
        rib = (np.abs((np.abs(g.z[r]) * 4.5 + 0.5) % 1 - 0.5) < breath / 2.4)
        rib = ~rib if flip else rib
        add(rgb, r, c["swamp"], rib * alive * hold * (0.75 * storm if party else 0.0))

    # --- the glass on top: ten toes, or ten fingers once it's dancing ---
    j = st["glass"]
    t = (g.x[j] / 0.98 + 1) * 5
    k = np.clip(t.astype(int), 0, 9)
    sway = 0.20 * np.sin(2 * np.pi * (st["wig"] * 0.5 + 0.23 * k)) * min(1.0, 0.35 + ear.air)
    toe = np.abs(t - k - 0.5 - sway) < 0.27
    low = g.y[j] < 0.86
    curl = np.sin(2 * np.pi * (st["wig"] * 0.5 + 0.37 * k)) > 0.45   # a curled toe loses its tip
    toe = toe & ~(low & curl)
    open_ = np.abs(g.x[j]) < 0.12 + 0.9 * hold
    glow = 0.17 + 0.10 * ear.air + 0.12 * storm
    add(rgb, j, c["swamp"], open_ * ~toe * (low | (s.storm < 0.5)) * glow * alive * (2.6 if flip else 1.0))
    add(rgb, j, c["bone"], open_ * toe * alive * (0.12 if flip else 0.42 + 0.22 * ear.crack * drive))
    stitch = (g.y[j] > 0.96) & ((t * 3 + st["wig"] * 0.25) % 1 < 0.4)
    add(rgb, j, c["stitch"], stitch * alive * 0.35 * hold)

    # --- the shoes: solid brown blocks that stamp, always there ---
    q = st["shoe"]
    sd = (g.x[q] > 0).astype(int)
    back = g.z[q] < 0
    beat = st["stamp"][np.where(back, 1 - sd, sd)]
    rise = hop[np.where(back, 1 - sd, sd)] * 2
    yy = g.y[q] - rise
    long_ = 0.42 - 0.22 * beat
    block = (yy < -0.70) & (yy > -1.02) & (np.abs(g.x[q]) > long_) & (np.abs(g.z[q]) > 0.45)
    ankle = (yy >= -0.70) & (yy < -0.56) & (np.abs(g.x[q]) > 0.7)
    far = np.where(back, 0.4, 1.0)
    solid = (block | ankle) * far * max(alive, 0.3)
    sole = yy < -0.93
    add(rgb, q, c["leather"], solid * ~sole * (0.55 + 0.45 * beat))
    add(rgb, q, c["sole"], solid * sole * 0.9)
    seam = block & (np.abs(yy + 0.74) < 0.05) & ((g.x[q] * 14 + g.z[q] * 14) % 1 < 0.45)
    add(rgb, q, c["stitch"], seam * far * alive * (0.5 + 0.5 * beat))

    # the slot between the shoes: green light leaks out on the bass
    e = st["slot"]
    leak = np.abs(g.x[e]) < 0.40 * ear.rumble
    add(rgb, e, c["swamp"], leak * alive * drive * hold * 0.6)

    dim = 0.45 + 0.55 * hold if s.since > 3 else 1.15
    rgb *= dim * (0.12 + 0.88 * s.light)

    # --- the tune, on top of it all ---
    add(rgb, j, c["plate"], toe * st["toe"][k] * s.hero_light)
    part = np.digitize(u, (0.47, 0.81))
    add(rgb, i, c["plate"], (g.z[i] > 0) * (g.up[i] < climb + 0.02) * shape * st["lit"][side * 3 + part] * storm * s.hero_light)
    np.clip(rgb, 0, 1, out=rgb)
