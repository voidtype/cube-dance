"""Arcade invaders, landing. Rows of blocky green creatures cling to the frame, two chords tall:
the outer chord is the body, the inner one the legs, which swap on every step. Before a drop they
shuffle right, shuffle left and come down a notch, faster and faster, while long white shots climb the
front posts and burst one of them. On the drop they hit the ground: every bass note eats a square bite
out of the hot orange floor. The second drop goes dark for four beats and then a red saucer has the whole front in
its beam, and the last does the same but the front face is one huge invader, with corners for eyes and a floor for a jaw.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Get Down to It", "artist": "Current Value", "bpm": 175, "seconds": 255}
SWATCHES = {"sick": "#5cff00", "bile": "#d8ff00", "shot": "#f4fff0", "ground": "#ff4a00", "saucer": "#ff0030",
            "toxin": "#00d873"}
PITCH = 0.65  # from one creature to the next, in units of half the cube
BITES = 10


def setup(cube):
    g = Place(cube)
    front, back = g.z > 0.68, g.z < -0.68
    tall = np.abs(g.y) < 0.74  # between the top and bottom frames
    level = ~tall
    side = level & (np.abs(g.x) > 0.68) & ~front & ~back
    u = np.where(side, g.z, g.x)
    outer = np.where(tall, np.abs(g.x) > 0.86, np.abs(g.y) > 0.86)
    weight = np.where(front, 1.0, np.where(back, 0.17, 0.5)).astype(np.float32)
    slot = np.clip(((u + 1) / 2 * BITES).astype(int), 0, BITES - 1)
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": g, "u": u.astype(np.float32),
            "outer": outer, "tall": tall, "top": level & (g.y > 0), "floor": level & (g.y < 0),
            "front": front, "weight": weight, "slot": slot, "right": g.x > 0,
            "order": cube.rng.permutation(BITES), "eaten": np.zeros(BITES, np.float32), "crunch": np.zeros(BITES),
            "bite": 0, "shots": [], "pops": [], "gun": 0, "kick": 0.0, "bass": 0.0, "fall": 9.0, "power": 0.0,
            "crowd": np.where(front, 1.0, np.where(back, 0.45, 0.75)).astype(np.float32), "which": 0}


def chorus(f, s):
    """Which drop this is, from the deck if it knows, so a jump into the middle of the song is right too."""
    song = f.track
    if song is None or not song.phrases or song.elapsed is None:
        return s.drops
    n, was = 0, ""
    for part in song.phrases:
        if part.time > song.elapsed + 0.3:
            break
        n += part.kind == "chorus" and was != "chorus"
        was = part.kind
    return max(1, n)


def add(rgb, amount, tone):
    lit = np.flatnonzero(amount)  # most lights are off
    rgb[lit] += amount[lit, None].astype(np.float32) * tone


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["shots"].clear(), st["pops"].clear()
        st["eaten"][:] = 0
    alive = min(1.0, 3 * f.energy)
    half = int(getattr(a, "beat", 0.0) > 0.5)
    n = max(0, ear.beats - s._began)
    landed = s.drops > 0 and s.drive > 0.45
    goal = 1.0 if landed else 0.0
    st["power"] += (goal - st["power"]) * (1 - np.exp(-beats / (0.15 if goal else 1.5)))
    power = st["power"]
    st["kick"] = 1.0 if ear.beat or ear.kick else st["kick"] * np.exp(-beats / 0.35)
    st["bass"] += (h.level - st["bass"]) * (1 - np.exp(-beats / 0.12))
    st["crunch"] *= np.exp(-beats / 0.4)
    st["fall"] = 0.0 if s.drop else st["fall"] + beats

    # --- the march: one step every two beats, then every beat, then every half
    if landed:
        step, down = 2 * n + half, n // 2
        if st["fall"] < 0.5:
            st["which"] = chorus(f, s)
        scene = (s.scene + (2, 0, 1, 3)[st["which"] % 4]) % 4
        low = 1.4 - 5.5 * st["fall"] if st["fall"] < 0.6 else -1.4
    else:
        b = n % 32
        step = b // 2 if b < 16 else b - 8 if b < 24 else 16 + 2 * (b - 24) + half
        down, scene = step // 4, -1
        low = 0.74 - 0.21 * (step // 4)  # there's a row along the top from the start
    hop = (step // 2 if landed else step) % 8
    hop = min(hop, 8 - hop)
    pose = step % 2
    way = np.where(g.y > 0, 1, -1) if scene == 3 else 1
    along = np.floor(((st["u"] - 0.11 * hop * way) / PITCH % 1.0) * 6)
    legs = (along % 2 == 0) if pose else (along % 2 == 1)
    crew = np.where(st["outer"], along < 5, legs & (along < 5))
    stack = np.floor(((g.y + 0.1625 * down * (-1 if scene == 3 else 1)) / PITCH % 1.0) * 4)
    climb = (stack >= 2) | (stack == 1) & (st["outer"] == bool(pose))
    ranks = np.where(st["tall"], climb, crew) & (g.y > low)
    if not landed:
        ranks &= ~st["floor"] | (low < -0.70)
    body = ranks * (st["weight"] if landed else st["crowd"]) * alive
    if scene == 2:  # room for the big one
        body = body * ~st["front"] * st["tall"]
    glow = 0.50 + 0.22 * st["kick"] + 0.28 * st["bass"] if landed else 0.62 + 0.30 * st["kick"]
    rows = ((g.y + 1) * 1.6).astype(int) % 2 == down % 2
    other = c["toxin"] if s.drops % 2 == 0 else c["bile"]
    add(rgb, body * rows * glow, c["sick"])
    add(rgb, body * ~rows * glow * 0.9, other)
    if st["fall"] < 0.6 and scene in (0, 3):  # the leading rank burns white as it falls
        add(rgb, (np.abs(g.y - low) < 0.16) * 1.0, c["shot"])

    # --- the ground, and the bites the bass takes out of it
    if landed and h.note:
        if st["eaten"].sum() >= BITES - 1:
            st["eaten"][:] = 0
        k = st["order"][st["bite"] % BITES]
        st["bite"] += 1
        st["eaten"][k] = 1.0
        st["crunch"][k] = 1.0
    if landed and scene != 2:
        rgb[st["floor"]] *= 1 - 0.95 * power
        left = (1 - st["eaten"])[st["slot"]] * st["floor"] * st["weight"]
        add(rgb, left * power * alive * (0.55 + 0.45 * st["bass"]), c["ground"])
        add(rgb, st["crunch"][st["slot"]] * st["floor"] * st["weight"], c["bile"])
    elif not landed:
        st["eaten"][:] = 0
        dash = (st["slot"] % 2 == 0) & st["floor"] & st["outer"] & st["front"]
        add(rgb, dash * 0.45 * alive, c["ground"])  # the ground waits

    # --- a red saucer that goes to and fro and lifts a post at each end
    if scene == 1:
        p = (n + getattr(a, "beat", 0.0)) % 8 / 4
        there = -1.1 + 2.2 * (p if p < 1 else 2 - p)
        ship = (np.abs(g.x - there) < 0.30) & st["top"] & st["front"]
        rgb[st["top"] & st["front"]] *= 0.12
        add(rgb, ship * 1.0, c["saucer"])
        add(rgb, (np.abs(g.x - there) < 0.09) * (st["top"] & st["front"]) * 1.0, c["shot"])
        beam = st["tall"] & st["front"] & (np.abs(g.x - there) < 0.75)
        bars = ((g.y * 3 - 2 * p * 4) % 1.0) < 0.6
        rgb[beam] *= 0.1
        add(rgb, beam * bars * (0.6 + 0.4 * st["bass"]), c["saucer"])
        if st["fall"] < 8:  # it arrives over everything at once, with white rungs racing up the beam
            rgb[~st["front"]] *= 0.05
            all_ = st["front"] & ~st["floor"]
            rgb[all_] = c["saucer"]
            rung = st["tall"] & st["front"] & ((g.y * 1.5 - 1.5 * st["fall"]) % 1.0 < 0.34)
            rgb[rung | ship] = c["shot"]

    # --- one invader as big as the cube: eyes, jaw, and legs that stamp
    if scene == 2:
        front = st["front"]
        blink = n % 16 == 15
        eye = front & (g.y > 0.50) & (np.abs(g.x) > 0.55)
        brow = front & st["top"] & ~st["outer"] & (np.abs(g.x) < 0.40)
        add(rgb, eye * (0.12 if blink else 0.75 + 0.25 * st["kick"]), c["saucer"])
        add(rgb, brow * (0.65 + 0.35 * st["bass"]), c["sick"])
        teeth = np.floor((g.x + 1) * 5) % 2 == n % 2
        add(rgb, front * st["floor"] * np.where(st["outer"], teeth, ~teeth) * (0.60 + 0.40 * st["bass"]), c["shot"])
        stamp = st["right"] == bool(n % 2)
        leg = front & st["tall"] & (g.y < 0.25)
        add(rgb, leg * np.where(stamp, g.y > -0.2, True) * (0.65 + 0.35 * st["kick"]), c["sick"])
        if st["fall"] < 8:  # it opens its mouth
            jaw = front & st["floor"] & (np.abs(g.x) < 0.15 + 0.5 * st["fall"])
            rgb[jaw] = c["shot"]

    # --- white shots climb the front posts, one on each snare
    if ear.snap and alive > 0.3 and (landed or not st["shots"]):
        st["gun"] ^= 1
        st["shots"] = st["shots"][-3:] + [[-1.0, st["gun"]]]
    for shot in st["shots"]:
        shot[0] += beats * (2.6 if landed else 1.3)
        mine = st["front"] & (st["right"] == bool(shot[1])) & (np.abs(g.x) > 0.68)
        if shot[0] > max(low + 0.2, 0.15 + 0.5 * shot[1]):
            st["pops"] = st["pops"][-3:] + [[0.0, shot[1], shot[0]]]
            shot[0] = 9.0
        add(rgb, mine * (np.abs(g.y - shot[0]) < (0.13 if landed else 0.30)) * 1.1, c["shot"])
    st["shots"] = [x for x in st["shots"] if x[0] < 2]
    for pop in st["pops"]:
        pop[0] += beats
        mine = st["front"] & (st["right"] == bool(pop[1])) & (np.abs(g.x) > 0.68)
        gap = np.abs(g.y - pop[2])
        rgb[mine & (gap < 0.32)] *= 0.05
        add(rgb, mine * (np.abs(gap - 0.42 * pop[0]) < 0.07) * (1 - pop[0]), c["shot"])
    st["pops"] = [x for x in st["pops"] if x[0] < 0.95]
    rgb *= s.light
    if landed and s.togo < 5:  # four dark beats, then the next one
        rgb *= 0.08 + 0.92 * float(np.clip((s.togo - 4) / 1.0, 0, 1))
