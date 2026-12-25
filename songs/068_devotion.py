"""A warehouse in 1993. Lighters in the dark, one laser in the smoke, and a floor full of hands.

Lighters: the voice and the stabs strike them. Each note throws up four tall flames round the
frame, low notes near the floor and high ones over the heads, and they burn as long as it holds.
In a breakdown the spent ones stay lit until the whole crowd is swaying in time.
The laser: a real fan has a source, so every beam here comes out of one point and what you see
is where its sheets cut the frame, hard green lines with curls of smoke caught between them, and black elsewhere. In
the intro it's one heavy beam looking round the room, resting on a whole roof edge, then on a pair of posts. On the drop it slams the whole ceiling solid
green, with black under it and the crowd's arms up, then cracks into a hand of cards that snaps,
tilts and moves to another wall. Every fourth scene it folds into two heavy blades, one swinging from the ceiling and one from the floor.
The rows: orange arms shoot up out of the floor, the front row on the kick, the back row on the
snare. Violet smoke hangs over it all. The next drop brings a red laser: two solid blades cross
from opposite corners, white-gold where they cut each other, and scissor shut. From there each has
half the room. If there's a third, it's the red that opens, down onto the floor.
Embers: once the laser is open, every note also lets one spark go, each from the next post round,
and it climbs on after the flame has died. The quiet parts stay clean, with no sparks.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Devotion", "artist": "Ed Solo", "bpm": 175, "seconds": 241}
SWATCHES = {"laser": "#12ff3c", "krypton": "#ff0a24", "flame": "#ff8a14", "wick": "#fff0b4",
            "gas": "#1c50ff", "skin": "#ff4a08", "smoke": "#5a2cc8"}
KNOBS = {"lighters": Knob(1.0, 0, 1.5), "laser": Knob(1.0, 0, 1.4), "smoke": Knob(0.8, 0, 1.5)}
PADS = {"open the fan": Pad("fire", "laser"), "lighters up": Pad("hold", "flame")}

# Where the laser stands: the axis its sheets run along, its place across and up, and where it aims
LASERS = [("z", 0.0, -1.25, 0.0), ("x", 0.0, 1.25, np.pi), ("z", -1.25, -1.2, 0.78), ("x", 1.25, -1.2, -0.78),
          ("z", -1.0, -1.0, 0.78), ("z", 1.0, -1.0, -0.78)]  # the last two stand in opposite corners
WIDE = [1.5, 1.45, 0.82, 0.82]


def setup(cube):
    at = Place(cube)
    fans = []
    for axis, across, up, aim in LASERS:
        side = (at.x if axis == "z" else at.z) - across
        rise = at.y - up
        turn = np.arctan2(side, rise) - aim
        fans.append(((turn + np.pi) % TAU - np.pi, np.hypot(side, rise) * 1.3))
    # Six rows of four lighters, from the floor to the ceiling. True marks one held on a post.
    places = []
    side = 1.3
    ring = [(1, 1), (1, -1), (-1, -1), (-1, 1)]
    mids = [(1, 0), (0, -1), (-1, 0), (0, 1)]
    for y in (-side, -0.72, -0.22, 0.28, 0.75, side):
        for px, pz in (mids if abs(y) == side else ring):
            places.append((px * side, y, pz * side, abs(y) != side))
    idx, off, who = [], [], []
    for i, (x, y, z, _) in enumerate(places):
        gap = cube.xyz - np.array((x, y, z), np.float32)
        close = np.flatnonzero(np.square(gap).sum(1) < 0.95**2)
        idx.append(close), off.append(gap[close]), who.append(np.full(len(close), i))
    x, y, z = at.x, at.y, at.z
    return {
        "hero": Hero("voice", 300, 1100), "score": Score(), "at": at, "fans": fans,
        "idx": np.concatenate(idx), "off": np.concatenate(off), "who": np.concatenate(who),
        "post": np.array([p[3] for p in places]), "px": np.array([p[0] for p in places]),
        "pz": np.array([p[2] for p in places]), "quirk": cube.rng.random(24) * TAU,
        "haze": (1.7 * x + 1.1 * z + 2.3 * y, 2.9 * z - 1.3 * x - 1.9 * y),
        # arms: a rail is a row of people a hand apart, and each reaches a little differently
        "arm_gap": np.abs((np.where(at.post, 0, x * 3 + z * 3)) % 1.0 - 0.5) < 0.27,
        "reach": 0.75 + 0.25 * np.sin(17 * x + 11 * z), "front": z > 0,
        "stick": np.flatnonzero(at.post), "stick_y": at.y[at.post],
        "whose": ((at.x > 0) * 2 + (at.z > 0))[at.post],
        "ember": np.full(4, 9.0), "life": np.zeros(4), "ember_no": 0,
        "strike": np.zeros(24), "burn": np.zeros(24), "row": 0, "jump": np.zeros(2),
        "time": 0.0, "open": 0.0, "split": 9.0, "kick_no": 0, "tilt": 0.0, "tilt_to": 0.0, "snap": 0.0, "breath": 1.0, "push": 0.0,
    }


def blade(turn, far, aim, spread):
    """A solid wedge of light with hard sides."""
    return np.clip(0.5 - (np.abs(turn - aim) - spread) * far / 0.04, 0, 1)


LOOKS = (0.85, 0.47, -0.47, -0.85, -0.47, 0.47)  # 0.47 is a whole roof edge, 0.85 the middle of two posts


def look(beat):
    """Where the lone beam points: it rests, drifting a little, then swings on over two beats."""
    n, part = int(np.floor(beat / 8)), beat % 8
    go = np.clip((part - 6) / 2, 0, 1)
    go = go * go * (3 - 2 * go)
    return LOOKS[n % 6] * (1 - go) + LOOKS[(n + 1) % 6] * go + 0.03 * np.sin(TAU * beat / 8)


def beams(turn, far, aim, spread, count, duty=0.0, swap=0):
    """The bright lines of a fan, and the lit smoke between every other pair.

    ``duty`` thickens the lines into slices, and at 1 they join into one solid wedge.
    """
    place = (turn - aim + spread) / (2 * spread) * count
    line = np.clip(np.round(place), 0, count)
    metres = np.abs(place - line) * 2 * spread / count * far
    inside = (place > 0) & (place < count)
    bright = np.clip(2.0 - metres / 0.045, 0, 1)
    if duty > 0:
        bright = np.maximum(bright, inside * (np.abs(place - line) <= 0.5 * duty))
    return bright, inside * (np.floor(place) % 2 == swap)


def cross(rgb, one, two, colour, other, both):
    """Two solids in front of everything else, with another colour where they cut each other."""
    meet = np.minimum(one, two)
    rgb *= (1 - 0.92 * np.clip(np.maximum(one, two), 0, 1))[:, None]
    rgb += colour * (one - meet)[:, None] + other * (two - meet)[:, None] + both * meet[:, None]


def render(f, rgb):
    m, c, k = f.state, f.colour, f.knob
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        m["strike"][:] = m["burn"][:] = 0
        m["jump"][:] = 0
        m["split"], m["open"] = 9.0, 0.0
        m["life"][:] = 0
    way = 0 if f.freeze else -1 if f.reverse else 1
    m["time"] += way * step
    beat = m["time"]
    alive = min(1.0, 3 * f.energy)
    hush = (1 - s.drive) * min(1.0, s.calm / 4)  # how much of a breakdown this is
    second, swapped = s.drops >= 2, s.drops >= 3 and s.drops % 2 == 1
    storm = float(np.clip((s.storm - 0.42) / 0.3, 0, 1))  # the fan stays folded until a drop
    # The room holds its breath for the last bar: the laser and the floor go, then the flames
    m["breath"] += (float(np.clip((s.togo - 1.2) / 3, 0, 1)) - m["breath"]) * (1 - np.exp(-f.dt / 0.03))
    act = min(3, s.opened // 32)

    # --- smoke, always rolling, never bright -------------------------------------
    a, b = m["haze"]
    roll = 0.5 + 0.5 * np.sin(a + 0.11 * beat + 1.4 * np.sin(b - 0.07 * beat))
    thick = np.clip((roll - 0.80) * 9, 0, 1)  # torn curls with black between them
    glow = k["smoke"] * alive * (0.03 + 0.42 * hush + 0.03 * storm)
    rgb += c["smoke"] * (thick * glow)[:, None]

    # --- hands, in rows -------------------------------------------------------------
    m["jump"] *= np.exp(-step / 0.55)
    if ear.beat and s.drive > 0.4:
        m["kick_no"] += 1
        m["jump"][m["kick_no"] % 2] = 1.0
        if storm > 0.5 and m["kick_no"] % 8 == 0:
            m["jump"][:] = 1.0
    if s.drop:
        m["jump"][:] = 1.0
    keen = s.drive * alive * (0.30 + 0.12 * act * (s.drops == 0) + 0.7 * storm)
    if keen > 0.01:
        up = np.where(m["front"], m["jump"][0], m["jump"][1])
        top = (0.04 + (0.16 + 0.30 * storm + 0.22 * (m["split"] < 1)) * up) * m["reach"]
        arm = np.clip((top - g.up) * 14, 0, 1) * (m["arm_gap"] | g.post)
        tip = np.exp(-np.square((g.up - top) / 0.03)) * g.post
        rgb += c["skin"] * (arm * (0.06 + 0.9 * up) * keen)[:, None]
        rgb += c["flame"] * (tip * up * keen * 0.9)[:, None]

    # --- the laser --------------------------------------------------------------------
    m["split"] += step
    m["snap"] *= np.exp(-step / 0.7)
    if s.drop or f.pad["open the fan"].pressed:
        m["split"], m["open"], m["tilt"], m["tilt_to"] = 0.0, 0.0, 0.0, 0.0
    # The pad always opens the fan at once, even in silence or in the dark before a drop
    m["push"] = 1.0 if f.pad["open the fan"].pressed else m["push"] * (m["split"] < 8) * (not s.drop)
    if ear.beat and storm > 0.4 and m["split"] > 4:
        if m["kick_no"] % 2 == 0:
            m["snap"] = 1.0
        if m["kick_no"] % 4 == 0:
            m["tilt_to"] = (0.0, 0.32, 0.0, -0.32)[m["kick_no"] // 4 % 4]
    m["tilt"] += (m["tilt_to"] - m["tilt"]) * (1 - np.exp(-step / 0.35))
    scene = (s.scene + second) % 4 if m["split"] > 4 else (1 if second else 0)
    split = m["split"]
    if storm > 0.02 or split < 8:
        power = max(storm, split < 8) * k["laser"] * max(alive, m["push"])
        lead, other = (c["krypton"], c["laser"]) if swapped else (c["laser"], c["krypton"])
        late = second or s.scene >= 4  # the room has warmed up
        which = 1 if swapped and split < 4 else (0, 2, 1, 3)[scene]
        turn, far = m["fans"][which]
        if scene == 2 and split > 4:
            # One heavy blade swinging from the ceiling, and another comes up to meet it.
            swing = np.sin(TAU * split / 8)
            one = blade(turn, far, 0.95 * swing, 0.38 + 0.05 * m["snap"])
            turn, far = m["fans"][0]
            two = blade(turn, far, 0.95 * np.cos(TAU * split / 8), 0.28 + 0.05 * m["snap"])
            cross(rgb, one * power, two * power, lead, other if second else lead, c["wick"])
        elif second and not swapped and split < 4:
            # The second drop: from opposite corners, solid, and then they scissor shut
            shut = np.clip((split - 1) / 2.5, 0, 1)
            shut = shut * shut * (3 - 2 * shut)
            one, two = (blade(*m["fans"][i], turn_to * 0.62 * shut, 0.42 - 0.30 * shut) for i, turn_to in ((4, -1), (5, 1)))
            cross(rgb, one * power, two * power, lead, other, c["wick"])
        else:
            # Solid for one beat, then it cracks into cards. Later it breathes over eight beats.
            wide = np.clip((split - 1) / 2, 0, 1)
            wide = wide * wide * (3 - 2 * wide)
            crack = float(np.clip(1 - (split - 1) / 2.5, 0, 1)) * (0.8 if split > 1 else 1.0)
            breath = 1.0 if split < 8 else 0.68 + 0.32 * np.cos(TAU * (split - 8) / 8)
            spread = f.size * (0.56 + (WIDE[which] * breath - 0.56) * wide)
            aim, count = m["tilt"] * wide, (7, 5, 7, 5)[scene]
            swap = int(split / 4) % 2 if late else 0
            cards = 0.05 + 0.75 * thick + 0.5 * late  # late on the gaps fill in, one side then the other
            line, sheet = beams(turn, far, aim, spread, count, max(crack, 0.42), swap)
            beam = line + sheet * np.minimum(cards, 1) * (0.55 + 0.6 * m["snap"]) * wide
            # The floor belongs to the hands, once the fan is open
            heads = 1.0 if which == 1 else np.where(g.up > 0.1, 1.0, 1 - wide)
            if second and split > 2:
                # Two lasers face to face. Each keeps its own half of the room, and they change ends.
                half = (g.z if scene % 2 else g.x) * (1 if int(split / 8) % 2 else -1) > 0
                line, sheet = beams(turn, far, -m["tilt"], WIDE[which] * (1.25 - 0.62 * breath), 4, 0.3, swap)
                reply = line + sheet * np.minimum(cards, 1) * (1.15 - 0.6 * m["snap"])
                rgb += other * (reply * ~half * heads * power * min(1.0, split - 2))[:, None]
                beam = beam * half
            rgb += lead * (beam * heads * power)[:, None]
    lonely = (1 - storm) * alive * k["laser"] * (split >= 8)
    if lonely > 0.02:  # one heavy beam, looking round the room. Late in the build its twin mirrors it.
        turn, far = m["fans"][0]
        aim = look(beat)
        beam = blade(turn, far, aim, 0.12)
        if act >= 2 and hush < 0.4:
            beam = np.maximum(beam, blade(turn, far, -aim, 0.12))
        beam = beam * (g.up > 0.12) * lonely * (0.9 - 0.25 * hush)  # the floor stays dark round its source
        rgb *= (1 - np.clip(beam, 0, 1))[:, None]  # solid, with no smoke showing through
        rgb += c["krypton" if second else "laser"] * beam[:, None]

    # --- everything makes way for a lighter ---------------------------------------------
    hero = h.shine * min(1.0, k["lighters"])
    rgb *= (1 - (0.42 if split > 4 else 0.0) * hero) * max(s.light * m["breath"], m["push"])

    if h.note:
        row = int(round(np.clip(h.pitch, 0, 1) * 5))
        if row == m["row"]:
            row += 1 if row < 5 else -1
        m["row"] = row
        m["strike"][row * 4:row * 4 + 4] = 1.0
        m["burn"][row * 4:row * 4 + 4] = 1.0
        m["ember_no"] = spark = (m["ember_no"] + 1) % 4
        m["ember"][spark], m["life"][spark] = min(0.75, row * 0.4 - 1), 1.0
    now = slice(m["row"] * 4, m["row"] * 4 + 4)
    kept = m["strike"][now].copy()
    m["strike"] *= np.exp(-step / 0.6)
    if h.on:  # it burns for as long as the note does
        m["strike"][now] = np.maximum(kept * np.exp(-step / 4), 0.5 * h.level * kept.max())
    m["burn"] *= np.exp(-step / (1.2 + 40 * hush))
    # In a breakdown the crowd joins in, one lighter after another
    joined = np.clip(s.calm * 0.75 - (m["quirk"] / TAU * 24), 0, 1) * hush
    held = bool(f.pad["lighters up"].held)
    if held:
        joined = np.full(24, 1.6)
    small = np.maximum(m["burn"] * (0.3 + 0.4 * hush), 0.62 * joined)
    size = np.maximum(small, m["strike"])
    if size.max() > 0.02:
        flick = 0.88 + 0.12 * np.sin(2.3 * TAU * beat * 0.5 + m["quirk"]) * np.sin(3.1 * beat + 2 * m["quirk"])
        sway = np.sin(TAU * beat / 8) * (0.10 + 0.34 * hush)
        who, off = m["who"], m["off"]
        rail_x = ~m["post"] * (m["px"] == 0) * sway
        rail_z = ~m["post"] * (m["pz"] == 0) * sway
        bob = m["post"] * 0.5 * sway * np.sign(m["px"])
        dx, dy, dz = off[:, 0] - rail_x[who], off[:, 1] - bob[who], off[:, 2] - rail_z[who]
        shape = np.maximum(m["strike"], 0.5 * held)
        tall = (0.10 + 0.42 * shape ** 0.8) * flick
        fat = 0.09 + 0.24 * shape
        d = np.sqrt((dx * dx + dz * dz) / np.square(fat)[who] + np.square(dy / np.where(dy > 0, tall[who], 0.08)))
        body = np.clip(2.2 * (1.3 - d), 0, 1) * (size * flick)[who]
        core = np.clip(1.15 - 1.5 * d, 0, 1) * size[who]
        gas = np.clip(1.9 - d, 0, 1) * (dy < -0.03) * size[who]
        n = g.n
        body = np.bincount(m["idx"], body, n)
        core = np.bincount(m["idx"], core, n)
        gas = np.bincount(m["idx"], gas, n)
        power = k["lighters"] * s.hero_light * (0.12 + 0.88 * m["breath"]) * max(alive, 0.4 * (s.calm > 4))
        if held:  # hands up means now, whatever the music is doing
            power = max(power, k["lighters"])
        rgb *= (1 - 0.85 * np.clip(body * power, 0, 1))[:, None]  # a flame sits in front of the laser
        rgb += c["flame"] * (body * power)[:, None]
        rgb += c["wick"] * (core * power * 0.8)[:, None]
        rgb += c["gas"] * (gas * power * 0.6)[:, None]
    # --- the embers go on climbing, each post at its own pace -------------------------------
    m["life"] *= np.exp(-step / 3)
    m["ember"] += way * step * (0.26 - 0.12 * hush) * np.array((1.0, 1.35, 0.8, 1.15))
    if m["life"].max() > 0.05 and storm > 0.05:
        rise = m["stick_y"] - m["ember"][m["whose"]]
        life = m["life"][m["whose"]] * k["lighters"] * s.hero_light * m["breath"] * alive * storm
        head = np.clip(2 - np.abs(rise) / 0.035, 0, 1) * life
        tail = np.clip(1 + rise / 0.35, 0, 1) * (rise < 0) * life
        rgb[m["stick"]] += c["wick"] * head[:, None] + c["flame"] * (0.6 * tail)[:, None]
    f.light("open the fan", c["laser"], 0.25 + 0.75 * m["snap"])
    f.light("lighters up", c["flame"], 0.25 + 0.75 * hero)
