"""An old till receipt kept in a wallet. Rows of small mauve print feed down the front posts a line per kick,
newest at the top and palest at the bottom, under a print head that runs along the front of the roof, and
the strings are a warm hand that slides up and down the paper and wakes the ink it touches.
In the breakdown only a ghost of the print is left. At the drop the heat catches: an ember line climbs the
cube, and behind it every lost line stands out in clean white. It dims to mauve again, and every eight
bars it catches from another side."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Fade (The Bimbo Jones Strings Remix", "artist": "Solu Music Feat. Kimblee", "bpm": 126.72, "seconds": 340}
SWATCHES = {"ink": "#c85cc4", "paper": "#fffaf0", "hand": "#ff8c4a", "ember": "#ff3a08"}


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.up, at.z))
    post = (np.abs(x) > 0.7) & (np.abs(z) > 0.7)
    front = z > 0.7
    along = np.where(np.abs(x) < 0.7, x, z)
    side = np.where(front, 1.0, np.where(z > -0.7, 0.34, 0.12)).astype(np.float32)
    # Four ways to lay the paper: hanging, one strip up and one down, wound round the front, curled round it all
    hang = np.where(post, 9 * y, 4.5 * along + 0.25)
    both = np.where(x < 0, hang, -hang)
    wound = np.arctan2(2 * y - 1, x) / (2 * np.pi) * 24
    curl = 7 * y + 8 * at.around
    ways = np.stack([hang, both, wound, curl]).astype(np.float32)
    top = np.flatnonzero((y > 0.86) & front)
    foot = np.flatnonzero((y < 0.14) & front)
    return {
        "hero": Hero("voice", 420, 1500), "score": Score(), "x": x, "y": y, "side": side, "front": front.astype(np.float32),
        "pillar": (post & front).astype(np.float32), "left": (x < 0).astype(np.float32),
        "ways": ways, "col": (np.floor((x + 1.02) * 5) + 3 * np.floor((z + 1.02) * 5)).astype(int) % 16,
        "words": (cube.rng.random((64, 16)) < 0.76).astype(np.float32),
        "catch": np.stack([y, 0.5 + 0.5 * x, 1 - y, np.abs(x)]).astype(np.float32),
        "top": top, "foot": foot, "teeth": (np.floor((x[foot] + 1) * 6) % 2 == 0),
        "feed": 0.0, "line": 0.0, "head": 0.0, "burn": 99.0, "from": 0, "mix": 0.0, "scene": 0, "touch": 0.5, "warm": 0.0,
    }


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, x, y, side = s.ear, m["x"], m["y"], m["side"]
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        m["mix"], m["burn"], m["warm"] = 0.0, 99.0, 0.0
    want = float(np.clip((s.storm - 0.55) / 0.3, 0, 1))
    m["mix"] += (want - m["mix"]) * (1 - float(np.exp(-beats / 0.5)))
    if s.drop:
        m["mix"], m["burn"], m["from"], m["scene"] = 1.0, 0.0, 0, s.scene
    elif s.scene != m["scene"]:
        m["scene"] = s.scene
        if m["mix"] > 0.5:
            m["burn"], m["from"] = 0.0, s.scene % 4
    big, busy = m["mix"], s.drive
    m["burn"] += beats
    ink, paper, hand, ember = light = np.zeros((4, len(y)), np.float32)

    # The paper feeds a line a beat, with a jerk
    if ear.beat and busy > 0.35:
        m["line"] += 1
    if busy <= 0.35:
        m["line"] += 0.25 * beats
    m["feed"] += (m["line"] - m["feed"]) * (1 - float(np.exp(-beats / 0.11)))
    act = s.scene % 4 if big > 0.5 else (s.opened // 32) % 4 if busy > 0.35 else 0
    v = m["ways"][act] + m["feed"]
    row = np.floor(v)
    part = v - row
    total = row % 8 == 0  # the total: one solid line in every eight
    word = np.maximum(m["words"][row.astype(int) % 64, m["col"]], total)
    line = ((part < 0.52) * word).astype(np.float32)

    # Before the heat: mauve, paler down the paper. It starts as one strip and grows
    if s.opened < 16 and not s.drops:
        shown = m["pillar"] * m["left"]
    elif busy < 0.35:
        shown = m["pillar"]
    else:
        shown = side
    pale = 0.30 + 0.70 * y * y
    level = (0.16 + 0.84 * busy) * (0.62 + 0.38 * ear.thump)
    ink += line * shown * pale * (level * (1 - big) * alive)
    fresh = np.clip((y - 0.62) * 6, 0, 1) * (ear.thump * busy) + total * (0.12 + 0.5 * busy)
    paper += line * shown * fresh * (0.6 * (1 - big) * alive)

    # The heat: an ember front, white lines behind it, mauve again later
    if big > 0.02:
        age = m["burn"] - 2.2 * m["catch"][m["from"]]
        if s.since > 8 and m["burn"] < 4:  # what was there before stays until the front reaches it
            before = age < 0
        else:
            before = np.zeros(len(y), bool)
        white = (age > 0) * np.clip(1.15 - age / 22, 0.22, 1)
        flash = np.exp(-np.maximum(age, 0) / 0.7) * (age > 0)
        beat = 0.60 + 0.40 * ear.thump
        paper += line * side * white * ((0.85 * beat) * big * alive)
        ink += line * side * np.where(before, 0.7, (age > 0) * (1 - 0.9 * white)) * (1.1 * beat * big * alive)
        paper += flash * line * side * (0.5 * big * alive)
        ember += np.clip(1.6 - np.abs(age) / 0.16, 0, 1) * np.maximum(side, 0.3) * (1.2 * big * alive)
        hand += np.clip(1 - np.abs(age - 0.25) / 0.35, 0, 1) * side * (0.5 * big * alive)

    # The bass warms the bottom of the wallet, and the snare tears along the teeth
    if busy > 0.3:
        foot, top = m["foot"], m["top"]
        hand[foot] += 0.42 * ear.rumble * busy * alive * ~m["teeth"]
        light[:, foot] *= 1 - 0.7 * ear.crack * busy
        paper[foot] += (m["teeth"] if ear.beats % 4 < 2 else ~m["teeth"]) * (ear.crack * busy * alive)
        # The print head, across and back every two beats
        m["head"] += beats
        swing = m["head"] % 2.0
        spot = -1 + 2 * swing if swing < 1 else 3 - 2 * swing
        gap = np.abs(x[top] - spot)
        light[:, top] *= 1 - 0.8 * np.clip(1.5 - gap / 0.25, 0, 1)
        paper[top] += np.clip(1.6 - gap / 0.11, 0, 1) * (busy * alive)

    light *= s.light

    # The strings: a warm hand on the paper
    m["touch"] += (0.12 + 0.80 * h.pitch - m["touch"]) * (1 - float(np.exp(-beats / 0.35)))
    m["warm"] += (h.level * h.shine - m["warm"]) * (1 - float(np.exp(-beats / 0.25)))
    if m["warm"] > 0.02:
        reach = 0.13 + 0.15 * h.held + 0.08 * (1 - busy)
        palm = np.clip(1.5 - np.abs(y - m["touch"]) / reach, 0, 1) * m["pillar"]
        glow = palm * (m["warm"] * alive * s.hero_light)
        light *= 1 - 0.75 * np.minimum(glow, 1)
        hand += glow * (0.36 + 0.5 * line)
        paper += glow * line * 0.45
    tint = np.stack([c["ink"], c["paper"], c["hand"], c["ember"]])
    np.minimum(light.T @ tint, 1.5, out=rgb)
