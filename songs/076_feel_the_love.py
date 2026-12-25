"""A gospel choir in robes. The four posts are four singers: a wine robe that flares at the hem
and is trimmed in gold, a head that leans along the top rail, and a mouth, two hot lips that
part as far as the voice is loud. They sway together, one side then the other.

The song starts with a single singer in the dark, and more stand up as the beat goes on. On the big
notes the hands go up: light climbs each post, splits at the top and reaches for the
neighbours. The first drop throws all the hands up, and they clap on every snare in the middle
of the top rails. Then the choir walks round the cube, then the cube itself is one mouth, then
one pair sings and the other answers. In the breakdown the robes go dark, only mouths are
left, and candles come along the floor and climb the posts. The second drop starts with
the two pairs answering each other, robes turned to gold.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Feel the Love (feat. John Newman)", "artist": "Rudimental/John Newman", "bpm": 180, "seconds": 245}
SWATCHES = {"robe": "#a00838", "gold": "#ff9d12", "breath": "#ffe6bd", "dusk": "#2a22c8", "throat": "#ff2a10"}
KNOBS = {"sway": Knob(1.0, 0.0, 1.6), "robes": Knob(1.0, 0.2, 1.4)}
PADS = {"hands": Pad("hold", "gold"), "mouth": Pad("hold", "throat")}


def setup(cube):
    at = Place(cube)
    x, z = at.x, at.z
    # Unroll the four sides: u is 0, 1, 2, 3 at the posts and halfway between them mid-rail
    u = np.where(np.abs(z) >= np.abs(x),
                 np.where(z > 0, 0.5 - x / 2, 2.5 + x / 2),
                 np.where(x < 0, 1.5 - z / 2, 3.5 + z / 2))
    y = at.y
    return {"voice": Hero("voice", 300, 1100), "score": Score(), "at": at,
            "u": (u % 4).astype(np.float32), "y": y.astype(np.float32),
            "head": (y > 0.86).astype(np.float32),
            "pillar": ((np.abs(x) > 0.86) & (np.abs(z) > 0.86)).astype(np.float32),
            "flare": (0.10 + 0.24 * np.clip(-y, 0, 1) ** 3).astype(np.float32),
            "floor": (y < -0.86).astype(np.float32),
            "gain": np.array([1.0, 0, 0, 0]), "swing": 0.0, "walk": 0.0, "reach": 0.0, "clap": 9.0,
            "solo": 0, "turn": 0, "rest": 0.0, "open": 0.0, "pop": 0.0, "giant": 0.0, "candle": 0.0, "robe": 0.0, "gilt": 0.0}


def hard(d, soft=0.02):
    return np.clip(0.5 - d / (2 * soft), 0, 1)


def render(f, rgb):
    m, c, k, dt = f.state, f.colour, f.knob, f.dt
    h, y = m["voice"], m["y"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        m.update(clap=9.0, pop=0.0, reach=0.0, candle=0.0, walk=0.0)

    def ease(name, to, up, down=None):
        lag = up if to > m[name] else down or up
        m[name] += (to - m[name]) * (1 - np.exp(-beats / lag))

    # Coming up to a chorus the choir sits down again, so that it has something to stand up for
    storm, calm = s.storm if s.togo > 26 else min(s.storm, 0.35), 1 - min(1.0, s.drive * 1.6)
    show = (s.scene + (3 if s.drops >= 2 else 0)) % 4 if storm > 0.4 else -1

    # --- who is singing ------------------------------------------------------------------
    m["rest"] = 0.0 if h.on else m["rest"] + beats
    if s.drop:  # the whole choir is on its feet on the first beat, robes already lit
        m.update(gain=np.ones(4), robe=1.05, gilt=float(s.drops >= 2), pop=1.0)
    if h.note:
        m["pop"] = 1.0
        if m["rest"] > 1.0 or h.held > 0.95 or s.opened > 32 and ear.beats // 8 != m["turn"]:
            m["turn"] = ear.beats // 8
            m["solo"] = (m["solo"] + 1) % 4
    m["pop"] *= np.exp(-beats / 0.7)
    standing = 4 if s.drops or storm > 0.5 else min(4, 1 + s.opened // 32)
    want = np.zeros(4)
    if s.since < 8 and show >= 0:
        want[:] = 1.0  # everybody first, then the pairs
    elif show == 3:  # one pair calls, the other answers
        turn = int(ear.beats // 4) % 2
        want[:] = [1.0 if i % 2 == turn else 0.10 for i in range(4)]
    elif storm > 0.4:
        want[:] = 1.0
    else:
        want[[0, 2, 1, 3][:standing]] = 0.30 if s.drive > 0.4 else 0.18
        want[[0, 2, 1, 3][m["solo"] % standing]] = 1.0
        if s.togo < 16:  # they hold their breath before the chorus: only the soloist is left
            want[:] = np.where(want < 1, 0.0, 1.0)
    m["gain"] += (want - m["gain"]) * (1 - np.exp(-beats / 0.35))

    # --- the sway: over on two beats and back on two, slower when it's calm --------------------
    m["swing"] += beats / (4 if calm < 0.5 else 8) * (-1 if f.reverse else 1)
    sway = np.tanh(2.2 * np.sin(2 * np.pi * m["swing"])) * k["sway"] * (0.34 if show in (1, 3) or calm > 0.5 else 0.28)
    if show == 1:  # a step on each beat
        m["walk"] += beats * 0.25 * 2 * np.exp(-3 * f.audio.beat) / 0.634
    else:
        m["walk"] += (np.round(m["walk"]) - m["walk"]) * (1 - np.exp(-beats / 0.8))

    # Where each light is, as seen by its nearest singer
    place = m["u"] - m["walk"] - sway * (0.5 + 0.5 * y) + 0.25 * sway * m["floor"]
    who = np.floor(place + 0.5).astype(int) % 4
    side = np.abs((place + 0.5) % 1.0 - 0.5).astype(np.float32)
    gain = m["gain"][who].astype(np.float32)

    # --- the robes ------------------------------------------------------------------------
    giant = 1.0 if show == 2 or f.pad["mouth"].held else 0.0
    ease("giant", giant, 0.4)
    small = 1 - m["giant"]
    ease("robe", (0.45 + 0.60 * storm) * (1 - calm), 1.0, 3.0)
    ease("gilt", float(s.drops >= 2 and storm > 0.4), 0.3, 4.0)
    slam = np.exp(-max(0.0, s.since - 1) / 2)
    twirl = (0.24 if s.drops >= 2 else 0.18) * slam  # a drop throws the hems wide
    flare = m["flare"] + (twirl + 0.05 * ear.thump * storm) * m["floor"]
    # A leaning body still stands on its post
    body = np.maximum(hard(side - flare) * m["floor"], m["pillar"] * hard(side - 0.32) * hard(y - 0.74))
    trim = np.maximum(hard(np.abs(side - flare + 0.04) - 0.035) * m["floor"],
                      m["pillar"] * hard(np.abs(y - 0.45) - 0.07)) * (body > 0)
    cloth = c["robe"] + (c["gold"] * 0.8 - c["robe"]) * m["gilt"]
    lace = c["gold"] + (c["robe"] * 1.3 - c["gold"]) * m["gilt"]
    fold = 0.45 + 0.55 * hard(np.abs((2.2 * y + 0.8 * sway) % 0.5 - 0.25) - 0.17, 0.03)  # pleats
    worn = m["robe"] * alive * k["robes"] * small
    rgb += cloth * (body * fold * (1 - trim) * gain * worn * (0.75 + 0.45 * ear.thump))[:, None]
    rgb += lace * (trim * gain * worn * 1.1)[:, None]

    # --- candles in the breakdown: along the floor to a post, then up it ------------------
    ease("candle", calm * (s.calm > 4), 3.0, 0.6)
    if m["candle"] > 0.01:
        rgb += c["dusk"] * (m["floor"] * hard(side - 0.42) * 0.10 * m["candle"] * alive)[:, None]
        still = np.abs((m["u"] + 0.5) % 1.0 - 0.5)
        path = np.where(y < -0.80, 0.5 - still, np.where(m["pillar"] > 0, 0.5 + (y + 1) / 2, 9.0))
        for i in range(5):  # one behind another
            way = s.calm / 40 - 0.24 * i
            if way > 0:
                way = way % 1.5
                flame = hard(np.abs(path - way - 0.015 * np.sin(6 * m["swing"] + 2 * i)) - 0.035)
                rgb += c["gold"] * (flame * m["candle"] * alive * (0.75 + 0.25 * np.sin(9 * m["swing"] + i)))[:, None]

    # --- hands: up the post, then out along the top rail ---------------------------------------
    big = float(np.clip((h.level - 0.55) * 3, 0, 1)) * (h.held > 0.35)
    m["clap"] = 0.0 if ear.snap and m["clap"] > 0.6 else m["clap"] + beats / 2
    apart = np.sin(np.pi * min(1.0, m["clap"])) if m["clap"] < 1 else 0.0
    up = {0: 1.5 - 0.30 * apart, 1: 1.18, 2: 0.0, 3: 1.5}.get(show, 1.35 * big * (s.drive > 0.4 or s.calm > 16))
    if s.since < 4 and show >= 0:
        up = m["reach"] = 1.5 * min(1.0, 0.75 + s.since / 1.5)
    ease("reach", max(up, 1.5 * f.pad["hands"].held), 0.10 if storm > 0.4 else 0.9, 0.10 if storm > 0.4 else 0.7)
    hand = m["reach"]
    arm_at = np.where(m["head"] > 0, 1 + side, np.where(m["pillar"] > 0, (y + 1) / 2, 9.0))
    # In the pairs scene only those who sing have their hands up
    lifted = np.clip(gain * 1.2, 0, 1)
    sleeve = hard(arm_at - hand) * (arm_at > 0.87) * (hand > 0.1)
    palm = hard(np.abs(arm_at - hand + 0.04) - 0.045) * (hand > 0.1)
    rgb += lace * (sleeve * lifted * small * (0.38 + 0.5 * slam) * alive)[:, None]
    rgb += c["gold"] * (palm * lifted * small * 1.2 * alive)[:, None]
    if show == 0:  # the clap itself
        hit = np.exp(-m["clap"] / 0.18)
        middle = np.abs((m["u"] % 1.0) - 0.5)
        rgb += c["breath"] * (m["head"] * hard(middle - 0.05 - 0.10 * (1 - hit)) * hit * 1.3)[:, None]
    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the voice, on top: lips part, and what comes out is light -----------------------------
    ease("open", h.level * (1.0 if h.on else 0.25), 0.12, 0.45)
    wide = max(m["open"], np.exp(-s.since / 1.5))  # everybody comes in on the drop
    out = alive * s.hero_light * (0.25 + 0.75 * max(wide, m["pop"]))
    gape = 0.03 + 0.17 * wide + 0.04 * m["pop"]
    lips = hard(np.abs(side - gape) - 0.028) * m["head"]
    inner = hard(side - gape + 0.02) * m["head"]
    mouth = np.clip(gain, 0, 1) * small
    rgb *= (1 - inner * mouth * (1 - m["giant"]))[:, None]  # a mouth is dark until it sings
    rgb += c["throat"] * (inner * mouth * wide * 0.55 * out)[:, None]
    rgb += c["breath"] * (lips * mouth * 1.4 * out)[:, None]
    if m["giant"] > 0.01:  # the cube is the mouth: its lips part along the posts, corners pinched
        curl = 0.10 * np.sin(2 * np.pi * m["swing"]) * f.state["at"].x
        jaw = 0.08 + 0.80 * wide
        level = np.abs(y - curl)
        lip = hard(np.abs(level - jaw) - 0.075) * m["pillar"]
        deep = hard(level - jaw) * m["pillar"]
        rgb += c["throat"] * (deep * (0.25 + 0.55 * wide) * m["giant"] * alive * s.hero_light)[:, None]
        rgb += c["breath"] * (lip * m["giant"] * 1.4 * out)[:, None]
        # teeth of gold on the rails, biting on the snare
        bite = hard(np.abs((m["u"] * 4) % 1.0 - 0.5) - 0.20, 0.05) * np.maximum(m["head"], m["floor"]) * (1 - m["pillar"])
        rgb += c["gold"] * (bite * m["giant"] * alive * (0.18 + 0.9 * np.exp(-m["clap"] / 0.25)))[:, None]
    f.light("hands", c["gold"], 0.2 + 0.5 * hand)
