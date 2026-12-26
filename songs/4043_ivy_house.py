"""Ivy taking back a crowded little house. Warm windows glow along the doorstep with people passing behind
them, and green leaves climb the two front posts pair by pair, meet over the lintel and shiver in a wind you
can follow across them. The voice is the growing tip, a run of lime light up the stems. The drop is October,
all in one breath: crimson runs through the leaves from the middle of the roof until the whole house is red."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "It's Only Natural", "artist": "Crowded House", "bpm": 116.35, "seconds": 212}
SWATCHES = {"leaf": "#0fa31c", "moss": "#5fc400", "silver": "#b8f0b0", "crimson": "#f0101a", "wine": "#a8063c",
            "gold": "#ffae00", "rust": "#ff5208", "window": "#ffb14a", "tip": "#e2ff3a"}
TAU = 2 * np.pi
COATS = [("leaf", "moss"), ("crimson", "wine"), ("gold", "rust"), ("crimson", "gold"), ("moss", "gold")]


def setup(cube):
    p = Place(cube)
    x, y, z = p.x, p.y, p.z
    ax = np.abs(x)
    post, roof, front = np.minimum(ax, np.abs(z)) > 0.7, y > 0, z > 0.7
    rail_x = ~post & (np.abs(z) > 0.7)  # runs left to right
    along = np.where(post, y, np.where(rail_x, x, z))
    cross = np.where(post, ax - 0.85, np.abs(y) - 0.85) / 0.15
    cell = np.clip(np.floor((along + 1) * 3.5), 0, 6)
    key = p.edge * 7 + cell.astype(int)
    middle = (cell + 0.5) / 3.5 - 1  # along the edge, the heart of this leaf
    side = np.where(cell % 2 == 0, 0.35, -0.35)
    dv = (along - middle) * 3.5  # -0.5 to 0.5
    shape = np.abs(dv) + 0.16 * np.abs(cross - side)  # a pointed leaf that leans to one side of the stem
    # How far the stem has to grow to get here: up the front posts, over the lintel, back along the roof
    grow = np.where(roof, np.where(rail_x, 1 + 0.5 * (1 - np.abs(middle)), 1 + 0.6 * (1 - middle)), 0.6 * (1 - middle))
    grow = np.where(post, np.where(front, (middle + 1) / 2, 2.2 + 0.5 * (1 - middle)), grow)
    grow = np.where(rail_x & ~front, 2.2 + 0.3 * (1 - np.abs(middle)), grow)
    step = (front & ~roof & ~post)
    luck = cube.rng.random(12 * 7)[key]
    pane = (x + 0.72) / 0.36
    return {
        "hero": Hero("voice", 300, 1000), "score": Score(), "x": x.astype(np.float32),
        "shape": shape.astype(np.float32), "grow": (grow + 0.05 * luck).astype(np.float32), "luck": luck.astype(np.float32),
        "odd": (cell % 2 == 0), "step": step, "leafy": ~step, "front": front, "roof": roof,
        "pane": np.floor(pane), "in_pane": np.abs(pane % 1 - 0.5) < 0.36,
        "from_roof": np.sqrt(x**2 + (1 - y) ** 2 + (0.8 * (1 - z)) ** 2).astype(np.float32),
        "from_floor": np.sqrt((1 - ax) ** 2 + (1 + y) ** 2 + (0.8 * (1 - z)) ** 2).astype(np.float32),
        "g": 0.15, "old": 0, "new": 0, "spread": 9.0, "fell": True, "clock": 0.0, "gust": 0.0, "voice": 0.0,
        "tip": 0.0, "at": 0.0, "kick": 0.0, "snap": 0.0, "act": -1, "party": 0.5, "burst": 0.0,
    }


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = 0.0 if f.freeze else dt / s.span
    m["clock"] = (m["clock"] + (-beats if f.reverse else beats)) % 64
    near = float(np.clip(1 - s.togo / 6, 0, 1)) if s.togo < 90 else 0.0
    to = s.storm if s.drive > 0.3 else 0.15
    m["party"] += (to - m["party"]) * (1 - np.exp(-beats / (0.2 if to > m["party"] else 2.0)))
    party = m["party"]

    # The ivy grows with the beat: the front in eight bars, all of the house in sixteen
    m["g"] = min(3.2, m["g"] + beats * (0.045 if s.drive > 0.3 else 0.015))
    if s.drop:
        m["g"], m["burst"] = 3.2, 1.0
        m["old"], m["new"], m["spread"], m["fell"] = m["new"], 1 if s.drops < 2 else 2 if m["new"] != 2 else 3, 0.0, True
        m["act"] = 0
    elif s.drops and s.since > 28 and s.scene // 2 != m["act"]:
        # Every sixteen bars the year turns again, from the floor and the roof by turns
        m["act"] = s.scene // 2
        m["old"], m["new"], m["spread"] = m["new"], (m["new"] + 1) % len(COATS), 0.0
        m["fell"] = not m["fell"]
    m["spread"] = min(9.0, m["spread"] + beats * (0.7 if s.since < 16 else 0.35))
    m["burst"] *= np.exp(-beats / 8)

    m["kick"] = 1.0 if ear.beat or ear.kick else m["kick"] * np.exp(-beats / 0.35)
    m["snap"] = 1.0 if ear.snap else m["snap"] * np.exp(-beats / 0.35)
    m["voice"] += ((h.level if h.on else 0) - m["voice"]) * (1 - np.exp(-beats / 0.2))
    if h.note:
        m["at"] = m["at"] + 0.17 if m["at"] < min(m["g"], 1.45) else 0.0
    m["tip"] += (m["at"] - m["tip"]) * (1 - np.exp(-beats / (0.15 if m["at"] > m["tip"] else 0.05)))

    # Leaves: each opens as the stem gets there, and swells on the kick or the snare by turns
    grown = np.clip((m["g"] - m["grow"]) * 7, 0, 1)
    wind = np.sin(TAU * (0.55 * m["x"] + 0.12 * m["grow"] - m["clock"] / 4) + 1.2 * m["luck"])
    hit = np.where(m["odd"], m["kick"], m["snap"])
    size = 0.26 + 0.06 * party + 0.10 * hit * (0.4 + 0.6 * party) + 0.05 * wind + 0.12 * m["burst"]
    size = size * grown * (1 - 0.5 * near)
    leaf = np.clip((size - m["shape"]) * 14 + 0.5, 0, 1) * (grown > 0.02) * m["leafy"]
    if s.drops == 0 or not m["fell"]:
        reach = m["from_floor"]
    else:
        reach = m["from_roof"]
    done = np.clip((m["spread"] - reach) * 6, 0, 1)[:, None]
    pick = m["luck"][:, None] > 0.6
    before = np.where(pick, c[COATS[m["old"]][1]], c[COATS[m["old"]][0]])
    after = np.where(pick, c[COATS[m["new"]][1]], c[COATS[m["new"]][0]])
    coat = before * (1 - done) + after * done
    turned = np.clip((wind - 0.72) * 5, 0, 1) * (0.25 + 0.35 * party)  # a gust shows the pale undersides
    pale = c["silver"] if m["new"] == 0 else c["gold"]
    coat = coat * (1 - turned[:, None]) + pale * turned[:, None]
    level = 0.58 + 0.17 * party + 0.25 * hit + 0.10 * wind + 0.30 * m["burst"]
    level = level * np.where(m["front"], 1.0, 0.30 + 0.30 * party + 0.15 * m["burst"])
    edge = np.exp(-np.square((m["spread"] - reach) / 0.22)) * (m["spread"] < 5)
    rgb += (leaf * level)[:, None] * coat
    rgb += (leaf * edge * 0.6)[:, None] * c["gold"]

    # Windows along the doorstep. Somebody crosses behind each one, and they bob on the beat.
    walk = (m["clock"] / 8 * np.array([1, -1, 1]) + np.array([0.1, 0.5, 0.8])) % 1 * 2.4 - 1.2
    people = (np.abs(m["x"][:, None] - walk) < 0.10).any(axis=1)
    lamp = m["step"] & m["in_pane"]
    glow = 0.45 + 0.20 * m["kick"] * (m["pane"] % 2 == 0) + 0.20 * m["snap"] * (m["pane"] % 2 == 1)
    rgb += (lamp * ~people * glow * (1 - 0.6 * near))[:, None] * c["window"]

    rgb *= s.light
    # The voice is the tip of the stem, climbing both posts and reaching over the door
    tip = np.exp(-np.square((m["grow"] - m["tip"]) / 0.13)) * m["front"] * m["leafy"]
    sung = tip * np.clip((0.46 - m["shape"]) * 14, 0, 1) * m["voice"] * s.hero_light
    rgb *= 1 - 0.6 * (tip * m["voice"])[:, None]
    rgb += sung[:, None] * c["tip"]
    rgb *= min(1.0, 4 * f.energy)
