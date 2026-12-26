"""A bandleader's ruffled satin sleeves. The two front posts are his arms, in tiers of tangerine, lemon and
hot pink frill, each tier with a scalloped, bright-trimmed lip. Uh-huh shakes the left sleeve from shoulder
to cuff, uh-huh answers on the right. In the bridge the arms hang quiet and the frills lie flat. The drop
throws both arms up: every tier kicks open, along the roof, round the back and out over the whole cube."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "That's the Way (I Like It) - Edit", "artist": "KC & The Sunshine Band", "bpm": 109.29, "seconds": 185}
SWATCHES = {"tangerine": "#ff5a00", "lemon": "#ffc400", "pink": "#ff0f6e", "trim": "#fff2c8"}
TIER = 0.62


def setup(cube):
    p = Place(cube)
    ax, y, z = np.abs(p.x), p.y, p.z
    post, roof = np.minimum(ax, np.abs(z)) > 0.7, y > 0
    front = z > 0.7
    # How far along the sleeve: shoulder at the bottom of a front post, cuff at the top, then over the roof
    way = np.where(roof, np.where(front, 2 + (0.85 - ax), 2 + (0.85 - z)), np.where(front, -(0.85 - ax), -(0.85 - z)))
    way = np.where(post, np.where(front, 1 + y / 0.85, 4.6 - y), way)
    back_rail = ~post & (z < -0.7)
    way = np.where(back_rail, np.where(roof, 3.7 + (0.85 - ax), -1.7 - (0.85 - ax)), way)
    # Which side of the truss a strip is on, so the lip of a frill waves in and out
    u = np.where(ax > 0.7, ax - 0.85, 0.0)
    v = np.where(np.abs(z) > 0.7, np.abs(z) - 0.85, 0.0)
    w = np.where(np.abs(y) > 0.7, np.abs(y) - 0.85, 0.0)
    wavy = np.where(post, np.sign(u) * np.sign(v), np.sign(w) * np.sign(u + v))
    fine = np.where(post, np.where(np.abs(u) > np.abs(v), u, v), np.where(np.abs(w) > np.abs(u + v), w, u + v)) / 0.15
    return {
        "hero": Hero("voice", 480, 1300), "score": Score(), "way": way.astype(np.float32),
        "lip": (0.10 * wavy + 0.05 * fine).astype(np.float32), "arm": (p.x > 0).astype(int),
        "sleeve": post & front, "roof": roof & ~post, "hem": ~roof & ~post, "front": front, "rear": post & ~front,
        "shakes": [], "next": 0, "turn": 0.0, "goal": 0.0, "party": 0.6, "up": 0.0, "wait": 0.0, "lead": np.array([1.0, 0.5]),
        "kick": 0.0, "stage": np.ones(4),
    }


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = 0.0 if f.freeze else dt / s.span
    way = -1 if f.reverse else 1
    if f.discontinuity:
        m["shakes"].clear()
    to = 0.25 + 0.75 * s.storm if s.drive > 0.3 else 0.2
    if f.track and f.track.phrase and f.track.phrase.kind == "chorus" and f.energy > 0.3:
        to = max(to, 0.85)  # a light bass line is no reason to stop dancing
    m["party"] += (to - m["party"]) * (1 - np.exp(-beats / (0.3 if to > m["party"] else 1.5)))
    party = m["party"]
    near = float(np.clip(1 - s.togo / 6, 0, 1)) if s.togo < 90 else 0.0
    if s.drop:
        m["up"] = 1.0
        m["shakes"] += [[0, -0.5, 1.3], [1, -0.5, 1.3]]
    if s.since > 10:
        m["up"] *= np.exp(-beats / 6)
    up = m["up"]

    # Uh-huh on one sleeve, uh-huh on the other. If nobody's singing, the beat shakes them.
    m["wait"] += beats
    if (h.note and m["wait"] > 0.45) or (ear.beat and m["wait"] > 1.6 and s.drive > 0.3):
        arm = m["next"]
        m["next"], m["wait"] = 1 - arm, 0.0
        m["shakes"].append([arm, -0.4, 1.0])
    for shake in m["shakes"]:
        shake[1] += 2.6 * beats
        shake[2] *= np.exp(-beats / 3.5)
    m["shakes"] = [v for v in m["shakes"] if v[1] < 5.5][-6:]
    goal = np.array([0.45, 0.45])
    goal[1 - m["next"]] = 1.0  # the arm that spoke last is in the light
    m["lead"] += (np.maximum(goal, up) - m["lead"]) * (1 - np.exp(-beats / 0.12))
    m["kick"] = 1.0 if ear.beat or ear.kick else m["kick"] * np.exp(-beats / 0.35)

    # The tiers walk up the sleeves half a tier a beat, faster while the arms are up
    if ear.beat and not f.freeze:
        m["goal"] += way * (0.5 + 0.5 * (up > 0.3))
    if abs(m["goal"]) > 96:
        k = 96 * np.sign(m["goal"]); m["goal"] -= k; m["turn"] -= k
    m["turn"] += (m["goal"] - m["turn"]) * (1 - np.exp(-beats / 0.22))

    # Where the frills are out, act by act. The sleeves always are.
    acts = np.array([(1, 1.0, 0.35, 0.5), (1, 0.45, 1.0, 0.25), (1, 0.7, 0.6, 0.9), (1, 1.0, 1.0, 0.3)][(s.scene + s.drops) % 4])
    acts = np.maximum(acts * np.array([1, party, party, party]), up)
    m["stage"] += (acts - m["stage"]) * (1 - np.exp(-beats / 0.8))
    sleeve, roof, hem, rear = m["stage"]
    place = sleeve * m["sleeve"] + roof * m["roof"] + hem * m["hem"] + rear * m["rear"]
    place = place * np.where(m["front"], 1.0, 0.50 + 0.25 * up)

    path, arm = m["way"], m["arm"]
    flare = np.zeros(len(path), np.float32)
    for which, at, power in m["shakes"]:
        flare += (arm == which) * power * np.exp(-np.square((path - at) / 0.55))
    flare = np.clip(flare, 0, 1.2)

    phase = path / TIER - m["turn"] + m["lip"] * (0.7 + 1.3 * flare)
    tier = np.floor(phase)
    t = phase - tier  # 0 at the gathered seam, 1 at the lip
    out = (0.24 + 0.26 * party + 0.06 * m["kick"] * party + 0.32 * flare + 0.12 * up) * (1 - 0.6 * near)
    out = np.clip(out, 0.06, 0.90)
    cloth = np.clip((out - t) * 9 + 0.5, 0, 1) * np.clip(t * 9, 0, 1)
    lip = np.clip(1.4 - np.abs(t - out + 0.06) / 0.07, 0, 1)
    tints = np.stack((c["tangerine"], c["lemon"], c["pink"]))
    dye = tints[tier.astype(int) % 3]
    lit = m["lead"][arm] * np.where(m["sleeve"], 1.0, 0.85)
    fold = 0.55 + 0.45 * t / out  # darker in the gathers
    level = place * lit * fold * (0.45 + 0.35 * party * (1 - near) + 0.55 * flare + 0.12 * m["kick"] * party + 0.25 * up)
    rgb += (cloth * level)[:, None] * dye
    rgb += (lip * place * lit * (0.10 + 0.75 * flare + 0.35 * up))[:, None] * c["trim"]
    rgb *= s.light * min(1.0, 4 * f.energy)
