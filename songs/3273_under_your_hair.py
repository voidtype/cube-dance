"""Hiding in somebody's hair while the thunder goes by. The front of the cube is a head of long
strawberry-gold hair with a centre parting: it falls from the middle of the top edge, over the corners
and down both front posts, and curls in along the floor, where one small sky-blue spark sits. Each guitar
note is a finger that lights one lock, then the next one down. The kick sends a bounce through the hair,
and the snare is purple thunder that only gets at the back of the frame.

Every eight bars the hair is worn another way: combed, plaited, swept to one side. A chorus gets
the wind up and it all whips backwards along the sides. The second one, or a long one, blows the curtain
wide open: rain runs down the front posts and the spark walks out, all the way round the front, to have a look.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sweet Child O' Mine", "artist": "Guns N' Roses", "bpm": 124.99, "seconds": 356}
SWATCHES = {"strawberry": "#ff4a1c", "gold": "#ffab3d", "shine": "#ffe6b0", "sky": "#38b6ff",
            "rain": "#1b5cff", "thunder": "#7a4fc0"}
TAU = 2 * np.pi


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = np.isin(at.edge, (0, 1, 2, 10))
    rail_top, rail_low = at.edge == 10, at.edge == 1
    side = np.isin(at.edge, (3, 11, 7, 9))          # the edges that run from front to back
    # Along the hair: 0 at the parting, 1 at the corner, 3 at the floor, 4 where the curls meet
    u = np.where(rail_top, np.abs(x), np.where(rail_low, 4 - np.abs(x), 2 - y))
    # Over the shoulder and away to the back, for the locks on the sides
    u = np.where(side, np.where(y > 0, 1 + 0.6 * (1 - z), 3 - 0.6 * (1 - z)), u)
    # Once round the front from the middle of the floor: right, up, over, down. 8 is a full lap.
    lap = np.where(rail_low, x % 8, np.where(rail_top, 4 - x, np.where(x > 0, 2 + y, 6 - y)))
    return {"hero": Hero("lead", 270, 1100), "score": Score(), "at": at,
            "front": front.astype(np.float32), "side": side.astype(np.float32),
            "back": (~front & ~side).astype(np.float32), "frontpost": (front & at.post | front & at.corner & ~rail_top & ~rail_low).astype(np.float32),
            "u": u.astype(np.float32), "lap": lap.astype(np.float32),
            "hand": np.where(x > 0, 1.0, -1.0).astype(np.float32), "deep": ((1 - z) / 2).astype(np.float32),
            "flow": 0.0, "gust": 0.0, "fall": 0.0, "walk": 0.0, "wind": 0.0, "bounce": 9.0,
            "notes": [], "count": 0, "out": 0.0}


def render(f, rgb):
    m, c = f.state, f.colour
    h, at = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["notes"].clear()
        m.update(wind=0.0, out=0.0, walk=0.0, bounce=9.0)
    alive = min(1.0, 3 * f.energy)
    u, lane, front, side, back = m["u"], at.lane, m["front"], m["side"], m["back"]
    drive, storm = s.drive, s.storm

    m["wind"] += (storm - m["wind"]) * (1 - np.exp(-beats / (0.25 if storm > m["wind"] else 4)))
    wind = float(np.clip((m["wind"] - 0.45) / 0.4, 0, 1))
    open_ = wind * (s.drops >= 2 or s.scene % 2 == 1)
    m["out"] += (open_ - m["out"]) * (1 - np.exp(-beats / 0.8))
    m["flow"] += beats * (0.10 + 0.22 * drive + 0.55 * wind)
    m["gust"] += beats * (0.25 + 1.1 * wind)
    m["fall"] += beats * (0.5 + 0.9 * wind)
    m["bounce"] += beats
    if ear.beat and drive > 0.35:
        m["bounce"] = 0.0
    flow, wear = m["flow"], (s.opened // 32) % 3

    # --- the hair ---------------------------------------------------------------------
    if wear == 1:       # plaited: two ropes crossing over and over
        a = np.sin(TAU * (0.75 * u - flow))
        b = np.sin(TAU * (0.75 * u + flow) + np.pi * (lane > 0.5))
        lock = np.where(lane > 0.5, a, b)
    elif wear == 2:     # swept: it runs down one side and up the other
        lock = np.sin(TAU * (0.6 * u - flow * m["hand"] + 0.35 * lane))
    else:               # combed: long waves with every strand a little late
        lock = np.sin(TAU * (0.5 * u - flow + 0.45 * lane))
    thin = 0.92 - 0.35 * drive - 0.30 * wind
    strand = np.clip((lock - thin) * 6, 0, 1)
    blown = np.clip((np.sin(TAU * (1.1 * m["deep"] - m["gust"] + 0.5 * lane)) - 0.35) * 6, 0, 1)
    where = front * (1 - 0.92 * m["out"]) + side * (0.30 * (1 - wind) * drive)
    tone = c["strawberry"] + (c["gold"] - c["strawberry"]) * (0.55 * np.clip(lock, 0, 1) ** 3)[:, None]
    glow = 0.26 + 0.16 * drive + 0.10 * ear.rumble * drive + 0.22 * wind
    rgb += tone * (strand * where * glow * alive)[:, None]
    if wind > 0.01:     # streaming away along the sides and round the back
        rgb += tone * (blown * (side + 0.7 * back) * wind * 0.65 * alive)[:, None]

    # The kick: a bounce that falls from the parting to the curls in one beat
    gone = m["bounce"]
    if gone < 1.3 and drive > 0.3:
        bump = np.clip(1.6 - np.abs(u - 4.4 * gone) / 0.22, 0, 1) * (front * (1 - 0.6 * m["out"]) + 0.5 * side)
        rgb += c["gold"] * (bump * 0.75 * drive * alive)[:, None]

    # --- thunder, a long way behind ----------------------------------------------------
    boom = (0.05 + 0.75 * ear.crack**1.5 * drive) * alive
    rgb += c["thunder"] * ((back + side * np.clip(2.2 * m["deep"] - 0.9, 0, 1)) * boom * (1 - 0.5 * wind))[:, None]

    # --- rain, once the curtain is open ------------------------------------------------
    wet = max(m["out"], 0.35 * wind)
    if wet > 0.01:
        drop = (0.5 * at.y + m["fall"] * (0.7 + 0.5 * lane) + 3.7 * lane) % 0.5 * 2
        streak = np.clip(1 - drop / 0.55, 0, 1)
        rgb += c["rain"] * (streak * at.post * (m["frontpost"] * m["out"] + 0.6 * back * wet) * 0.95 * alive)[:, None]
        rgb += c["thunder"] * (front * (at.edge == 10) * m["out"] * (0.25 + 0.7 * ear.crack) * alive)[:, None]

    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the guitar: fingers down the strands --------------------------------------------
    if h.note:
        m["count"] += 1
        m["notes"] = m["notes"][-4:] + [[0.0, m["count"]]]
    for one in m["notes"]:
        one[0] += beats
        shine = float(np.exp(-one[0] / 0.55))
        if shine < 0.04:
            continue
        step = one[1] % 8
        touch = np.clip(3.0 - np.abs(u - (0.25 + 0.5 * step)) / 0.10, 0, 1) * (front + 0.4 * side)
        if drive < 0.6:     # alone, it's one hand and then the other
            touch = touch * np.where(m["hand"] == (1 if one[1] // 8 % 2 else -1), 1.0, 0.12)
        rgb += (c["gold"] + (c["shine"] - c["gold"]) * shine) * (touch * shine * 1.05 * alive * s.hero_light)[:, None]

    # --- the spark ---------------------------------------------------------------------
    m["walk"] = (m["walk"] + beats * 0.5 * m["out"]) % 8 if m["out"] > 0.03 else m["walk"] * np.exp(-beats / 2)
    ahead = (m["lap"] - m["walk"] + 4) % 8 - 4
    size = 0.13 + 0.03 * np.sin(0.8 * f.t) + 0.06 * h.level * (1 - m["out"]) + 0.28 * m["out"]
    body = np.clip(1.6 - np.abs(ahead) / size, 0, 1) * front
    steps = np.clip(1 + ahead / 2.2, 0, 1) * (ahead < 0) * front * m["out"]
    rgb *= (1 - 0.85 * body)[:, None]
    rgb += c["sky"] * ((1.1 * body + 0.6 * steps) * alive * s.hero_light)[:, None]
