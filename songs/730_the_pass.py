"""A fussy head chef at the pass. A white plate slides along the front rail, the front posts are stacked with
neat blocks of colour, one a beat, a swinging heat lamp gives it all one hot look on every horn stab, and at the end
of the bar the lot is swept off. The drop loses its temper: pairs of plates fly out of the middle and
splatter on the frame. Then come plates spinning on sticks, a belt that won't stop, and a tower that
always falls. The plainest plate, white with a single olive, is the one that's kept."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "It Just Won't Do - Radio Edit", "artist": "Tim Deluxe, Sam Obernik", "bpm": 129.99, "seconds": 199}
SWATCHES = {"tomato": "#ff1a0a", "basil": "#0fd63a", "mustard": "#ffc400", "beet": "#ff1486", "sea": "#0a86ff",
            "china": "#fff6ea", "lamp": "#ff7a18", "olive": "#7fd000"}
FOOD = ("tomato", "basil", "mustard", "beet", "sea")
# Where the plates land, the same on the left and the right. All but the last pair face the crowd
AIM = np.array([[1, -0.55, 1], [0.45, 1, 1], [1, 0.6, 1], [0.6, -1, 1], [1, 1, 0.9], [1, 0, 1], [1, -0.9, 0.9], [1, 0.3, -0.4]], np.float32)


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    front = z > 0.7
    post = (np.abs(x) > 0.7) & (np.abs(z) > 0.7)
    return {
        "hero": Hero("stab", 350, 1800), "score": Score(), "x": x, "y": y, "z": z, "up": np.asarray(at.up, np.float32),
        "side": np.where(front, 1.0, np.where(z > -0.7, 0.34, 0.12)).astype(np.float32), "post": post,
        "pillar": (post & front).astype(np.float32), "belt": ((np.abs(y) > 0.7) & ~post).astype(np.float32),
        "rail": np.flatnonzero(front & (y < -0.7) & (np.abs(x) < 0.76)),
        "shelf": np.flatnonzero(front & (y > 0.7)),
        "ring": (np.arctan2(y, x) / (2 * np.pi)).astype(np.float32), "far": np.hypot(x, z),
        "plates": [], "sweeps": [], "thrown": 0, "mix": 0.0, "bar": 0.0, "belt_at": 0.0, "belt_to": 0.0,
        "stack": 0, "drop_in": 9.0, "kick": 9.0,
    }


def smooth(v):
    v = min(1.0, max(0.0, v))
    return v * v * (3 - 2 * v)


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, x, y, z, up, side = s.ear, m["x"], m["y"], m["z"], m["up"], m["side"]
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        m["plates"].clear(), m["sweeps"].clear()
        m["mix"] = 0.0
    want = float(np.clip((s.storm - 0.55) / 0.3, 0, 1))
    m["mix"] += (want - m["mix"]) * (1 - float(np.exp(-beats / 0.5)))
    if s.drop:
        m["mix"], m["thrown"], m["stack"] = 1.0, 0, 0
        m["plates"].clear(), m["sweeps"].clear()
    big, busy = m["mix"], s.drive
    menu = s.scene + 2 * s.drops
    food = np.stack([c[FOOD[(k + menu) % 5]] for k in range(5)]).astype(np.float32)
    white = np.zeros(len(y), np.float32)
    m["kick"] = 0.0 if ear.kick else m["kick"] + beats
    m["drop_in"] = 0.0 if ear.beat else m["drop_in"] + beats
    m["bar"] = float(ear.beats % 4) + min(0.99, m["drop_in"]) if busy > 0.35 else (m["bar"] + 0.5 * beats) % 4
    bar = m["bar"]

    # --- the pass: one neat plate a bar, stacked a block a beat -------------------------------
    calm = (1 - big) * alive
    if calm > 0.02:
        away = smooth((bar - 3.35) / 0.6)  # swept off to the right at the end of the bar
        level = np.floor(up * 4 - 1e-4)
        settle = 0.5 * (1 - min(1.0, (bar % 1.0) / 0.18)) ** 2  # the newest block drops into place
        have = (level < np.floor(bar)) | ((level == np.floor(bar)) & (up * 4 % 1.0 >= settle))
        gap = np.abs(up * 4 % 1.0 - 0.5) < 0.40
        gone = np.clip((x + 1.25 - 2.6 * away) * 8, 0, 1)
        both = 1.0 if busy > 0.35 or s.drops else (x < 0)
        stack = have * gap * m["pillar"] * gone * both
        hot = (0.30 + 0.45 * busy) + 0.35 * ear.thump * busy
        rgb += food[level.astype(int) % 4] * (stack * hot * calm)[:, None]
        if busy > 0.35:  # the same order goes out along the sides and the shelf
            tick = (np.floor(4 * (np.where(np.abs(z) < 0.7, z, x) + 1) - ear.beats) % 4).astype(int)
            rgb += food[tick] * ((tick == ear.beats % 2) * m["belt"] * (y > 0) * side * (0.55 + 0.4 * ear.thump) * busy * calm)[:, None]
        # The plate itself
        slide = -1.6 + 1.6 * smooth(bar / 0.8) + 1.9 * away
        rail = m["rail"]
        off = np.abs(x[rail] - slide)
        dish = np.clip((0.46 - off) * 14, 0, 1)
        pile = off < 0.05 + 0.06 * min(3.0, np.floor(bar))
        rgb[rail] *= (1 - dish)[:, None]
        rgb[rail] += c["china"] * (dish * ~pile * 0.85 * calm)[:, None] + food[int(bar) % 4] * (dish * pile * calm)[:, None]
        if away > 0 and away < 1:  # the back of the hand
            white += np.clip(1.6 - np.abs(x - (2.6 * away - 1.25)) / 0.09, 0, 1) * side * (z > 0.7) * (0.8 * calm)

    # --- the drop: he loses his temper ------------------------------------------------------
    scene = (s.scene + (s.drops - 1) * 2) % 4 if s.drops else 0
    power = big * alive
    if big > 0.02:
        if s.drop or ear.kick and scene == 0:
            for _ in range(2 if s.drop else 1):
                m["plates"].append([0.0, m["thrown"] % len(AIM), m["thrown"] % 5])
                m["thrown"] += 1
        if scene == 1:  # spinning on sticks, one plate to a post, dipping on the kick
            for k in range(2):
                lift = 0.45 * np.cos(np.pi * (ear.beats % 2) + np.pi * smooth(m["drop_in"] / 0.4)) * (1 if k else -1)
                wobble = 0.16 * np.sin(2 * np.pi * (m["bar"] * 0.5 + 0.25 * k))
                height = np.where(x > 0, 1, -1) * lift + wobble * (z + 0.5 * x) + (0.42 if k else -0.42)
                disc = np.abs(y - height)
                rgb += food[k + 2 * (ear.beats // 8 % 2)] * ((disc < 0.20) * side * 0.95 * power)[:, None]
                white += np.clip(1.5 - np.abs(disc - 0.24) / 0.035, 0, 1) * side * power
        elif scene == 2:  # the belt, round the front and round again
            if ear.kick:
                m["belt_to"] += 1 / 12
            m["belt_at"] += (m["belt_to"] - m["belt_at"]) * (1 - float(np.exp(-beats / 0.12)))
            place = (m["ring"] - m["belt_at"]) * 12
            which = np.floor(place)
            part = np.abs(place - which - 0.5)
            order = which.astype(int) % 12
            kept = order % 3 < 2
            rgb += food[order // 3] * ((part < 0.36) * kept * side * (0.75 + 0.35 * ear.thump) * power)[:, None]
            white += (part >= 0.36) * (part < 0.47) * kept * side * (0.8 * power)
        elif scene == 3:  # the tower: a storey a beat, and down it comes
            if ear.beat:
                m["stack"] = m["stack"] + 1 if 2 <= m["stack"] < 7 else 2
            floors = np.floor(up * 6 - 1e-4)
            fall = smooth(m["drop_in"] / 0.8) if m["stack"] >= 7 else 0.0
            lean = 0.10 * m["stack"] * float(np.sin(np.pi * m["bar"] / 2)) / 6
            local = up * 6 + 6 * fall + lean * x * 6
            floors = np.floor(local - 1e-4)
            there = (floors < m["stack"]) & (floors >= 0) & (np.abs(local - floors - 0.5) < 0.40)
            newest = floors == m["stack"] - 1
            rgb += food[floors.astype(int) % 5] * (there * side * (0.50 + 0.55 * newest) * (1 - 0.6 * fall) * power)[:, None]
    for plate in m["plates"]:
        plate[0] += beats
        age, where, dye = plate
        go = min(1.0, age / 0.4) ** 0.7
        goal = AIM[where]
        off = np.sqrt(np.square(np.abs(x) - goal[0] * go) + np.square(y - goal[1] * go) + np.square(z - goal[2] * go))
        # Whole until it lands, then a splash with a hole in it
        after = max(0.0, age - 0.4)
        r = 0.50 + 0.42 * after ** 0.6
        blot = (off < r) & (off > 0.42 * after)
        fade = float(np.exp(-after / 1.5)) * power * (0.4 + 0.6 * side)
        rgb += food[dye] * (blot * fade)[:, None]
        white += np.clip(1.5 - np.abs(off - r - 0.05) / 0.04, 0, 1) * fade * float(np.exp(-after / 0.6))
    m["plates"] = [p for p in m["plates"] if p[0] < 2.6][-7:]

    # The snare is the arm that clears the table
    if ear.snap and power > 0.4 and s.since > 0.7 and (not m["sweeps"] or m["sweeps"][-1][0] > 0.8):
        m["sweeps"].append([0.0, 1 if ear.beats % 4 < 2 else -1])
    for sweep in m["sweeps"]:
        sweep[0] += beats
        edge = x * sweep[1] - (-1.2 + 3.2 * sweep[0])
        rgb *= (1 - 0.75 * ((edge < 0) & (edge > -0.55)))[:, None]
        white += np.clip(1.5 - np.abs(edge) / 0.08, 0, 1) * side * (0.9 * power)
    m["sweeps"] = [w for w in m["sweeps"] if w[0] < 0.95]
    rgb += c["china"] * white[:, None]
    rgb *= s.light

    # The one that's kept: a plain plate and a single olive, hopping on the bass
    if power > 0.02:
        rail = m["rail"]
        off = np.abs(x[rail])
        rgb[rail] *= (off > 0.62)[:, None]
        rgb[rail] += c["china"] * ((off < 0.54) * (off > 0.20) * (0.55 + 0.4 * ear.rumble) * power)[:, None]
        rgb[rail] += c["olive"] * ((off < 0.15) * power)[:, None]
        rgb[rail] += c["tomato"] * ((off < 0.045) * power)[:, None]

    # The heat lamp swings over it all, and flares on the horns
    glare = h.level * h.shine * alive * s.hero_light * (0.25 + 0.75 * float(np.exp(-h.since / (0.7 * s.span))))
    if glare > 0.03:
        swing = 0.42 * float(np.cos(np.pi * (ear.beats % 8 + min(0.99, m["drop_in"])) / 4))
        drop = 2.0 - y
        beam = np.abs(x - swing * drop) - (0.10 + 0.13 * h.level) * drop
        lit = np.clip(0.5 - beam * 12, 0, 1) * (z > 0.7) * glare
        lit[m["rail"]] *= 0.35 if big > 0.5 else 0.6
        rgb *= (1 - 0.7 * lit)[:, None]
        rgb += c["lamp"] * (0.95 * lit)[:, None]
        core = np.zeros_like(lit)
        core[m["shelf"]] = lit[m["shelf"]]
        rgb += c["china"] * (0.35 * core)[:, None]
    np.minimum(rgb, 1.5, out=rgb)
