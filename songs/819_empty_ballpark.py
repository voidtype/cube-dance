"""A ballpark in 1967. The square on the floor is the diamond: mown stripes of grass, cream chalk down the
foul lines, a white bag on every corner, and two runners in red who steal a base every few beats. Up on the
front rail is a scoreboard with nine windows, and every syllable that's sung lights the next one. Each
strum sends a block of warm light up one of the front posts. Just before a chorus the park holds its
breath. Then the ball is hit: it goes up a front post, right along the top edge and out of the park, and
red, white and blue bunting drops along the whole rail and swings to the song. When the chorus is over a slow
hard-edged shadow crosses the empty field. The later choruses are night games under floodlights.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": 'Mrs. Robinson - From "The Graduate" Soundtrack', "artist": "Simon & Garfunkel", "bpm": 181.84, "seconds": 247}
SWATCHES = {"grass": "#1fae2c", "chalk": "#ffe9b8", "ball": "#ffffff", "clay": "#d8602a", "red": "#f01424",
            "lamp": "#ffb028", "dusk": "#2a2a8c"}


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    px, pz = np.abs(x) > 0.96, np.abs(z) > 0.96
    post = px & pz
    # Home is the front left corner. First is front right, then second and third behind.
    along = np.where(pz & (z > 0), x, np.where(px & (x > 0), -z, np.where(pz, -x, z)))
    side = np.where(pz & (z > 0), 0, np.where(px & (x > 0), 1, np.where(pz, 2, 3)))
    lap = side + np.clip(along / 2.7 + 0.5, 0, 1)
    floor, roof = y < -0.96, y > 0.96
    front = z > 0.96
    outer = np.maximum(np.abs(x), np.abs(z)) > 1.31
    s_ = np.clip(along / 2.7 + 0.5, 0, 0.9999)
    # Four swags of bunting a side, each a half circle hung from the rail
    swag = (s_ * 4) % 1.0 - 0.5
    hang = np.hypot(swag * 1.15, (1.36 - y) * 1.25)
    cols = np.where(hang < 0.20, 0, np.where(hang < 0.40, 1, 2))
    # The ball: up a front post, along the top of the front, then away down the side
    def way(sign):
        far = np.full(cube.n, 9.0, np.float32)
        up = post & front & (sign * x < 0)
        far[up] = (y[up] + 1.35) / 2.7
        top = roof & front & ~up
        far[top] = 1 + (sign * x[top] + 1.35) / 2.7
        rest = roof & ~front & (sign * x > 0.96)
        far[rest] = 2 + (1.35 - z[rest]) / 2.7
        return far
    slot = np.where(front & roof, np.clip(((x + 1.35) / 2.7 * 9).astype(int), 0, 8), -1)
    pane = np.abs((x + 1.35) / 2.7 * 9 % 1.0 - 0.5) < 0.40
    F, R, P = (np.flatnonzero(v) for v in (floor, roof, ~floor & ~roof))
    slim = lambda v, i: v[i].astype(np.float32)
    bag = np.where(cube.corners, np.where(z > 0, np.where(x < 0, 0, 1), np.where(x > 0, 2, 3)), -1)
    dye = np.array([(0.10, 0.23, 1.0), (0.85, 0.85, 0.85), (0.94, 0.08, 0.14)], np.float32)[cols]
    small = roof & ~front & (np.abs(s_ * 9 % 1.0 - 0.5) < 0.3)
    return {"hero": Hero("voice", 250, 1000), "score": Score(fade=False), "F": F, "R": R, "P": P,
            "lap": slim(lap, F), "mow": slim(~cube.corners, F), "bag": bag[F],
            "chalk": (slim(outer & (y < -1.29) & ((side == 0) | (side == 3)), F) * 0.75)[:, None],
            "py": slim(y, P), "half": slim(np.sign(x) * np.where(z > 0, 1, -1), P), "bank": slim(y < -0.72, P),
            "mid": slim(y > -0.96, P), "lean": slim(x + 0.25 * y, np.concatenate((F, P))),
            "slot": slot[R], "pane": slim(pane, R), "small": np.where(small, s_, 9)[R], "wide": slim(np.abs(s_ - 0.5), R),
            "swag": slim(swag, R), "hang": slim(hang, R), "dye": dye[R], "swag_no": (s_ * 4).astype(int)[R],
            "ways": (way(1).astype(np.float32), way(-1).astype(np.float32)), "cheer": 0.0, "in": False, "chorus": 0, "ball": 9.0, "hit": 0, "wait": 0.0,
            "slots": np.zeros(9), "next": 0, "run": 0.0, "from": 0.0, "bags": np.zeros(4), "strums": [], "strum": 0,
            "shade": 9.0, "stripe": 0.0, "to": 0.0, "count": 0.0, "flare": np.zeros(4), "swing": 0.0, "rest": 0.0}


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear, beats, y = m.ear, f.dt / m.span, s["py"]
    if f.discontinuity:
        s.update({"in": False, "chorus": 0, "cheer": 0.0, "ball": 9.0, "shade": 9.0, "strums": [], "slots": np.zeros(9), "next": 0, "rest": 0.0})
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    s["count"] += beats

    # --- is it a chorus? The deck knows; without one, the weight of the song says ---
    song = f.track if f.track and f.track.phrase else None
    chorus = song.phrase.kind == "chorus" if song else m.storm > 0.6
    if m.drop or chorus and not s["in"]:
        if s["rest"] > 6 or m.drop and not s["in"]:
            s["chorus"] += 1
            s["ball"], s["wait"], s["shade"] = 0.0, 0.0, 9.0
            s["cheer"] = max(s["cheer"], 0.8)
        s["in"] = True
    elif s["in"] and not chorus:
        s["in"], s["shade"] = False, 0.0
    s["rest"] = 0.0 if s["in"] else s["rest"] + beats
    s["cheer"] += (s["in"] - s["cheer"]) * (1 - np.exp(-beats / (0.4 if s["in"] else 2.0)))
    cheer = s["cheer"]
    night = s["chorus"] >= 3
    hush = 1.0 if m.togo > 5 or s["in"] else 0.30  # the park holds its breath
    s["wait"] += beats
    if s["in"] and s["wait"] > 7.5 and ear.beat:  # and another one goes out, from the other side
        s["ball"], s["wait"] = 0.0, 0.0
        s["hit"] += 1
    s["ball"] += beats * way * 0.72

    # --- the field ---
    grass = c["grass"] * (0.62 if night else 1.0) + c["dusk"] * (0.25 if night else 0.0)
    if ear.beat and int(ear.beats) % 4 == 0:
        s["to"] += 1
    s["stripe"] += (s["to"] - s["stripe"]) * (1 - np.exp(-beats / 0.5))
    mown = (s["lap"] * 7 + s["stripe"] * 0.5 * way) % 1.0 < 0.5
    field = grass * (s["mow"] * (0.09 + 0.62 * mown) * (0.8 + 0.2 * ear.rumble))[:, None] + c["chalk"] * s["chalk"]
    s["bags"] *= np.exp(-beats / 1.5)
    bags = np.append(0.30 + 0.75 * s["bags"], 0.0).astype(np.float32)[s["bag"]]
    field += c["chalk"] * bags[:, None]

    # The runners: a lead off the bag, then away
    if s["count"] >= 4 and ear.beat:
        s["count"] = 0.0
        s["from"] += 1
    s["run"] += np.clip(s["from"] - s["run"], -9, 9) * (1 - np.exp(-beats / 0.9))
    for k in ((0, 2) if cheer < 0.5 else (0, 1, 2, 3)):
        at = (s["run"] + k) % 4
        base = int(round(at)) % 4
        if abs((at - base + 2) % 4 - 2) < 0.08:
            s["bags"][base] = max(s["bags"][base], 0.75)
        back = (at - s["lap"] + 2) % 4 - 2
        man = np.clip((0.11 - np.abs(back)) * 60, 0, 1)
        dust = (back > 0) * np.clip(1 - back / 0.45, 0, 1) * min(1.0, 3 * abs(s["from"] - s["run"]))
        field *= 1 - 0.95 * np.maximum(man, 0.7 * dust)[:, None]
        field += c["clay"] * (0.7 * dust)[:, None] + c["red"] * (1.2 * man)[:, None]

    # --- each strum goes up a front post, and up one at the back ---
    if ear.snap or ear.kick and len(s["strums"]) < 4 and (not s["strums"] or s["strums"][-1][0] > 0.4):
        s["strums"] = s["strums"][-5:] + [[0.0, 1 if s["strum"] % 2 else -1]]
        s["strum"] += 1
    glow = np.zeros_like(y)
    for one in s["strums"]:
        one[0] += beats / 2.2
        head = -1.0 + 2.6 * one[0]
        glow = np.maximum(glow, (s["half"] * one[1] > 0) * (y < head) * (y > head - 0.62) * (1.0 - 0.3 * one[0]))
    s["strums"] = [one for one in s["strums"] if one[0] < 1.3]
    posts = c["lamp"] * (glow * (0.72 if not night else 0.55))[:, None] + grass * (s["bank"] * 0.5)[:, None]

    # --- night games: floodlights come down the posts ---
    if night and cheer > 0.02:
        reach = 0.95 - 1.15 * cheer - 0.12 * ear.thump
        beam = np.clip((y - reach) * 12, 0, 1) * (0.25 + 0.5 * np.clip((y + 0.2) / 1.2, 0, 1))
        posts += c["ball"] * (beam * cheer * (1 - 0.7 * (glow > 0)))[:, None]

    # --- the shadow, slowly, left to right ---
    if s["shade"] < 9:
        s["shade"] += beats / 12
        front_edge = -2.9 + 3.4 * s["shade"]
        place = s["lean"]
        dark = (np.clip((front_edge - place) * 14, 0, 1) * np.clip((place - front_edge + 1.7) * 14, 0, 1))[:, None]
        for part, d in ((field, dark[:len(field)]), (posts, dark[len(field):])):
            part *= 1 - 0.90 * d
            part += c["dusk"] * (0.30 * d)
        if front_edge > 3.2:
            s["shade"] = 9.0
    rgb[s["F"]] += field * (hush * alive)
    rgb[s["P"]] += posts * (hush * alive)

    # --- the singers: the scoreboard in the verse, the bunting in the chorus ---
    s["flare"] *= np.exp(-beats / 1.2)
    if h.note:
        if s["next"] >= 9:
            s["slots"][:], s["next"] = 0.0, 0
        s["slots"][s["next"]] = 1.35
        s["flare"][s["next"] % 4] = 1.0
        s["next"] += 1
    s["slots"] = np.where(s["slots"] > 0.62, np.maximum(0.62, s["slots"] - beats * 0.5), s["slots"])
    if h.on and s["next"]:
        s["slots"][s["next"] - 1] = max(s["slots"][s["next"] - 1], 0.7 + 0.5 * h.level)
    board = (np.append(s["slots"], 0.0)[s["slot"]] + 0.10 * (s["slot"] >= 0)) * s["pane"]
    rail = c["chalk"] * (board * alive * (1 - cheer) * max(hush, 0.45))[:, None]
    # The same number shows small on the other three sides
    shown = s["small"] < s["next"] / 9
    rail += c["lamp"] * (shown * 0.35 * alive * (1 - cheer) * hush)[:, None]
    if cheer > 0.02:
        s["swing"] += beats * way * np.pi / 2
        drop = np.clip(cheer * 1.6 - 0.15 - s["wide"] * (s["ball"] < 1), 0, 1)
        lean = 0.10 * np.sin(s["swing"])
        size = 0.52 + 0.05 * ear.thump
        hang = s["hang"] + lean * s["swag"] * 2
        cloth = (hang < size * drop)
        rail += s["dye"] * (cloth * alive * cheer * (0.62 + 0.45 * s["flare"][s["swag_no"]] + 0.1 * h.level))[:, None]
    rgb[s["R"]] += rail

    # --- the ball ---
    if s["ball"] < 3.6:
        back = s["ball"] - s["ways"][s["hit"] % 2]
        ball = np.clip((0.085 - np.abs(back)) * 50, 0, 1)
        tail = (back > 0) * np.clip(1 - back / 0.55, 0, 1) ** 1.5
        rgb *= 1 - 0.85 * np.maximum(ball, tail)[:, None]
        rgb += c["ball"] * ((1.3 * ball + 0.55 * tail) * alive)[:, None]
    elif hush < 1:  # waiting on the plate
        rgb[s["F"]] += c["ball"] * ((s["bag"] == 0) * (0.5 + 0.4 * ear.thump) * alive)[:, None]
