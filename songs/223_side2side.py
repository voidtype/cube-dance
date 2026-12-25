"""A tennis match at speed. The cube is a court with a player on its left face and one on its right.

The ball is the song's voice: every note is a racket hit that sends a lime streak side to side, or
volleys it back in mid-air. The crowd sits along the top rails as pale heads, and their lit sides
turn to follow the ball, a wave of them at a time. Four chalk ticks at mid-rail are the net.
Intro: a dark court, the ball bounced before the serve, then a lonely rally. Breakdown: one long lob
climbs a post, floats over the top and falls the other side, with its shadow crossing the floor.
First drop: an ace. A giant ball smashes through, and the clay court itself seesaws under the
rally, chalk lines on its sides. Later the linesman calls: one hard edge, OUT. Second drop: the
night session. The court is electric blue, and the replay camera swings a tilted sheet around
while the ball leaves frozen prints of its flight.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, slab, turned

API = 1
SONG = {"title": "Side2Side", "artist": "Subsonic, Aleya Mae", "bpm": 174, "seconds": 223}
SWATCHES = {"ball": "#c8ff00", "clay": "#ff4a08", "hard": "#1238ff", "chalk": "#fff2dc",
            "crowd": "#ff9a78", "out": "#ff0030", "shade": "#5a3cff"}
LANES = ((-1, 1), (-1, -1), (1, 1), (1, -1))  # (y, z) of the four rails the ball can fly along


def setup(cube):
    g = Place(cube)
    lane = [np.hypot(g.y - y, g.z - z) < 0.2 for y, z in LANES]
    over = []  # how far along the lob each light is: up the left post, over, down the right one
    for z in (1, -1):
        side = np.abs(g.z - z) < 0.2
        u = np.where(np.abs(g.x) > 0.93, np.where(g.x < 0, (g.y + 1) / 8, 1 - (g.y + 1) / 8), 0.5 + g.x / 4)
        over.append((side & ((g.y > 0.88) | (np.abs(g.x) > 0.93)), u.astype(np.float32)))
    seat = (g.x + 1) * 4.5  # nine seats on each top rail
    return {
        "hero": Hero("voice", 280, 1000), "score": Score(fade=False), "at": g, "xyz": np.asarray(cube.xyz),
        "lane": lane, "over": over, "stand": lane[2] | lane[3], "seat": seat % 1.0,
        "row": np.floor(seat) / 9, "net": (np.abs(g.x) < 0.05),
        "x": -1.0, "way": 1, "on": 0, "fly": False, "idle": 9.0, "hit": 0.0, "hits": 0, "spot": np.zeros(3),
        "gaze": np.zeros(24), "trail": [], "lob": 0.0, "lobs": 0, "floaty": 0.0, "bounce": 9.0,
        "level": 0.0, "peak": 1e-3, "match": 0.0, "since": 999.0, "aces": 0, "gap": 99.0, "verse": 0.0, "rest": 0.0,
        "call": 0.0, "called": 0, "tilt": 0.0, "turn": 0.0, "print": 0.0, "dark": 1.0, "count": 0,
    }


def follow(f, s, ear, beats, span):
    """Is a rally at full weight? The level says so, whatever the deck calls the section."""
    wave = f.audio.wave
    now = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else f.audio.level * 0.4
    s["level"] += (now - s["level"]) * (1 - np.exp(-beats / 1.5))
    s["peak"] = max(s["peak"] * np.exp(-f.dt / 300), s["level"], 0.02)
    full = s["level"] / s["peak"]
    s["rest"] = s["rest"] + beats if full < 0.62 else max(0.0, s["rest"] - 2 * beats)
    s["rest"] = min(s["rest"], 14.0)
    s["since"] = min(999.0, s["since"] + beats)
    s["gap"] = 0.0 if full < 0.5 and s["count"] > 24 else s["gap"] + beats
    song = f.track if f.track and f.track.phrase else None
    big = bool(song and song.phrase.kind in ("chorus", "bridge"))
    if song and not big:
        s["verse"] = 8.0
    else:
        s["verse"] = max(0.0, s["verse"] - beats)
    # The deck says the big part just began and it's heard, or a held breath was followed by the loudest yet
    drop = s["since"] > 32 and s["count"] > 12 and ear.beat and (
        big and s["verse"] > 0 and full > 0.6 or not song and s["gap"] < 8 and full > 0.95)
    if big and s["aces"] == 0 and s["verse"] == 0 and full > 0.8 and s["count"] > 4:
        s["aces"], s["since"] = 1, 32.0  # mixed in halfway through a rally
    if drop:
        s["since"], s["count"] = 0.0, 0
        s["aces"] += 1
    s["count"] += ear.beat
    want = 1.0 if s["since"] < 16 or full > 0.74 and s["aces"] else 0.0
    s["match"] += (want - s["match"]) * (1 - np.exp(-beats / (0.2 if want else 3)))
    if drop:
        s["match"] = 1.0
    # The last beats before a drop go dark, if the deck knows one is near
    togo = 99.0
    if song and song.next_phrase and song.next_phrase_in is not None:
        if song.next_phrase.kind in ("chorus", "bridge") and song.phrase.kind not in ("chorus", "bridge"):
            togo = song.next_phrase_in / span
    goal = np.clip((togo - 1) / 5, 0, 1) if togo < 6 and s["since"] > 16 else 1.0
    s["dark"] += (goal - s["dark"]) * (1 - np.exp(-f.dt / 0.04))
    return drop


def render(f, rgb):
    s, c = f.state, f.colour
    g, h = s["at"], s["hero"]
    score = s["score"].follow(f, h)
    ear, span = score.ear, score.span
    beats = f.dt / span
    if f.discontinuity:
        s["trail"].clear()
        s.update(match=0.0, since=999.0, aces=0, gap=99.0, verse=0.0, rest=0.0, floaty=0.0, dark=1.0, fly=False, x=-1.0, way=1, count=0)
    drop = follow(f, s, ear, beats, span)
    match = s["match"]
    alive = min(1.0, 4 * f.energy)
    night = s["aces"] > 1
    court = c["hard"] if night else c["clay"]
    scene = int(s["since"] // 32) % 4 if s["since"] < 999 else 0

    # --- the rally ---
    s["idle"] += beats
    s["hit"] *= np.exp(-beats / 0.35)
    s["bounce"] = 0.0 if ear.beat else s["bounce"] + beats
    strike = (h.note or (ear.snap or ear.beat) and s["idle"] > (0.8 if match > 0.5 else 2.8)) and s["idle"] > 0.3
    if drop:
        s.update(x=-1.0, way=1, fly=True, idle=0.0, hit=1.0, called=0)
    elif strike:
        if s["fly"]:
            s["way"] = -s["way"]  # a volley, back from where it is
        else:
            s["way"] = -1 if s["x"] > 0 else 1
        s["fly"], s["idle"], s["hit"] = True, 0.0, 1.0
        s["hits"] += 1
        if abs(s["x"]) > 0.95:  # cross-court. The match uses the top rails too
            s["on"] = s["hits"] // 2 % 4 if match > 0.5 else s["hits"] // 3 % 2
        y, z = LANES[s["on"]]
        s["spot"] = np.array([s["x"], y, z], np.float32)
    if s["fly"]:
        s["x"] += s["way"] * 2 * beats / (0.6 if match > 0.5 else 1.1)
        if abs(s["x"]) >= 1:
            s["x"], s["fly"] = float(s["way"]), False
    x, way = s["x"], s["way"]
    want = 1.0 if match < 0.3 and (score.calm > 6 or s["aces"] and s["rest"] > 6) else 0.0
    s["floaty"] += (want - s["floaty"]) * (1 - np.exp(-beats / 2))
    floaty = s["floaty"]
    s["lob"] += beats / 12
    if s["lob"] >= 1:
        s["lob"] %= 1.0
        s["lobs"] += 1
    back = s["lobs"] % 2
    u = 1 - s["lob"] if back else s["lob"]
    lob_x = float(np.clip((u - 0.25) * 4 - 1, -1, 1))

    # --- the crowd: their heads turn, the far seats a moment later ---
    look = lob_x if floaty > 0.5 else x
    s["gaze"] = np.roll(s["gaze"], 1) if f.dt > 0 else s["gaze"]
    s["gaze"][0] = look
    delay = np.abs(s["row"] - (0.0 if way > 0 else 1.0))
    face = s["gaze"][(delay * 20).astype(int)]
    head = s["stand"] & (np.abs(s["seat"] - 0.5 - 0.3 * face) < 0.17)
    rgb += (head * (0.6 * alive * (1 - 0.6 * match)))[:, None] * c["crowd"]
    rgb += (s["net"] * (0.25 + 0.35 * ear.thump * (1 - match)) * alive)[:, None] * c["chalk"]

    # --- the court ---
    if match > 0.02:
        s["tilt"] += (0.62 * x - s["tilt"]) * (1 - np.exp(-beats / 0.45))
        s["turn"] = (s["turn"] + beats / 32 * 2 * np.pi) % (2 * np.pi)
        glow = match * (0.6 + 0.4 * ear.thump)
        if night and scene % 2 == 0:  # the replay camera swings round a tilted sheet
            d = slab(turned(s["xyz"], yaw=s["turn"], pitch=0.75), 0.17)
        elif scene % 2 == 0:  # the court seesaws towards whoever has the ball
            d = slab(turned(s["xyz"], roll=s["tilt"]), 0.3)
        else:  # only the half of the player who must hit it, as a hard-sided block
            d = np.maximum(-(g.x * np.sign(way) - 0.62), np.abs(g.y) - (0.98 if night else 0.62)) * 1.3
        rgb += (inside(d) * glow)[:, None] * court
        rgb += (skin(d if scene % 2 else np.abs(d + 0.02), 0.045) * 0.55 * match)[:, None] * c["chalk"]
        # A line call: one edge of the far baseline, twice in eight bars
        if ear.beat and score.ear.beats % 16 == 15:
            s["call"], s["called"] = 1.0, s["called"] + 1
        s["call"] *= np.exp(-beats / 1.2)
        end = 1 if s["called"] % 2 else -1
        line = (np.abs(g.x - end) < 0.1) & (np.abs(g.y + 1) < 0.12)
        rgb += (line * s["call"] * match)[:, None] * (c["shade"] if night else c["out"])

    # --- the ace: a giant ball straight through the cube, clay or paint in its wake ---
    if s["since"] < 4:
        rgb *= np.clip(s["since"] / 3 - 0.2, 0.05, 1)
        for k in range(2):  # and the return
            go = (s["since"] - 2 * k) / 1.8
            if 0 <= go < 1:
                at = (-2.1 + 4.2 * go) * (1 - 2 * k)
                d = ball(s["xyz"] - np.array([at, 0.5 - 1.0 * go, 0], np.float32), 1.55)
                rgb += skin(d, 0.13)[:, None] * c["ball"]
                rgb += (inside(d) * 0.55)[:, None] * court

    rgb *= s["dark"]

    # --- the ball, on top of everything ---
    hero = np.zeros(g.n, np.float32)
    if floaty < 0.98:
        behind = (x - g.x) * way
        tail = 1.3 if s["fly"] else max(0.0, 1.3 - 1.2 * max(0.0, s["idle"] - 0.5))
        streak = np.where(behind > -0.1, np.clip(1.25 - 1.25 * behind / (tail + 0.12), 0, 1), 0)
        rally = streak * s["lane"][s["on"]]
        if not s["fly"]:  # waiting to serve, it's bounced on the post
            y, z = LANES[s["on"]]
            t = min(s["bounce"], 1.0)
            high = y - np.sign(y) * 1.5 * t * (1 - t) * 1.6
            rally = np.maximum(rally, np.clip(1.6 - np.sqrt((g.x - x)**2 + (g.y - high)**2 + (g.z - z)**2) / 0.13, 0, 1))
        px, py, pz = s["spot"]
        gap = np.sqrt((g.x - px)**2 + (g.y - py)**2 + (g.z - pz)**2)
        ring = np.clip(1.5 - np.abs(gap - 0.75 * min(1, s["idle"] * 1.6)) / 0.07, 0, 1) * s["hit"]  # the strings ring
        racket = (np.abs(g.x - px) < 0.12) & (np.abs(g.z - pz) < 0.2) & (abs(px) > 0.95)  # the post it was hit from
        hero = np.maximum(np.maximum(rally, 0.8 * ring), racket * s["hit"]) * (1 - floaty) * alive
    if floaty > 0.02:
        on, way_up = s["over"][s["lobs"] // 2 % 2]
        late = (way_up - u) if back else (u - way_up)
        size = 0.05 + 0.03 * h.shine
        lob = on * np.where(late > -size, np.clip(1 - late / (0.10 + 0.22 * h.shine), 0, 1), 0)
        hero = np.maximum(hero, lob * floaty * (0.65 + 0.35 * h.level))
        under = (g.y < -0.88) & (np.abs(g.x - lob_x) < 0.16 + 0.14 * h.level)
        rgb += (under * 0.55 * floaty * s["dark"])[:, None] * c["shade"]
    # At night the camera keeps prints of where it has been
    if night and match > 0.3:
        s["print"] += beats
        if s["fly"] and s["print"] > 0.14:
            s["print"] = 0.0
            s["trail"].append([x, s["on"], 0.0])
            del s["trail"][:-14]
        for p in s["trail"]:
            p[2] += beats
            dot = s["lane"][p[1]] & (np.abs(g.x - p[0]) < 0.055)
            rgb[dot] = np.maximum(rgb[dot], c["shade"] * max(0.0, 1 - p[2] / 3))
    else:
        s["trail"].clear()
    hero *= max(0.25, s["dark"])
    rgb *= (1 - 0.85 * np.minimum(1, hero))[:, None]
    rgb += hero[:, None] * c["ball"]
    rgb += (np.clip(hero - 0.8, 0, 1) * 1.2)[:, None] * c["chalk"]
    np.clip(rgb, 0, 1, out=rgb)
