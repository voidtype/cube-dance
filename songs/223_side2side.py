"""A tennis match at speed. The cube is a court with a player on its left face and one on its right.

The ball is the song's voice: every note is a racket hit that sends a lime streak side to side, or
volleys it back in mid-air. The crowd sits along the top rails as pale heads, and their lit sides
turn to follow the ball, a wave of them at a time. Four chalk ticks at mid-rail are the net.
Between the big parts each player stands as one solid post, cross-court from the other, and
the one who must hit next is bright.
Intro: a dark, empty court. The crowd takes its seats one by one while the ball is bounced, then a
lonely rally. Before each drop everything goes dark but one ball tossed up a post.
First drop: an ace. A giant lime ball smashes through the left side and paints clay below its flight,
and the return wipes it off again. Then the clay court seesaws under the rally, becomes the half that
must hit next, a doubles match in two corners, and two courts crossing with chalk where they meet.
Breakdown: the Hawk-Eye review. One long lob climbs a post along a dotted path, and thin violet
planes scan the frame with it. Where two of them cross it's OUT, in red.
Second drop: the night session. The ball is smashed down from the roof and an electric blue shock
runs out from the floor, then tilted camera sheets swing round and the ball leaves frozen prints.
Match point: a wall jumps to whoever must hit next while the camera sheet slices through it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, turned

API = 1
SONG = {"title": "Side2Side", "artist": "Subsonic, Aleya Mae", "bpm": 174, "seconds": 223}
SWATCHES = {"ball": "#c8ff00", "clay": "#ff4a08", "hard": "#1238ff", "chalk": "#fff2dc",
            "crowd": "#ff9a78", "out": "#ff0030", "shade": "#5a3cff"}
CLAY, NIGHT = (0, 1, 2, 3, 1, 2), (0, 3, 1, 2, 4, 4)  # a new formation every eight bars
SEATED = np.array([4, 7, 1, 8, 3, 0, 6, 2, 5])  # who sits down first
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
        "hero": Hero("voice", 280, 1000), "score": Score(fade=False), "at": g, "xyz": np.asarray(cube.xyz, np.float32),
        "lane": lane, "over": over, "stand": lane[2] | lane[3], "seat": seat % 1.0,
        "row": np.floor(seat) / 9, "net": (np.abs(g.x) < 0.05),
        "x": -1.0, "way": 1, "on": 0, "fly": False, "idle": 9.0, "hit": 0.0, "hits": 0, "spot": np.zeros(3),
        "gaze": np.zeros(24), "trail": [], "lob": 0.0, "lobs": 0, "floaty": 0.0, "bounce": 9.0,
        "level": 0.0, "peak": 1e-3, "match": 0.0, "since": 999.0, "aces": 0, "gap": 99.0, "verse": 0.0, "rest": 0.0,
        "call": 0.0, "called": 0, "tilt": 0.0, "turn": 0.0, "print": 0.0, "dark": 1.0, "count": 0,
        "must": 1, "stood": 9.0, "togo": 99.0, "arrived": 0.0, "review": 0.0, "early": SEATED[np.clip(np.floor(seat), 0, 8).astype(int)] + 2.0 * (g.z < 0),
    }


def lay(rgb, light, colour):
    """Add light in one colour, touching only the lights that get any."""
    at = np.flatnonzero(light)
    rgb[at] += np.asarray(light[at], np.float32)[:, None] * np.asarray(colour, np.float32)


def sheet(p, half, axis=1, at=0.0, **turn):
    """A flat sheet across one axis, turned, then moved along x."""
    normal = turned(np.eye(3, dtype=np.float32), **turn)[:, axis]
    return np.abs(p @ normal - np.float32(at * normal[0])) - half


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
    s["togo"] = togo if s["since"] > 16 else 99.0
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
        s.update(match=0.0, since=999.0, aces=0, gap=99.0, verse=0.0, rest=0.0, floaty=0.0, dark=1.0, fly=False, x=-1.0, way=1, count=0,
                 arrived=0.0, review=0.0)
    drop = follow(f, s, ear, beats, span)
    match = s["match"]
    alive = min(1.0, 4 * f.energy)
    night = s["aces"] > 1
    court = c["hard"] if night else c["clay"]
    scene = (NIGHT if night else CLAY)[int(s["since"] // 32) % 6 if s["since"] < 999 else 0]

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
    # Whose turn it is, for the big shapes: they stay at least two beats, however fast the notes run
    s["stood"] += beats
    if drop or way != s["must"] and s["stood"] > 1.9:
        s["must"], s["stood"] = way, 0.0
    must = s["must"]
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
    s["arrived"] = 99.0 if s["aces"] else s["arrived"] + ear.beat / 8
    head = head & (s["early"] < s["arrived"])
    lay(rgb, (head * (1 - floaty * bool(s["aces"])) * (0.6 * alive * (1 - 0.6 * match))), c["crowd"])
    lay(rgb, (s["net"] * (0.25 + 0.35 * ear.thump * (1 - match)) * alive), c["chalk"])

    # --- the players: they walk on after the crowd starts to arrive, and stand up into a post each ---
    there = (1 - match) * (1 - floaty) * alive
    if there > 0.02 and s["arrived"] > 4:
        tall = g.y < -1.3 + 2.7 * min(1.0, s["arrived"] - 4)
        for side in (-1, 1):
            post = tall & (np.abs(g.x - side) < 0.2) & (np.abs(g.z + side) < 0.2)
            lay(rgb, (post * there * (0.75 + 0.25 * ear.thump if side == must else 0.16)), court)

    # --- the court ---
    if match > 0.02:
        s["tilt"] += (0.62 * x - s["tilt"]) * (1 - np.exp(-beats / 0.45))
        s["turn"] = (s["turn"] + beats / 32 * 2 * np.pi) % (2 * np.pi)
        glow = match * (0.6 + 0.4 * ear.thump)
        other = None
        if scene == 0 and night:  # the replay camera swings round a tilted sheet
            d = sheet(s["xyz"], 0.32, yaw=s["turn"], pitch=0.6)
        elif scene == 0:  # the court seesaws towards whoever has the ball
            d = sheet(s["xyz"], 0.3, roll=s["tilt"])
        elif scene == 1:  # only the half of the player who must hit it, as a hard-sided block
            d = np.maximum(-(g.x * must - 0.62), np.abs(g.y) - 0.98) * 1.3
        elif scene == 2:  # doubles: one plays low at the front, the partner high at the back
            d = np.maximum(np.maximum(0.3 - g.x * must, 0.3 - g.z), g.y - 0.25) * 1.3
            other = np.maximum(np.maximum(0.3 + g.x * must, 0.3 + g.z), -0.25 - g.y) * 1.3
        elif scene == 4:  # match point: a wall in front of whoever must hit it, and the sheet cuts through
            d = 0.62 - g.x * must
            other = sheet(s["xyz"], 0.24, yaw=2 * s["turn"], pitch=0.8)
        elif night:  # two cameras, swinging against each other
            d = sheet(s["xyz"], 0.2, yaw=s["turn"], pitch=0.75)
            other = sheet(s["xyz"], 0.14, yaw=-s["turn"], pitch=-0.9)
        else:  # two courts cross, and the ball rocks them like scissors
            d = sheet(s["xyz"], 0.22, roll=0.35 + s["tilt"])
            other = sheet(s["xyz"], 0.16, roll=s["tilt"] - 0.75)
        here = inside(d)
        lay(rgb, (here * glow), court)
        lay(rgb, (skin(d, 0.045) * 0.55 * match), c["chalk"])
        if other is not None:
            there = inside(other)
            both = here * there
            meet = both > 0
            rgb[meet] *= (1 - both[meet] * match)[:, None]
            lay(rgb, ((there - both) * glow), (c["shade"] if night else c["out"]))
            lay(rgb, (both * match), c["chalk"])
        # A line call: one edge of the far baseline, twice in eight bars
        if ear.beat and score.ear.beats % 16 == 15:
            s["call"], s["called"] = 1.0, s["called"] + 1
        s["call"] *= np.exp(-beats / 1.2)
        end = 1 if s["called"] % 2 else -1
        line = (np.abs(g.x - end) < 0.1) & (np.abs(g.y + 1) < 0.12)
        lay(rgb, (line * s["call"] * match), (c["shade"] if night else c["out"]))

    # --- the review: planes scan the frame with the lob, one more every eight bars ---
    s["review"] = s["review"] + beats if floaty > 0.5 and s["aces"] else 0.0
    if s["review"] > 0:
        strength = floaty * (0.55 + 0.45 * h.level)
        scan = inside(sheet(s["xyz"], 0.12, 0, 1.1 * lob_x, roll=0.14))
        lay(rgb, (scan * strength), c["shade"])
        if s["review"] > 32:
            cross = inside(sheet(s["xyz"], 0.07, 0, -1.2 * lob_x, yaw=0.5, roll=-0.5))
            lay(rgb, (cross * strength * (1 - scan)), c["shade"])
            called = scan * cross
            rgb[called > 0] = 0
            lay(rgb, (called * floaty), c["out"])

    # --- the drop: a giant ball, at its biggest and brightest on the first beat ---
    if s["since"] < 4:
        t, side = s["since"], 1 if s["aces"] % 4 < 2 else -1
        rgb *= 0.0 if t < 3 else t - 3
        if night:  # smashed down from the roof, and the shock runs out over the court
            hit = ball(s["xyz"] - np.array([0.35 * side, 1.35 - 2.7 * max(0.0, t - 0.7) / 0.8, 0], np.float32), 1.7)
            shock = ball(s["xyz"] - np.array([0.35 * side, -1.3, 0], np.float32), 1.5 * (t - 1.1))
            paint = inside(np.abs(shock + 0.45) - 0.45) * (t > 1.1)
            giant = inside(hit) * (t < 1.5)
        else:  # an ace through the side, clay below its flight. The return takes the clay away
            if t < 2:
                at, r = -0.95 + 1.75 * max(0.0, t - 0.5), 1.45
            else:
                at, r = 2.0 - 2.0 * (t - 2), 1.05
            hit = ball(s["xyz"] - np.array([at * side, 0.45 - 0.35 * t if t < 2 else -0.3, 0], np.float32), r)
            low = g.y < -0.1 - 0.35 * g.x * side
            paint = (low & (s["xyz"][:, 0] * side < at)).astype(np.float32)
            giant = inside(hit)
        lay(rgb, (paint * (1 - giant) * 0.9), court)
        lay(rgb, giant, c["ball"])
        lay(rgb, (skin(hit, 0.12) * (giant > 0)), c["chalk"])

    if s["dark"] < 0.999:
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
        hero = np.maximum(np.maximum(rally, 0.8 * ring), racket * np.clip(1.5 * s["hit"] - 0.25, 0, 1)) * (1 - floaty) * alive
    if floaty > 0.02:
        on, way_up = s["over"][s["lobs"] // 2 % 2]
        late = (way_up - u) if back else (u - way_up)
        size = 0.05 + 0.03 * h.shine
        lob = on * np.where(late > -size, np.clip(1 - late / (0.10 + 0.22 * h.shine), 0, 1), 0)
        hero = np.maximum(hero, lob * floaty * (0.65 + 0.35 * h.level))
        under = (g.y < -0.88) & (np.abs(g.x - lob_x) < 0.16 + 0.14 * h.level)
        if s["aces"]:  # the path still to come, in dots
            dots = on & (late < -size) & (way_up * 26 % 1 < 0.3)
            lay(rgb, (dots * 0.5 * floaty * s["dark"]), c["chalk"])
        lay(rgb, (under * 0.55 * floaty * s["dark"]), c["shade"])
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
    hero *= s["dark"]
    if 0.5 < s["togo"] < 5:  # the toss: the only light left, gone just before the racket meets it
        up = min(1.0, (5 - s["togo"]) / 3.5)
        side = 1 if s["aces"] % 2 else -1
        high = -0.75 + 1.4 * up * (2 - up)
        toss = (np.abs(g.x - side) < 0.2) & (g.z > 0.8) & (np.abs(g.y - high) < 0.12)
        hero = np.maximum(hero, toss * min(1.0, 3 * alive))
    on = np.flatnonzero(hero)
    rgb[on] *= (1 - 0.85 * np.minimum(1, hero[on]))[:, None]
    lay(rgb, hero, c["ball"])
    lay(rgb, (np.clip(hero - 0.8, 0, 1) * 1.2), c["chalk"])
    np.clip(rgb, 0, 1, out=rgb)
