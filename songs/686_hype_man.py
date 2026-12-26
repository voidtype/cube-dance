"""A hype man and his crowd, built for one bossy party record. The front left post is the man with the
microphone: he barks in stacked yellow blocks, and every shout runs out along the rails to the others. The
three other posts are the crowd. They answer in green, taller each time he asks. On the drop he wants hands
up, so all four columns hit the ceiling and stay there, trembling. After that he runs the room: the two halves
of the crowd shove a white line back and forth, everybody sways their arms, everybody jumps, and then he
goes back to asking. In the bridge there's just him and a murmur. The second drop holds the hands up for
longer, with a wave of yellow going round them."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Be Faithful", "artist": "Fatman Scoop, Crooklyn Clan", "bpm": 101.04, "seconds": 165}
SWATCHES = {"man": "#ffc800", "crowd": "#08dc48", "teeth": "#fff2cc", "murmur": "#067a3c"}


def setup(cube):
    at = Place(cube)
    x, y, z, up = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z, at.up))
    upright = (np.abs(x) > .74) & (np.abs(z) > .74)
    who = (x > 0) + 2 * (z < 0)  # 0 is the hype man, front left. 1 front right, 2 and 3 behind
    stack = ((up * 11) % 1 > .4).astype(np.float32)
    row = np.floor(up * 11) / 11
    run = np.abs(x) < .8
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "x": x, "z": z, "up": up, "front": z > .8,
            "upright": upright, "who": who.astype(int), "stack": stack, "row": row,
            "floor": (up < .14) & ~upright, "roof": (up > .86) & ~upright, "rail": ~upright, "mid": run,
            "far": ((x + 1) + (1 - z)) / 2, "blockx": ((x + 1) * 5 % 1 > .42).astype(np.float32),
            "blockz": ((z + 1) * 5 % 1 > .42).astype(np.float32), "ph": 0.0, "shout": 0.0,
            "tall": np.full(4, .2), "rings": [], "line": 0.0, "stomp": 0.0, "clap": 0.0}


def put(rgb, colour, amount):
    rgb += np.asarray(amount, np.float32)[:, None] * colour


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    db = dt / s.span
    if f.discontinuity:
        q["rings"].clear()
    if s.drop:
        q["ph"] = 0.0
        q["rings"].clear()
    q["ph"] += db
    if ear.beat:
        q["ph"] += .5 * (round(q["ph"]) - q["ph"])
    ph = q["ph"]
    n = int(ph + .08)
    alive = min(1.0, 3 * f.energy)
    up, x, who, upright = q["up"], q["x"], q["who"], q["upright"]
    drive = s.drive
    # The last two bars before a drop shrink back to a whisper
    hush = float(np.clip((8 - s.togo) / 6, 0, 1)) if s.togo < 8 else 0.0
    party = drive * (1 - hush)

    hold = 16 if s.drops < 2 else 32
    if s.since < hold:
        scene = "hands"
    elif party < .4:
        scene = "alone"
    else:
        scene = ("ask", "shove", "sway", "jump")[(n // 16) % 4]

    # His voice
    if h.note:
        q["shout"] = 1.0
        q["rings"] = q["rings"][-3:] + [[0.0, .7 + .3 * h.level]]
    q["shout"] *= np.exp(-db / .8)
    q["stomp"] = 1.0 if ear.beat else q["stomp"] * np.exp(-db / .45)
    q["clap"] = 1.0 if ear.snap else q["clap"] * np.exp(-db / .5)
    loud = max(q["shout"], .8 * h.level)
    asking = n % 8 < 4
    rounds = n % 32 // 8

    # How tall everybody stands
    goal = np.full(4, .16)
    if scene == "hands":
        goal = .95 + .09 * np.sin(ph * 2 * np.pi * np.array([1.5, 2, 1, 1.75]) + np.array([0, 2, 4, 1]))
    elif scene == "ask":
        reply = min(1.0, .42 + .17 * rounds) * (.62 + .38 * max(q["stomp"], loud))
        goal[:] = (.2 + .1 * q["stomp"]) if asking else reply
        goal[0] = .3 + .65 * loud if asking else .28
    elif scene == "shove":
        goal[[0, 2]] = (.35 + .6 * loud) if asking else .3 + .2 * q["stomp"]
        goal[[1, 3]] = .3 + .2 * q["stomp"] if asking else .4 + .55 * max(loud, q["stomp"])
    elif scene == "alone":
        goal[0] = .15 + .7 * loud * (1 - .6 * hush)
        goal[1:] = (.1 + .16 * ear.rumble) * (1 - hush)
    q["tall"] += (goal - q["tall"]) * (1 - np.exp(-db / np.where(goal > q["tall"], .06, .3)))
    tall = q["tall"]

    man, crowd, teeth = c["man"], c["crowd"], c["teeth"]
    # The crowd's feet: a stomp on the kick, always there under the beat
    put(rgb, c["murmur"], q["floor"] * q["blockx"] * q["blockz"] * np.clip(1.5 * q["stomp"] - .25, 0, 1) * party)
    if scene == "sway":
        # A field of arms, feet planted, hands going side to side together
        lean = np.sin(ph * np.pi / 2) * .62
        arm = (x - lean * up + .12 * q["z"] + 2) * 2.4
        lit = (arm % 1 < .4) * (.35 + .65 * up)
        his = np.floor(arm) % 2 == 0
        put(rgb, man, lit * his * party * .85)
        put(rgb, crowd, lit * ~his * party)
    elif scene == "jump":
        # Two gangs, one in the air while the other lands
        for side, tone in ((0, man), (1, crowd)):
            high = abs(np.sin(np.pi * (ph + side) / 2)) ** .8
            gang = (who == side) | (who == 3 - side)
            near = np.abs(up - (.14 + .74 * high)) < .2
            put(rgb, tone, gang * near * np.where(upright, q["stack"], q["blockx"] * q["blockz"]) * party)
    else:
        lit = upright * q["stack"] * (q["row"] < tall[who])
        put(rgb, man, lit * (who == 0) * (.95 if scene != "alone" else .5 + .5 * loud))
        if scene == "shove":  # two camps: left is his, right is theirs
            put(rgb, man, lit * (who == 2) * .7)
            put(rgb, crowd, lit * ((who == 1) | (who == 3)) * .95)
        else:
            put(rgb, crowd, lit * (who > 0) * (.95 if scene != "alone" else .45))
        # A white mouth at the top of each column
        tip = upright * (np.abs(up - tall[who]) < .045)
        put(rgb, teeth, tip * (.8 if scene != "alone" else .8 * (who == 0) * loud))

    if scene == "shove":
        push = (.62 if asking else -.62) * (.55 + .45 * loud)
        q["line"] += (push - q["line"]) * (1 - np.exp(-db / .35))
        gap = x - q["line"]
        blocks = q["rail"] * q["blockx"] * q["blockz"] * (.55 + .45 * q["stomp"]) * party
        put(rgb, man, blocks * ((gap < 0) & (gap > -.6)) * .8)
        put(rgb, crowd, blocks * ((gap > 0) & (gap < .6)) * .85)
        put(rgb, teeth, q["rail"] * (np.abs(gap) < .07) * party)
    elif scene == "hands":
        # The ceiling they are all touching, in handprints that swap colours on the beat
        cell = (np.floor((x + 1) * 5) + np.floor((q["z"] + 1) * 5) + n) % 2 == 0
        prints = q["roof"] * q["blockx"] * q["blockz"]
        put(rgb, man, prints * cell * .85)
        put(rgb, crowd, prints * ~cell * .85)
        if s.drops > 1:
            wave = np.abs((q["far"] - ph / 2) % 2 - 1) < .22
            put(rgb, man, wave * upright * q["stack"] * .8)
    elif scene == "ask":
        # The answer comes back along the rails towards him
        if not asking:
            back = 2 - (ph % 4) * .55
            put(rgb, crowd, q["rail"] * q["blockx"] * q["blockz"] * (np.abs(q["far"] - back) < .2 + .1 * rounds) * party)
    # Hands clap together in the middle of the front rail
    clap = q["clap"] * party
    if clap > .03:
        gap = np.abs(np.abs(x) - .5 * (1 - q["clap"]))
        put(rgb, teeth, q["roof"] * q["front"] * (gap < .2) * clap * .9)

    rgb *= s.light * alive

    # The shouts themselves, on top of everything
    live = []
    for ring in q["rings"]:
        ring[0] += db
        go = ring[0] * 1.5
        if go < 2.2:
            live.append(ring)
            edge = np.abs(q["far"] - go) < .13
            put(rgb, man, q["rail"] * edge * ring[1] * (1 - go / 2.6) * alive * s.hero_light * (1 - .5 * hush))
    q["rings"] = live
    glow = upright * (who == 0) * (up < .25 + .7 * loud) * q["stack"] * loud
    put(rgb, man, glow * .5 * alive * s.hero_light * (1 - .5 * hush))
    np.minimum(rgb, 1, out=rgb)
