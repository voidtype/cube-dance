"""A room full of cardboard cut-outs with their arms folded, and one scruffy lemon figure who can't keep still.
The cut-outs are flat panels standing in the frame: bone face on the top edge, black sunglasses, magenta body.
The bass turns them edge-on, thin as a line, and back. Claps send a gust under the door. The lemon one hops
along the front, foot, foot, head. The drop blows the lot flat, slap, slap, slap, showing brown card, and they're
stood up only to be slapped down again on the beat. After the second drop they give in and turn lemon, one by one."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "No Posers (Original Mix) www.livingelectro.com", "artist": "James Egbert", "bpm": 128.0, "seconds": 210}
SWATCHES = {"card": "#ff0a8c", "bone": "#ffe6cf", "brown": "#a8480e", "lemon": "#e8ff00", "gust": "#8f9dff"}
# where each cut-out stands: five along the front, then one side, the back and the other side
STAND = np.array([(-1, 1), (-.48, 1), (0, 1), (.48, 1), (1, 1), (1, .3), (1, -.3), (1, -1), (.3, -1), (-.3, -1),
                  (-1, -1), (-1, -.3), (-1, .3)], np.float32) * 1.15
SLAPS = ((0, 8, 6), (4, 9, 12), (2, 7, 11), (1, 10, 5), (3, 8, 6), (0, 4, 9), (1, 3, 7), (2, 10, 12))


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    far = np.hypot(x[:, None] - STAND[None, :, 0], z[:, None] - STAND[None, :, 1])
    who = far.argmin(1)
    dx, dz = x - STAND[who, 0], z - STAND[who, 1]
    post = (np.abs(x) > .96) & (np.abs(z) > .96)
    off = np.where(post, (dx * np.sign(x) - dz * np.sign(z)), np.where(np.abs(z) > .96, dx, dz))
    n = len(STAND)
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z, "who": who, "off": np.abs(off),
            "post": post, "front": z > .96, "top": y > .96, "low": y < -.96, "rail": np.abs(y) > .96,
            "tall": (y / 1.33 + 1) / 2, "fall": np.zeros(n), "speed": np.zeros(n), "down": np.zeros(n), "slap": np.zeros(n),
            "phase": cube.rng.random(n) * 6.28, "wide": np.where(np.arange(n) % 5 == 0, .30, .20), "turn": 0.0, "wob": 0.0,
            "spot": 0.0, "from": 0.0, "to": 0.0, "step": 0, "gust": 9.0, "wait": [], "beat": 0}


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    h, sc = s["hero"], s["score"].follow(f, s["hero"])
    ear, span = sc.ear, sc.span
    beats = dt / span
    if f.discontinuity:
        s["fall"][:] = s["speed"][:] = s["down"][:] = s["slap"][:] = 0
        s["wait"].clear()
    alive, storm, drive = min(1.0, 3 * f.energy), sc.storm, sc.drive
    phase = min(1.0, max(0.0, float(f.audio.beat)))
    x, y, who = s["x"], s["y"], s["who"]

    def add(v, colour, much):
        if much > 0.004:
            v = np.asarray(v, np.float32)
            for k in range(3):
                if colour[k] > 0.01:
                    rgb[:, k] += v * float(much * colour[k])

    # Who gets pushed over
    if sc.drop:
        s["wait"] = [[i * 0.25, w] for i, w in enumerate((0, 1, 2, 3, 4, 5, 12, 6, 11, 7, 10, 8, 9))]
        s["beat"] = 0
    elif ear.beat and drive > 0.4:
        s["beat"] += 1
        if sc.since > 6:
            group = SLAPS[s["beat"] % 8]
            s["wait"] += [[0.0, w] for w in (group if storm > 0.4 else group[1:2] + group[:1] * (s["beat"] % 2))]
    for one in s["wait"]:
        one[0] -= beats
        if one[0] <= 0:
            s["speed"][one[1]] = max(s["speed"][one[1]], 2.0)
    s["wait"] = [one for one in s["wait"] if one[0] > 0]
    falling = s["speed"] > 0
    s["speed"][falling] += 14 * beats
    s["fall"][falling] += s["speed"][falling] * beats
    landed = falling & (s["fall"] >= 1)
    s["slap"] *= np.exp(-beats / 0.4)
    s["slap"][landed] = 1.0
    s["down"][landed] = 0.0
    s["speed"][landed] = 0.0
    s["down"] += beats
    flat = ~falling & (s["fall"] >= 1)
    up = flat & (s["down"] > (5.0 if sc.since < 8 else 1.6))         # somebody props it up again
    s["fall"][up] = 0.99
    rising = (s["speed"] == 0) & (s["fall"] < 1)
    s["fall"][rising] = np.maximum(0, s["fall"][rising] - 1.6 * beats)

    # Cardboard: how wide each one looks as the bass turns it, how tall as it falls
    s["turn"] += beats * (0.25 + 1.6 * h.level * drive)
    s["wob"] += ((0.25 + 1.1 * h.level) * alive - s["wob"]) * (1 - np.exp(-dt / 0.05))
    look = np.abs(np.cos(s["phase"] * 0.25 + s["wob"] * np.sin(s["turn"] + s["phase"])))
    wide = np.maximum(0.035, s["wide"] * look)
    height = np.cos(np.minimum(1, s["fall"]) * np.pi / 2)
    standing = (s["off"] < wide[who]) & (s["tall"] <= height[who] + 0.02)
    lying = (s["fall"][who] > 0.96) & s["low"] & (s["off"] < 0.33)
    given = np.zeros(len(STAND))                                       # who has stopped posing
    if sc.drops >= 2 and storm > 0.2:
        given[[2, 9, 0, 4, 6, 12, 1, 8, 3, 10, 7, 5, 11][:3 * (1 + sc.scene)]] = 1
    mine = given[who]
    dim = np.where(s["front"], 1.0, 0.62)
    glasses = s["post"] & (np.abs(y - 0.72) < 0.13)
    face = (y > 0.5)
    show = standing * dim * ~glasses
    much = alive * (0.50 + 0.45 * max(storm, 0.6 * drive))
    add(show * face * (1 - mine), c["bone"], much * 0.8)
    add(show * ~face * (1 - mine), c["card"], much)
    add(show * mine, c["lemon"], much * (0.7 + 0.3 * ear.thump))
    add(lying * dim, c["brown"], alive * 0.75)
    add((s["low"] | s["top"]) * (s["off"] < 0.36) * s["slap"][who] * dim, c["bone"], alive * 1.0)
    add(s["post"] * s["slap"][who] * (s["tall"] < 0.5 * s["slap"][who]), c["brown"], alive * 0.9)

    # A gust comes in under the door, along the floor from the back, and out up the front
    if ear.snap and s["gust"] > 0.9 and drive > 0.3:
        s["gust"] = 0.0
    s["gust"] += beats
    g = s["gust"]
    if g < 1.3:
        head = -1.4 + 4.2 * g / 0.8
        run = np.where(s["low"], s["z"], np.where(s["front"] & s["post"], 1.0 + (y + 1.0), 99))
        tail = head - run
        streak = (tail > 0) * (tail < 0.9) * (1 - tail / 0.9)
        add(streak * ~(s["front"] & s["low"]), c["gust"], alive * drive * 0.9)
    rgb *= sc.light

    # The first bars of a drop: it leaps the whole height of the frame, one side and then the other
    if sc.since < 16:
        leap = np.sin(np.pi * min(1.0, phase * 1.15)) ** 0.5
        way = 1 if ear.beats % 2 else -1
        tall = s["front"] & s["post"] & (s["tall"] < np.where(x * way > 0, 0.25 + 0.8 * leap, 0.25))
        beam = s["front"] & s["rail"] & (x * way > 0.12)
        rgb[tall | beam] *= 0.1
        add(tall, c["lemon"], alive)
        add(beam, c["lemon"], alive * 0.8)
        add(s["low"] & ~s["front"], c["brown"], alive * 0.8 * (1 - 0.6 * phase))

    # The one who dances: two feet on the floor, a head up top that's always late, all of it on the front
    if ear.beat:
        s["step"] += 1
        big = 1.0 if storm > 0.4 else 0.5
        path = (0.0, 0.5, 1.0, 0.45, -0.1, -0.55, -1.0, -0.5)
        s["from"], s["to"] = s["to"], path[s["step"] % 8] * (0.55 + 0.35 * big)
    go = min(1.0, phase * 2.6)
    s["spot"] = s["from"] + (s["to"] - s["from"]) * go * go * (3 - 2 * go)
    hop = np.sin(np.pi * go)
    size = 0.17 + 0.10 * storm + 0.05 * ear.thump
    foot = 0.27 + 0.12 * storm
    left, right = s["spot"] - foot, s["spot"] + foot
    odd = s["step"] % 2
    lift = np.array([hop if odd else 0, 0 if odd else hop])
    feet = (np.abs(x - left) < size * (1 - 0.6 * lift[0])) | (np.abs(x - right) < size * (1 - 0.6 * lift[1]))
    head = np.abs(x - (s["spot"] + 0.35 * (s["from"] - s["to"]) * (1 - go) + 0.18 * np.sin(np.pi * 2 * phase))) < size * 1.15
    # At the ends of the floor it kicks a leg up the post
    side = s["spot"] / 0.9
    leg = s["post"] & (x * side > 0) & (s["tall"] < abs(side) ** 3 * (0.35 + 0.6 * storm) * (0.5 + 0.5 * hop))
    body = s["front"] & ((s["low"] & feet) | (s["top"] & head) | leg)
    clear = s["front"] & s["rail"] & (np.abs(x - s["spot"]) < foot + size + 0.12)
    rgb[clear | body] *= 0.12
    add(body, c["lemon"], max(0.25, alive) * sc.hero_light * (0.85 + 0.25 * ear.thump))
    if storm > 0.3:                                                    # and the floor it has won lights up behind it
        trail = s["front"] & s["low"] & (np.abs(x) < 1.35) & ((x - s["spot"]) * (s["from"] - s["to"]) > 0) & ~feet
        add(trail, c["lemon"], alive * storm * 0.28 * (1 - phase))
