"""The sign outside the all-night place. One fat curved arrow of clear bulbs swoops off the roof, down the left post and along
the floor to a big blunt head in the bottom right corner, firing in pushy little gulps, this way, this way. A few of its
bulbs are dead and a few can't decide. When the tune gets going a thin tube of hot pink buzzes on along its edge.

At the drop it comes off its brackets. The arrow is straight now, and it stabs the four corners of the front one after another,
a beat each, the shaft shooting down an edge and the head slamming into the corner, and the snare throws a second
one at the corner opposite. Every fourth bar it curls up and swoops the old way again, at twice the speed. The second time
the stabs come at you from the back of the cube too.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Come On", "artist": "Maduk/Nymfo", "bpm": 174.0, "seconds": 292}
SWATCHES = {"bulb": "#ffcf88", "hot": "#fff0d0", "pink": "#ff0f86"}
# Each stab: which corner of the front, and the edge it comes along (0 a rail, 1 a post)
STABS = [(-1, 1, 1), (1, -1, 0), (1, 1, 0), (-1, -1, 1), (1, 1, 1), (-1, -1, 0), (-1, 1, 0), (1, -1, 1)]


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front, back, plain = z > 0.74, z < -0.74, ~at.corner
    post, rail = at.post & plain, ~at.post & plain & (np.abs(z) > 0.74)
    deep = plain & ~at.post & (np.abs(z) <= 0.74)
    far = np.full(cube.n, 99.0)
    # The curl: from the back of the roof down its right side, over to the left, down, and along the floor
    way = np.where(deep & (x > 0.70) & (y > 0.70), z - 1.0, far)
    way = np.where(front & (y > 0.70), 0.75 - x, way)
    way = np.where(front & (x < -0.70) & (np.abs(y) <= 0.70), 1.75 + (1 - y), way)
    way = np.where(front & (y < -0.70) & (x < 0.52), 3.75 + (1 + x), way)
    way = np.where((way < 90) & plain, way + 2.0, far)    # no corners: the head is the only box
    shafts, heads = [], []
    for a, b, upright in STABS:
        if upright:
            t = np.where(post & (x * a > 0), (1 + y * b) / 2, far)
        else:
            t = np.where(rail & (y * b > 0), (1 + x * a) / 2, far)
        box = at.corner & (x * a > 0) & (y * b > 0)
        barb = (post if not upright else rail) & (x * a > 0) & (y * b > 0) & (np.minimum(np.abs(x), np.abs(y)) > 0.42)
        barb = barb | deep & (x * a > 0) & (y * b > 0) & (z > 0.35)
        shafts.append(t.astype(np.float32))
        heads.append((box * (z > 0) + barb * 0.85 * (z > -0.3)).astype(np.float32))
    line = np.where(at.post, y, np.where(deep, z, x))
    cell = np.floor((line + 1) * 5.0).astype(int)
    chance = cube.rng.random(991)[(cell * 57 + at.edge * 211) % 991]
    square = np.maximum(np.abs(x), np.abs(y))
    return {
        "hero": Hero("stab", 280, 1800), "score": Score(fade=False), "at": at, "way": way.astype(np.float32), "shafts": shafts, "heads": heads,
        "lamp": (((line + 1) * 5.0) % 1.0 < 0.80).astype(np.float32), "chance": chance.astype(np.float32),
        "tube": front & plain & (square > 0.9) & (z > 0.97), "front": front, "back": back, "tip": heads[1] * front, "deep": deep,
        "gulps": [], "stabs": [], "clock": 0.0, "count": 0, "level": 0.0, "big": 0.0, "wild": False, "heavy": False, "most": 1e-4,
        "age": 999.0, "light": 0.0, "turns": 0, "shout": 0.0, "flick": 1.0, "double": False,
    }


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    if f.discontinuity:
        st.update(wild=False, heavy=False, most=1e-4, age=999.0, light=0.0, turns=0, big=0.0)
        st["gulps"].clear(), st["stabs"].clear()
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    st["age"] += beats
    st["shout"] = 1.0 if h.note else st["shout"] * np.exp(-beats / 0.6)
    if ear.beat:
        st["count"] += 1
        st["flick"] = float(rng.random())

    # The deck calls the drop a verse, so listen for the low end: full weight on two beats running
    loud = ear._loud
    st["most"] = max(loud, st["most"] * np.exp(-f.dt / 300), 1e-4)
    power = loud / st["most"]
    high = loud > 0.29 or st["turns"] and power > 0.62
    start = False
    if ear.beat:
        start, st["heavy"] = st["heavy"] and high, False
    elif high:
        st["heavy"] = True
    st["light"] = 0.0 if power > 0.4 else st["light"] + beats
    if start and not st["wild"]:
        st.update(wild=True, age=0.0, turns=st["turns"] + 1, count=0)
        st["gulps"].clear()
    elif st["wild"] and st["light"] > 3.5 and st["age"] > 16:
        st["wild"] = False
        st["stabs"].clear()
    wild = st["wild"]
    song = f.track if f.track and f.track.phrase else None
    kind = song.phrase.kind if song else ""
    on = kind == "chorus" if song else s.drive > 0.7 and st["clock"] > 64
    st["level"] += (float(on) - st["level"]) * (1 - np.exp(-beats / (0.1 if on else 1.5)))
    # A chorus with a verse after it is the last of the build. It holds its breath for the final beat and a half
    last = song and not wild and on and song.next_phrase and song.next_phrase.kind == "verse" and song.next_phrase_in is not None
    togo = song.next_phrase_in / s.span if last else 99.0

    dead = st["chance"] < 0.10
    loose = (st["chance"] < 0.24) & (np.abs(st["chance"] * 7 % 1.0 - st["flick"]) < 0.45)
    lamp = st["lamp"] * ~(dead | loose)
    curl = not wild or st["count"] % 16 >= 13

    # --- the sign ----------------------------------------------------------------------------------------------------------------
    if curl:
        level = 1.0 if wild else st["level"]
        if wild and len(st["gulps"]) == 0 or ear.beat and (level > 0.5 or st["count"] % 2 == 0):
            st["gulps"] = st["gulps"][-3:] + [0.0]
        speed = 4.4 if wild else 2.6
        st["gulps"] = [q + beats * speed for q in st["gulps"] if q < 11]
        way = st["way"]
        fire = np.zeros(f.cube.n, np.float32)
        swell = 0.0
        for q in st["gulps"]:
            behind = q - way
            fire = np.maximum(fire, (behind > 0) * np.clip(1.25 - behind / 1.1, 0, 1))
            swell = max(swell, float(np.clip(1.4 - abs(q - 8.0) / 1.3, 0, 1)))
        idle = 0.17 + 0.15 * level + 0.10 * st["shout"]
        body = (way < 11) * lamp * (1 - st["tube"] * level)
        rgb += c["bulb"] * (body * np.maximum(fire * (0.65 + 0.35 * level), idle) * alive)[:, None]
        rgb += c["hot"] * (st["tip"] * (0.22 + 0.10 * level + 0.75 * swell) * alive)[:, None]
        buzz = 0.62 + 0.10 * np.sin(st["clock"] * 40) + 0.25 * st["shout"]
        rgb += c["pink"] * (st["tube"] * (way < 11) * level * buzz * alive)[:, None]
    else:
        st["gulps"].clear()

    # --- off its brackets ------------------------------------------------------------------------------------------------------------
    if wild:
        if ear.beat and not curl or st["age"] == 0:
            k = st["count"] % 4 + 4 * (st["count"] // 16 % 2)
            st["stabs"] = st["stabs"][-4:] + [[k, 0.0]]
            st["double"] = False
        if ear.snap and not curl and st["stabs"] and not st["double"]:
            st["double"] = True
            k = st["stabs"][-1][0]
            st["stabs"] = st["stabs"][-4:] + [[k ^ 1, 0.0]]    # its neighbour in the list is the corner opposite
        for stab in st["stabs"]:
            stab[1] += beats
        st["stabs"] = [v for v in st["stabs"] if v[1] < 2.2]
        depth = np.where(st["front"], 1.0, np.where(st["back"], 0.45, 0.7)).astype(np.float32)
        for k, q in st["stabs"]:
            t, head = st["shafts"][k], st["heads"][k]
            point = q / 0.30
            shaft = (t < point) * (t > (q - 1.3) * 1.1)
            glow = np.exp(-max(0.0, q - 0.9) / 0.9)
            light = shaft * lamp * ~st["tube"] * depth * glow
            np.maximum(rgb, c["bulb"] * light[:, None], out=rgb)
            np.maximum(rgb, c["pink"] * (shaft * st["tube"] * glow)[:, None], out=rgb)
            if point > 0.85:
                hit = np.exp(-max(0.0, q - 0.7) / 0.45)
                np.maximum(rgb, c["hot"] * (head * depth * hit)[:, None], out=rgb)
            if st["turns"] > 1 and q < 0.8:    # and down the side at you
                a, b, _ = STABS[k]
                come = (1 + g.z) / 2
                ray = st["deep"] * (g.x * a > 0) * (g.y * b > 0) * (come < point) * (1 - q)
                np.maximum(rgb, c["bulb"] * (ray * lamp)[:, None], out=rgb)
    if togo < 1.5:
        rgb *= 0.04
