"""A bare-knuckle ring. The frame is the ring: ropes on three levels, a red bruiser on one post
and a blue one on the post across from him, bobbing on the beat. The growling bass throws the
punches: left, right, an arm shoots along an edge with a bone-white fist on the end, lands on
the empty corner between them and snaps back.

Intro: one lamp swinging over a dark ring, then the ropes go up and the two men walk in to
shadow box with short arms. Breakdown: they slump on their stools under the lamp while a
referee's count of ten climbs the post, then stand and square off. The drop is the bell, a brass shell bursting out of the
corner they fight over. Then the rounds: jabs, long hooks round a corner, uppercuts, and against the ropes.
Second drop: the ring itself has been knocked loose. Its three rope levels tip over and roll
while two huge fists, solid blocks, take turns with the arms, driven through the frame from either side.
"""
import numpy as np
from cube_dance.program import Pad
from cube_dance.songkit import Hero, Place, Score, box, cone, inside, skin, turned

API = 1
SONG = {"title": "Calyx & Teebee - Ruffian", "artist": "", "bpm": 172, "seconds": 252}
SWATCHES = {"red": "#ff1206", "blue": "#0a3cff", "bone": "#ffe6c4", "brass": "#ff9a14", "lamp": "#ffc978"}
PADS = {"bell": Pad("fire", "brass"), "loose": Pad("hold", "bone")}
RING = (0, 1, 5, 4)  # the bottom corners in walking order, the top ones are +2


def setup(cube):
    at = Place(cube)
    arms = {}  # (post, way, top): the lights along two sides of the ring, 0 to 2 edges away
    for k in range(4):
        for way in (1, -1):
            for top in (0, 2):
                a, b, c = (RING[(k + way * j) % 4] + top for j in range(3))
                (i, p), (j, q) = cube.route(a, b), cube.route(b, c)
                arms[k, way, top] = np.concatenate((i, j)), np.concatenate((p, q + 1))
    posts = [cube.route(c, c + 2) for c in RING]  # lights and height 0 to 1
    rails = np.flatnonzero(np.abs(at.y) > 0.84)
    along = np.where(np.abs(at.x) > np.abs(at.z), at.z, at.x)
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": at, "arms": arms, "posts": posts,
            "rails": rails, "along": along, "xyz": np.asarray(cube.xyz, np.float32),
            "corner": np.asarray(cube.corner_xyz), "punches": [], "hits": [], "turn": 0, "step": 0,
            "gap": 9.0, "bell": 99.0, "bell_at": 3, "bob": np.array([0.5, 0.5]), "swing": 0.0, "pluck": 0.0,
            "side": 1, "roll": 0.0, "blocks": [9.0, 9.0], "count": 0.0, "home": 0, "warm": 0.0, "lull": 0.0, "bouts": 0, "near": [1, 1]}


def throw(s, kind, top, reach):
    """The other man's turn. Each blow goes the other way from his last."""
    s["turn"] ^= 1
    s["step"] += 1
    way = 1 if (s["step"] // 2) % 2 else -1
    s["punches"].append([s["turn"], kind, (s["home"] + 2 * s["turn"]) % 4, way, top, reach, 0.0, False])
    del s["punches"][:-4]
    s["gap"] = 0.0


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    men = (c["red"], c["blue"])
    if f.discontinuity:
        st["punches"].clear(), st["hits"].clear()
        st.update(bell=99.0, pluck=0.0, count=0.0, warm=0.0, lull=0.0, bouts=0, blocks=[9.0, 9.0])
    alive = min(1.0, 4 * f.energy)
    fight = s.storm > 0.6
    # Only a real rest between rounds makes the next drop a new bout
    st["lull"] = max(st["lull"], s.calm)
    if s.drop:
        st["bouts"] += st["lull"] > 16
        st["lull"] = 0.0
    loose = fight and st["bouts"] >= 2 or f.pad["loose"].held
    # Down on the stool for a count or two, then they stand up again and square off
    down = s.drops and not fight
    rest = float(np.clip((s.calm - 3) / 4, 0, 1) * np.clip((72 - s.calm) / 4, 0, 1)) if down else 0.0
    st["warm"] += beats * (f.energy > 0.08)
    round_ = s.scene % 4 if fight else 0
    act = int(st["warm"] // 20) if not s.drops else 9
    if fight:
        st["home"] = s.scene % 4  # they circle: a new pair of posts every eight bars
    st["swing"] += beats
    st["gap"] += beats
    st["bell"] += beats
    st["pluck"] = 1.0 if ear.snap else st["pluck"] * np.exp(-beats / 0.6)

    if s.drop or f.pad["bell"].pressed:
        st["bell"], st["bell_at"] = 0.0, RING[(st["home"] + 1) % 4] + 2
        st["punches"].clear()
        for _ in range(2):  # both at once, meeting in the same corner
            throw(st, "jab", 2, 1.0)
        a, b = st["punches"][-2:]
        a[3], b[3] = 1, -1

    # --- the ropes: three levels, twisted like rope, humming when somebody hits them
    ropes = min(3, max(0, act)) if not fight else 3
    r = st["rails"]
    if not loose:
        twist = np.sin(38 * st["along"][r] + 9 * at.y[r] + 0.8 * st["swing"]) > 0.35
        hum = np.abs(np.sin(np.pi * (3 if round_ == 3 else 2) * st["along"][r])) < 0.22 + 0.5 * st["pluck"]
        low, high = at.y[r] < 0, at.y[r] > 0
        up = low * (ropes > 0) + high * (ropes > 2)
        glow = up * (0.10 * twist + (0.5 if round_ == 3 else 0.22) * hum * st["pluck"]) * (1 - 0.75 * rest)
        rgb[r] += (glow * alive)[:, None] * c["bone"]
        if ropes > 1:
            knot = inside(np.abs(st["xyz"][:, 1]) - 0.05) * at.post
            rgb += (knot * 0.35 * alive * (1 - 0.7 * rest))[:, None] * c["bone"]
    else:
        # Knocked loose: the three levels tip and roll as one, and jolt on the snare
        st["roll"] += beats * (0.10 + 0.25 * st["pluck"])
        p = turned(st["xyz"], 0.6 * st["roll"], 0.62 * np.sin(st["roll"]), 0.55 * np.cos(0.7 * st["roll"]))
        for y in (-0.9, 0.0, 0.9):
            rgb += (inside(np.abs(p[:, 1] - y) - 0.085) * (0.16 + 0.34 * st["pluck"]) * alive)[:, None] * c["bone"]

    # --- the lamp over the ring, when nobody is fighting
    lamp = (1.0 if act < 2 else 0.4 + 0.6 * rest) * (not fight) * alive
    if lamp > 0.02:
        lean = 0.42 * np.sin(np.pi * st["swing"] / 8)
        p = turned(st["xyz"], 0.5 + 0.02 * st["swing"], 0.0, np.pi + lean, (0, 2.3, 0))
        d = cone(p, 0.36)
        rgb += (0.5 * lamp * inside(d) + 0.4 * lamp * skin(d, 0.09))[:, None] * c["lamp"]

    # --- the two men on their posts, bobbing and weaving, or slumped on a stool
    if ear.beat:
        st["side"] = -st["side"]
    for m in (0, 1):
        if act <= m + 1 and not fight:
            continue
        i, y = st["posts"][(st["home"] + 2 * m) % 4]
        goal = 0.5 + 0.17 * st["side"] * (1 - 2 * m) if rest < 0.5 else 0.2 + 0.03 * np.sin(np.pi * st["swing"] / 4 + m)
        st["bob"][m] += (goal - st["bob"][m]) * (1 - np.exp(-beats / 0.13))
        tall = 0.24 - 0.12 * rest
        body = np.abs(y - st["bob"][m]) < tall
        rgb[i] += (body * (0.75 if fight else 0.5) * alive * (1 - 0.35 * rest))[:, None] * men[m]

    # --- the count of ten, up the empty post, a mark every two beats
    if rest > 0.5:
        st["count"] = (st["count"] + beats / 2) % 12
        i, y = st["posts"][(st["home"] + 1) % 4]
        n = min(10, int(st["count"]) + 1)
        mark = np.floor(y * 10)
        on = (mark < n) & (y * 10 % 1 < 0.55)
        rgb[i] += (on * np.where(mark == n - 1, 0.9, 0.3) * rest * alive)[:, None] * c["bone"]
    else:
        st["count"] = 0.0
    rgb *= s.light

    # --- the hero: every bass note is a blow
    blow = h.note or fight and ear.snap and st["gap"] > 0.9
    if blow and st["gap"] > 0.42 and (fight or act > 2) and rest < 0.8 and st["bell"] > 0.8:
        kind = "up" if round_ == 2 and fight else "jab"
        reach = 1.0 if fight and round_ != 1 else 1.85 if fight else 0.5
        if loose and s.scene % 2 == 0:  # the great fists take over from the arms
            st["turn"] ^= 1
            st["near"][st["turn"]] *= -1
            st["blocks"][st["turn"]] = st["gap"] = 0.0
            st["pluck"] = 1.0
        else:
            throw(st, kind, 2 if h.pitch > 0.45 or st["step"] % 3 == 0 else 0, reach)
    force = s.hero_light * max(alive, 0.3)
    keep = []
    for q in st["punches"]:
        who, kind, post, way, top, reach, age, landed = q
        q[6] = age = age + beats
        out = min(1.0, age / 0.22) ** 0.7 if age < 0.5 else 1 - min(1.0, (age - 0.5) / 0.55) ** 1.5
        if age > 1.05:
            continue
        keep.append(q)
        if kind == "up":  # from the canvas, up the empty post
            i, p = st["posts"][(post + way) % 4]
            tip, fist, end = out, 0.2, RING[(post + way) % 4] + 2
        else:
            i, p = st["arms"][post, way, top]
            tip, fist, end = reach * out, 0.2, RING[(post + way * (2 if reach > 1.5 else 1)) % 4] + top
        arm = (p < tip - fist) & (p > max(0.0, tip - 1.1))
        glove = (p <= tip + 0.03) & (p >= tip - fist) & (tip > 0.05)
        rgb[i] *= (1 - 0.9 * glove)[:, None]
        rgb[i] += ((0.6 if fight else 0.35) * force * arm)[:, None] * men[who]
        rgb[i] += (force * glove)[:, None] * c["bone"]
        if age > 0.22 and not landed:
            q[7] = True
            if reach > 0.9:
                st["hits"].append([end, who, 0.0])
                st["pluck"] = 1.0
    st["punches"] = keep

    # The blow lands: a hard shell leaves the corner in his colour
    for q in st["hits"]:
        q[2] += beats
        d = np.abs(at.gaps[:, q[0]] - 0.10 - 0.42 * q[2])
        rgb += ((d < 0.07) * max(0.0, 1 - q[2]) * 0.9 * force)[:, None] * men[q[1]]
    st["hits"] = [q for q in st["hits"] if q[2] < 1][-3:]

    # The two great fists, driven in from either side and dragged back out
    if loose:
        for m in (0, 1):
            st["blocks"][m] = age = st["blocks"][m] + beats
            if age < 1.6:
                push = min(1.0, age / 0.25) if age < 0.6 else 1 - (age - 0.6)
                side = -1 if m == 0 else 1
                p = st["xyz"] - np.array([side * (2.3 - 1.35 * push), -0.65 * side, 0.65 * st["near"][m]], np.float32)
                block = inside(box(p, 0.95, 0.72, 0.75))
                knuckles = block * (-side * p[:, 0] > 0.6)
                rgb *= (1 - block)[:, None]
                rgb += (block * (1 - knuckles) * 0.8 * force)[:, None] * men[m]
                rgb += (knuckles * force)[:, None] * c["bone"]

    # The bell: three brass shells, one behind the other, ringing across the cube
    if st["bell"] < 9:
        far = at.gaps[:, st["bell_at"]]
        for k, strength in enumerate((1.0, 0.7, 0.45)):
            d = far - 0.36 * (st["bell"] - 1.5 * k)
            if st["bell"] > 1.5 * k:
                rgb += ((np.abs(d) < 0.085) * strength * (1 - st["bell"] / 9))[:, None] * c["brass"]
    np.clip(rgb, 0, 1, out=rgb)
