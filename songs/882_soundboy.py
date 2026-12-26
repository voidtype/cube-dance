"""A sound clash with a thunder god. One squat green idol sits in a bottom corner, stubby limbs and a slit
of a mouth, and every bass note is a shout: a thick bar that climbs the post and bends round the corner on
to the roof. In the quiet its rival is only a pair of embers in the far top corner. At the drop the rival
wakes in burnt orange and shouts back, the two bars meet halfway and burst into splinters of both colours.
Then they trade blows, one side shoving the other's bar home, and at the end shout down all three ways round
the cube at once. Each new round the two move to other corners, and in the second clash they swap ends."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Soundboy", "artist": "Emperor", "bpm": 174, "seconds": 275}
SWATCHES = {"idol": "#0cff2e", "rival": "#ff4a00", "eye": "#f4ff60", "hot": "#fff0b0", "moss": "#04571a", "coal": "#651400"}
WAYS = ((2, 4, 1), (4, 1, 2), (1, 2, 4))  # three ways to the far corner that never share an edge


def setup(cube):
    ways, limbs = {}, {}
    for g in range(8):
        for w, order in enumerate(WAYS):
            legs, at = [], g
            for i, axis in enumerate(order):
                idx, along = cube.route(at, at ^ axis)
                legs.append((idx, along + i))
                at ^= axis
            ways[g, w] = legs
        limbs[g] = [cube.route(g, g ^ a) for a in (1, 2, 4)]
    cell = np.zeros(cube.n)
    bits = cube.rng.random(cube.n)
    for part in cube.runs:  # splinters about a hand long
        n = part.stop - part.start
        cell[part] = bits[part.start + np.arange(n) // 9 * 9]
    return {"hero": Hero("bass", 50, 330), "score": Score(), "at": Place(cube), "ways": ways, "limbs": limbs,
            "xyz": cube.xyz.astype(np.float32), "cell": cell, "corner": np.asarray(cube.corner_xyz),
            "shouts": [], "wait": 0.0, "count": 0, "home": 5, "roar": [0.0, 0.0], "hurt": [0.0, 0.0], "rival": 0.0,
            "scene": -1, "clock": 0.0}


def block(u, low, high, edge=0.008):
    return np.clip((u - low) / edge, 0, 1) * np.clip((high - u) / edge, 0, 1)


def point(corner, home, way, u):
    """Where on the cube the bars meet."""
    at = home
    for axis in WAYS[way]:
        if u <= 1:
            return corner[at] + (corner[at ^ axis] - corner[at]) * u
        at, u = at ^ axis, u - 1
    return corner[at]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["shouts"] = []
    st["clock"] += beats
    clash = s.since < 900 and s.storm > 0.45
    part = s.scene if clash else s.opened // 64
    key = (clash, part, s.drops)
    if key != st["scene"]:
        st["scene"] = key
        if clash or part:
            order = (5, 4, 0, 1) if not clash else (4, 1, 5, 0) if s.drops % 2 else (6, 3, 7, 2)  # the second time green has the roof
            st["home"] = order[part % 4]
    if s.drop:
        st.update(shouts=[], wait=0.0, count=0)
    kind = part % 3 if clash else -1
    home, far = st["home"], 7 - st["home"]
    st["wait"] -= beats
    awake = min(1.0, 0.3 + 1.8 * f.energy)
    for k in (0, 1):
        st["roar"][k] *= np.exp(-beats / 0.4)
        st["hurt"][k] *= np.exp(-beats / 0.5)

    # --- a note is a shout --------------------------------------------------------------------
    if (h.note or s.drop or clash and ear.snap) and st["wait"] <= 0 and f.energy > 0.05:
        st["wait"] = 0.95 if s.drive > 0.5 else 1.9
        st["count"] += 1
        n = st["count"]
        if not clash:
            who, meet, ways = 0, 9.0, (0,) if part < 2 else ((0,), (2,))[n % 2]
        elif s.drop:
            who, meet, ways = 2, 1.5, (0, 1, 2)
        elif kind == 1:  # blow for blow: the bar gets nearly all the way to the other one
            who, meet, ways = (n // 2) % 2, 2.62, (n % 3,)
        else:
            shove = (0.0, 0.35, -0.35, 0.0)[n // 4 % 4]
            who, meet, ways = 2, 1.5 + shove, ((n % 3,) if kind == 0 else (n % 3, (n + 1) % 3))
        st["shouts"] = st["shouts"][-3:] + [[0.0, who, meet, ways, home, 0.55 + 0.40 * h.pitch, False]]
        for k in (0, 1):
            if who in (k, 2):
                st["roar"][k] = 1.0

    speed = 3.0 if clash else 1.5 if s.drive > 0.5 else 0.7  # edges a beat
    for shot in st["shouts"]:
        shot[0] += beats
        age, who, meet, ways, start, size, hit = shot
        for k in (0, 1):
            if who not in (k, 2):
                continue
            stop = meet if (who != 2 or k == 0) else 3 - meet
            head = age * speed * (stop / 1.5 if who == 2 else 1.0)  # both arrive together
            tail = head - size
            if tail > min(stop, 3):
                continue
            tone = c["idol"] if k == 0 else c["rival"]
            for w in ways:
                for idx, u in st["ways"][start, w]:
                    u = u if k == 0 else 3 - u
                    if tail > u.max() or head < u.min():
                        continue
                    body = block(u, max(tail, 0.12), min(head, stop))
                    lip = block(u, max(head - 0.07, 0.12), min(head, stop))
                    fade = 1.0 if clash else np.clip(2.3 - u, 0, 1)
                    rgb[idx] += tone * (1.25 * body * fade * awake)[:, None]
                    rgb[idx] += c["hot"] * (0.9 * lip * fade * awake)[:, None]
        if clash and age * speed >= (1.5 if who == 2 else meet):
            gone = age - (1.5 if who == 2 else meet) / speed
            if not hit:
                shot[6] = True
                if who != 2:
                    st["hurt"][1 - who] = 1.0
            if gone < 2.0:  # it bursts: splinters fly out from where they met and drop
                for w in ways:
                    at = point(st["corner"], start, w, meet if who != 1 else 3 - meet)
                    p = st["xyz"] - at.astype(np.float32)
                    p[:, 1] += 0.55 * gone * gone
                    r = np.sqrt((p * p).sum(axis=1))
                    reach = 1.55 * (1 - np.exp(-2.2 * gone)) + 0.12
                    thick = 0.16 + 0.30 * gone
                    shell = np.abs(r - reach) < thick
                    bits = shell * (st["cell"] > 0.28 + 0.22 * gone) * np.exp(-gone / 1.0)
                    green = (st["cell"] * 97 % 1.0) > 0.5
                    rgb += (c["idol"] * green[:, None] + c["rival"] * ~green[:, None]) * (1.1 * bits)[:, None]
                    core = (r < 0.34 * np.exp(-gone / 0.35)) * np.exp(-gone / 0.4)
                    rgb += c["hot"] * (1.2 * core)[:, None]
    st["shouts"] = [a for a in st["shouts"] if a[0] < 5]

    # --- the two idols ----------------------------------------------------------------------------
    near_drop = 1.0 if s.togo < 32 else 0.0
    goal = 1.0 if clash else 0.0
    st["rival"] += (goal - st["rival"]) * (1 - np.exp(-beats / (0.15 if goal else 4.0)))
    for k, (corner, tone, dark, up) in enumerate(((home, c["idol"], c["moss"], 1.0), (far, c["rival"], c["coal"], st["rival"]))):
        roar, hurt = st["roar"][k], st["hurt"][k]
        squat = 0.34 + 0.07 * ear.thump * s.drive + 0.09 * roar - 0.12 * hurt
        slit = 0.018 + 0.055 * roar  # the mouth opens as it shouts
        shake = 0.02 * hurt * np.sin(st["clock"] * TAU * 2)
        breathe = 0.80 + 0.20 * np.sin(st["clock"] * TAU / 8)
        for idx, u in st["limbs"][corner]:
            u = u - shake
            body = block(u, -0.2, squat)
            mouth = block(u, 0.19 - slit, 0.19 + slit)
            brow = block(u, squat - 0.045, squat)
            if up > 0.03:
                glow = (0.70 + 0.65 * roar) * breathe * awake * up
                rgb[idx] = rgb[idx] * (1 - body * up)[:, None]
                rgb[idx] += (dark * 0.5 + tone * 0.6) * (body * (1 - mouth) * glow)[:, None]
                rgb[idx] += c["eye"] * (brow * (0.35 + 0.8 * roar) * awake * up)[:, None]
            if k and up < 0.5 and (near_drop or s.calm > 4 or s.opened > 64):  # embers, listening
                blink = (st["clock"] % 7.0) > 0.4
                rgb[idx] += c["rival"] * (0.75 * block(u, 0.16, 0.22) * blink * awake)[:, None]
    rgb *= s.light if s.light < s.hero_light else s.hero_light
