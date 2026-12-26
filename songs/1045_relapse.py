"""A coin in a charity funnel. One hot red coin rolls round the rim at the top of the cube, falls into orbit and
circles lower, tighter and faster towards a black-violet throat that opens on the floor with the bass, then claws
its way back up. In the breakdown it hangs on one post, hauling itself up and slipping back. The drop is the
relapse: it goes down the hole and the bass spits it out up all four posts, splashing round the rim. After that each
bass note spits one more coin up the next post, a coin spins flat on its edge right through the cube, and two coins race."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Addicted To Bass (Dom Dolla Relapse [Extended]) (Dom Dolla Relapse (Extended)",
        "artist": "Puretone, Dom Dolla", "bpm": 134, "seconds": 300}
SWATCHES = {"coin": "#ff0a1e", "hot": "#ff4326", "throat": "#4a08e0", "groove": "#2a0a90"}
RIM, FLOOR = 0.89, -0.89


def paint(rgb, colour, light):
    """Add light only where there is some."""
    i = np.flatnonzero(light)
    rgb[i] += colour * light[i, None].astype(np.float32)


def setup(cube):
    g = Place(cube)
    y = np.asarray(g.y, np.float32)
    deep = np.square((1 - y) / 2)  # the walls of the funnel: lines crowd together lower down
    quarter = [np.flatnonzero((np.asarray(g.quarter) == q)) for q in range(4)]
    return {"hero": Hero("bass", 45, 260), "score": Score(), "y": y, "xyz": np.asarray(cube.xyz, np.float32),
            "around": np.asarray(g.around, np.float32), "arm": np.asarray(g.arm, np.float32), "deep": deep,
            "post": np.asarray(g.post), "quarter": quarter, "corner": np.asarray(g.corner),
            "theta": 0.0, "phase": 0.0, "flow": 0.0, "high": RIM, "spits": [], "turn": 0, "gap": 9.0,
            "tilt": 1.0, "way": 0.0, "open": 0.0, "haul": -0.6, "slip": 0.0}


def orbit(st, rgb, c, theta, high, tail, slope, power):
    """The coin at one angle and height, with the red streak it leaves on the wall behind it."""
    behind = (theta - st["around"]) % 1.0
    level = np.minimum(RIM, high + slope * behind)
    near = np.abs(st["y"] - level) < 0.15
    streak = near * np.square(np.clip(1 - behind / tail, 0, 1))
    paint(rgb, c["coin"], streak * (1.15 * power))
    ahead = np.minimum(behind, 1 - behind)
    paint(rgb, c["hot"], (near & (ahead < 0.032)) * (1.3 * power))


def fall(phase, beats):
    """Height and depth of the coin through one trip: round the rim, down, and back up in the last part."""
    p = phase / beats
    if p < 0.25:
        return RIM, 0.0
    if p < 0.8:
        d = ((p - 0.25) / 0.55) ** 1.5
    else:
        d = 1 - ((p - 0.8) / 0.2) ** 0.6
    return RIM + (FLOOR - RIM) * d, d


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = min(0.5, f.dt / s.span)
    y = st["y"]
    if f.discontinuity:
        st.update(spits=[], gap=9.0, phase=0.0)
    alive = min(1.0, 4 * f.energy)
    st["gap"] += beats
    storm = s.storm > 0.5 or s.since < 32
    order = (0, 1, 2, 3) if s.drops % 2 else (0, 2, 3, 1)
    scene = order[s.scene % 4] if storm and s.drops else -1
    calm = s.drive < 0.4 and not storm

    # The throat: violet on the floor, opening from the middle of each side with the bass
    want = h.level * (0.85 if not calm else 0.45)
    st["open"] += (want - st["open"]) * (1 - np.exp(-beats / (0.06 if want > st["open"] else 0.45)))
    mouth = (y < -0.74) & ~st["corner"] & (st["arm"] > 1 - 0.8 * st["open"])
    paint(rgb, c["throat"], mouth * ((0.25 + 0.5 * st["open"]) * alive))
    # Grooves running down the walls, closer together towards the hole
    st["flow"] += beats * (0.10 if calm else 0.25)
    groove = st["post"] & ((st["deep"] * 5 - st["flow"]) % 1.0 < 0.13)
    paint(rgb, c["groove"], groove * ((0.35 if scene < 0 else 0.6) * alive))
    rgb *= s.light

    coin = alive * s.hero_light * (0.75 + 0.35 * h.level)
    if s.drop:
        # Spat back out: up every post at once
        st["spits"] = [[0.0, q, 1.0] for q in range(4)]
        st["gap"], st["phase"] = 0.0, 0.0

    if s.togo < 8 and not storm:
        # Down the hole before a drop, faster and faster
        d = np.clip(1 - s.togo / 8, 0, 1)
        goal = RIM + (FLOOR - RIM) * d ** 1.3
        st["high"] += (goal - st["high"]) * (1 - np.exp(-beats / 0.4))
        st["theta"] = (st["theta"] + beats * (0.2 + 0.5 * d)) % 1.0
        orbit(st, rgb, c, st["theta"], st["high"], 0.35 + 0.25 * d, 0.5, coin)
    elif calm:
        # Clawing back up one post: each note hauls it higher, and in between it slips
        if h.note:
            st["slip"] = 0.34
        pull = min(st["slip"], beats * 0.9)
        st["slip"] -= pull
        st["haul"] += pull - beats * 0.055
        if st["haul"] > 0.97:       # over the edge, and it slides to the next post
            st["haul"], st["turn"] = -0.75, st["turn"] + 1
        st["haul"] = max(FLOOR, st["haul"])
        i = st["quarter"][st["turn"] % 4]
        up = y[i] - st["haul"]
        light = np.zeros(len(y), np.float32)
        light[i] = np.where(up > 0, 0, np.exp(up / 0.35)) * (st["arm"][i] < 1.0) * (np.abs(y[i]) < 2)
        light *= st["post"] | st["corner"]
        paint(rgb, c["coin"], light * coin)
        light[i] = np.abs(up) < 0.12
        light *= st["post"] | st["corner"]
        paint(rgb, c["hot"], light * (1.3 * coin))
        st["high"], st["phase"] = st["haul"], 0.0
    elif scene in (-1, 1, 3):
        trip = 32.0 if scene == -1 else 16.0
        st["phase"] = (st["phase"] + beats) % trip
        goal, d = fall(st["phase"], trip)
        st["high"] += (goal - st["high"]) * (1 - np.exp(-beats / 0.25))
        st["theta"] = (st["theta"] + beats * (0.125 + (0.36 if scene < 0 else 0.45) * d * d + 0.03 * h.level)) % 1.0
        long = 0.16 + 0.26 * min(1.0, 60 * d)      # below the rim the streak always reaches a post
        orbit(st, rgb, c, st["theta"], st["high"], long, 0.9 * d, coin)
        if scene >= 0:                            # in the storm there are two, one going down as the other comes up
            other = -st["high"] if scene == 3 else st["high"]
            orbit(st, rgb, c, (st["theta"] + 0.5) % 1.0, other, long, 0.9 * d, coin)
    elif scene == 2:
        # A coin spun on a table: a thin red disc through the whole cube, rolling flatter and quicker
        if h.note and st["phase"] >= 8 or st["phase"] > 12:
            st["phase"], st["tilt"] = 0.0, 1.0
        st["phase"] += beats
        st["tilt"] = max(0.0, 1 - st["phase"] / 9)
        lean = 0.12 + 0.75 * st["tilt"] ** 0.7
        st["way"] += beats * (0.7 + 1.5 * (1 - st["tilt"]))
        fallen = -1.12 * (1 - st["tilt"]) ** 1.6
        cy, sy = np.cos(st["way"]), np.sin(st["way"])
        p = st["xyz"]
        high = fallen + np.tan(lean) * (p[:, 0] * cy + p[:, 2] * sy)
        gap = np.abs(p[:, 1] - high) * np.cos(lean)
        paint(rgb, c["coin"], (gap < 0.17) * (1.1 * coin))
        paint(rgb, c["hot"], (gap < 0.05) * (0.9 * coin))
    if scene == 0:
        # The bass spits a coin up the next post each time it speaks
        late = st["gap"] > 2.6 and s.ear.beat and f.energy > 0.15
        if s.since > 3.5 and (late or h.note and st["gap"] > 0.8):
            st["gap"] = 0.0
            st["turn"] += 1 if st["turn"] // 8 % 2 == 0 else 3
            q = st["turn"] % 4
            st["spits"] = st["spits"][-4:] + [[0.0, q, 0.3], [0.0, (q + 2) % 4, 0.3]]
    for one in st["spits"]:
        one[0] += beats
        age, q, big = one
        i = st["quarter"][q]
        rise = FLOOR - 0.2 + 2.2 * min(1.0, age / 0.4)
        light = np.zeros(len(y), np.float32)
        below = rise - y[i]
        upright = st["post"][i] | st["corner"][i]
        light[i] = upright * (below > 0) * np.exp(-np.maximum(below, 0) / (0.5 + 0.7 * big)) * np.exp(-max(0.0, age - 0.4) / 0.45)
        # then it splashes along the rim, away from the post
        run = (age - 0.35) / (1.3 if big > 0.5 else 1.0)
        if run > 0:
            at = st["arm"][i]
            light[i] = np.maximum(light[i], (y[i] > 0.74) * (at < run * 1.1) * (at > run * 1.1 - 0.75) * np.clip(2.4 - 0.9 * age, 0, 1))
        paint(rgb, c["coin"], light * (1.25 * coin))
        paint(rgb, c["hot"], (light > 0.8) * (0.7 * coin))
    st["spits"] = [one for one in st["spits"] if one[0] < 2.7]
