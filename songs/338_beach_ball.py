"""One beach ball and a whole harbour pool that won't let it land. A red and white striped ball flies in a long arc
from post to post, turning as it goes, and at each post a clump of yellow hands shoots up out of the water to bat
it on. The singing lifts hands all round the pool, higher for high notes, and every hit sends a splash both ways
along the waterline. When the beat goes away the ball just floats round the pool and slowly rolls.

The drop throws in six more balls, in other stripes, on all four sides at once with water leaping up the posts.
Then they line up and follow each other over the pool like ducklings, then one giant ball as tall as a person is
passed from side to side. From the second drop they fly in opposite pairs that cross over in mid-air."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Happy People", "artist": "High Contrast", "bpm": 174, "seconds": 217}
SWATCHES = {"red": "#ff1408", "white": "#fff6e8", "hands": "#ffc800", "pool": "#00c8e0", "lime": "#3cff28",
            "orange": "#ff6a00", "deep": "#0038ff"}
KINDS = ("red", "deep", "orange", "lime", "red", "deep", "orange")
POST = np.array([0.5, 1.5, 2.5, 3.5], np.float32)


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    x, y, z = xyz.T
    at = Place(cube)
    big = np.maximum(np.abs(x), np.abs(z))
    side = np.where(np.abs(x) >= np.abs(z), np.where(x > 0, 0, 2), np.where(z > 0, 1, 3))
    slant = np.select([side == 0, side == 1, side == 2], [z, -x, -z], x) / big
    u = ((side + slant / 2) % 4).astype(np.float32)
    faces = []
    for out, along in ((x, z), (z, -x), (-x, -z), (-z, x)):
        idx = np.flatnonzero(out > 0.94)
        faces.append((idx, along[idx].astype(np.float32), y[idx].astype(np.float32)))
    # each strip is a finger of its own length
    fingers = (0.75 + 0.35 * at.lane).astype(np.float32)
    balls = [[int(i * 3 % 4), 1 if i % 2 else -1, i * 2 / 7 % 1.0] for i in range(7)]  # side, way, how far across
    return {"hero": Hero("voice", 330, 1300), "score": Score(), "at": at, "u": u, "faces": faces, "fingers": fingers,
            "xyz": xyz, "y": y, "post": at.post | at.corner, "which": np.floor(u).astype(int) % 4, "low": at.up < 0.15,
            "balls": balls, "hands": np.zeros(4), "tall": np.full(4, 0.3), "wave": [], "clock": 0.0, "turn": 0,
            "crowd": 0.0, "leap": 0.0, "was": 0}


def ramp(v):
    return np.clip(v, 0, 1)


def bat(st, post, tall):
    """Hands go up at this post, and the hit runs out along the water."""
    st["hands"][post], st["tall"][post] = 1.0, tall
    st["wave"] = st["wave"][-5:] + [[post, 0.0]]


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y, u, which = s.ear, st["y"], st["u"], st["which"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["wave"] = []
        st["hands"][:] = 0
    before = st["clock"]
    st["clock"] += beats
    if ear.beat:  # keep the landings on the beat
        st["clock"] += (round(st["clock"]) - st["clock"]) * 0.35
    now = st["clock"]
    step = max(0.0, now - before)
    raging = s.storm > 0.5 and s.drops > 0
    scene = s.scene % 3 if raging else -1
    pairs = s.drops >= 2
    alive = 0.35 + 0.65 * min(1.0, 3 * f.energy)
    floating = not raging and s.calm > 6
    if s.drop:
        st["leap"] = 1.0
        for i, ball in enumerate(st["balls"]):
            if pairs:  # two from opposite ends of each side, so they cross
                ball[:] = [i // 2, (1 if i % 2 else -1), 0.0]
            else:
                ball[:] = [i % 4, (1 if i % 2 else -1), 0.5 * (i // 4)]
    st["leap"] *= np.exp(-beats / 1.1)
    st["hands"] *= np.exp(-beats / 0.8)
    st["crowd"] += ((1.0 if raging else 0.0) - st["crowd"]) * (1 - np.exp(-beats / (0.15 if raging else 2)))

    # --- the pool: a broken line of water round the floor, and splashes along it
    line = np.sin(9 * u - 0.7 * now) + np.sin(5 * u + 0.45 * now)
    water = ramp((line - 0.55) * 6) * st["low"] * (0.35 + 0.25 * ear.rumble)
    for w in st["wave"]:
        w[1] += beats
        gap = np.abs((u - POST[w[0]] + 2) % 4 - 2)
        crest = ramp((0.13 - np.abs(gap - 0.75 * w[1])) * 30) * st["low"] * np.exp(-w[1] / 1.3)
        water = np.maximum(water, 1.2 * crest)
    st["wave"] = [w for w in st["wave"] if w[1] < 3]
    if st["leap"] > 0.02:
        jet = -1.33 + 2.5 * st["leap"] * st["fingers"]
        water = np.maximum(water, ramp((jet - y) * 20) * st["post"])
    rgb += (water * alive)[:, None] * c["pool"]

    # --- the hero: hands, up for every syllable
    if h.note:
        st["turn"] += 1
        post = (0, 2, 1, 3)[st["turn"] % 4]
        if st["hands"][post] < 0.6:
            st["hands"][post], st["tall"][post] = 1.0, 0.35 + 0.35 * float(ramp(h.pitch))
    reach = -1.33 + 2.4 * st["tall"][which] * np.sqrt(st["hands"][which]) * st["fingers"]
    arm = st["post"] * ramp((reach - y) * 25) * ramp((y - reach + 0.62) * 25)
    rgb *= s.light
    rgb *= 1 - arm[:, None]
    rgb += (arm * s.hero_light * (0.55 + 0.6 * st["hands"][which]))[:, None] * c["hands"]

    # --- the balls
    many = 7 if raging and scene != 2 else 1
    hop = 2.0 if raging else 4.0
    if scene == 2:
        # the giant, passed over the whole pool
        swing = np.sin(np.pi * now / 4)
        lift = np.abs(np.cos(np.pi * now / 4))
        turn = 0.5 * np.pi * (s.scene // 3 % 2)
        mid = np.array([1.25 * swing * np.cos(turn), -0.45 + 1.0 * lift, 1.25 * swing * np.sin(turn)], np.float32)
        q = st["xyz"] - mid
        d = np.sqrt(np.einsum("ij,ij->i", q, q))
        flat = q[:, 0] * np.cos(turn) + q[:, 2] * np.sin(turn)
        body = ramp((1.28 + 0.06 * ear.thump - d) * 25)
        k = np.flatnonzero(body > 0)
        body = body[k]
        wedge = np.floor((np.arctan2(q[k, 1], flat[k]) / 6.2832 - 0.12 * now) * 6).astype(int) % 2
        rgb[k] *= 1 - body[:, None]
        rgb[k] += (body * s.hero_light * 1.05)[:, None] * np.where(wedge[:, None] == 0, c["red"], c["white"] * 0.85)
        if int(now / 4) != st["was"]:
            st["was"] = int(now / 4)
            for post in range(4):
                bat(st, post, 0.75)
        return
    for i in range(many):
        ball = st["balls"][i]
        if scene == 1 and i:  # ducklings: each where the first one was a moment ago
            lead = st["balls"][0]
            behind = lead[2] - i * 0.42
            legs = int(np.floor(behind))
            side, way, over = (lead[0] + legs * lead[1]) % 4, lead[1], behind - legs
            ball[:] = [side, way, over]
        else:
            ball[2] += step / hop * (0.5 if floating else 1.0)
            if ball[2] >= 1:
                ball[2] %= 1.0
                post = (ball[0] + (0 if ball[1] > 0 else -1)) % 4  # side k runs from post k-1 to post k
                if not floating:
                    bat(st, post, 0.62)
                if scene == 0 and not pairs and f.cube.rng.random() < 0.3:
                    ball[1] = -ball[1]  # batted straight back
                else:
                    ball[0] = (ball[0] + ball[1]) % 4
        side, way, over = ball
        idx, p, q = st["faces"][side]
        across = way * (-1.15 + 2.3 * over)
        if floating:
            high, r = -0.95 + 0.06 * np.sin(0.8 * now), 0.52
        else:
            high, r = -0.40 + 1.5 * 4 * over * (1 - over), 0.66 if many == 1 else 0.46
        near = np.flatnonzero(np.abs(q - high) < r + 0.05)
        near = near[np.abs(p[near] - across) < r + 0.05]
        idx, dp, dq = idx[near], p[near] - across, q[near] - high
        d = np.sqrt(dp * dp + dq * dq)
        body = ramp((r - d) * 30)
        turn = way * (now * 0.16 + i * 0.13)
        wedge = np.floor((np.arctan2(dq, dp) / 6.2832 + turn) * 6).astype(int) % 2
        paint = np.where(wedge[:, None] == 0, c[KINDS[i]], c["white"] * 0.8)
        seen = 1.0 if i == 0 else st["crowd"]
        rgb[idx] = rgb[idx] * (1 - body[:, None] * seen) + (body * seen * s.hero_light * 1.1)[:, None] * paint
