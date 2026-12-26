"""A learner driver nobody rates. The front of the cube is an L-plate: a fat red L, one post and
the foot along the floor, on a white square. It kangaroo-hops from face to face, a face at a time,
always sharing a front post, while traffic cones wobble at its feet and cars hoot amber from the roof.

On a chorus it gets it right: the red strokes run a whole clean lap, down a post, along, up the
next and over, with an amber arm out along the front roof. On the last chorus the plate tears up: the red
strokes swing round, lock into a five-armed gold star, and do doughnuts while the cones clap.
Before each chorus it stalls: the lights shrink to a coughing red foot.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "All Star", "artist": "Smash Mouth", "bpm": 104.0, "seconds": 201}
SWATCHES = {"red": "#ff0818", "plate": "#e8f0ff", "cone": "#ff5a00", "amber": "#ffb000", "gold": "#ffc414"}
POSTS = ((-1, 1), (1, 1), (1, -1), (-1, -1))  # x and z, from the front left, to the right
ROUTE = (0, 1, 0, 3)  # front, right, front, left: each one has a front post


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    post = np.stack([(x * px > 0.7) & (z * pz > 0.7) for px, pz in POSTS], 1)
    face = np.stack((z > 0.7, x > 0.7, z < -0.7, x < -0.7), 1)
    low, high = y < -0.7, y > 0.7
    # How far along each face, left to right as you look at it from outside
    along = np.stack((x, -z, -x, z), 1) * 0.5 + 0.5
    # One road round the cube that dips and climbs: down a post, along the floor, up, over the roof
    lap = np.full(cube.n, -1.0, np.float32)
    for k in range(4):
        rail = face[:, k] & (low if k % 2 == 0 else high) & ~post.any(1)
        lap[rail] = 2 * k + 1 + along[rail, k]
        up = at.up[post[:, k]]
        lap[post[:, k]] = 2 * k + (1 - up if k % 2 == 0 else up)
    angle = np.arctan2(x, y) / TAU  # round the front as you look at it, 0 at the top
    parity = np.where(post[:, 0] | post[:, 2], -1.0, 1.0).astype(np.float32)
    return {"parity": parity, "foot": post[:, 0] | post[:, 1], "near": (z > -0.7).astype(np.float32), "up": at.up.astype(np.float32), "hero": Hero("voice"), "score": Score(), "at": at, "post": post, "face": face, "low": low,
            "high": high, "along": along.astype(np.float32), "lap": lap, "angle": angle.astype(np.float32),
            "hop": 9.0, "place": 0, "count": 0, "drive": 0.0, "push": 0.0, "spin": 0.0, "turn": 0.0,
            "wob": 0, "sing": 0.0, "clock": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, up = s.ear, f.dt / s.span, st["up"]
    if f.discontinuity:
        st.update(hop=9.0, place=0, count=0, push=0.0, turn=0.0)
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    chorus = s.drops > 0 and s.storm > 0.6
    # The last chorus. Mixed in late, the deck says that this is it.
    past = f.track.elapsed / max(f.track.duration, 1) if f.track and f.track.elapsed and f.track.duration else 0.0
    star = chorus and (s.drops >= 3 or past > 0.7)
    stall = float(np.clip((8 - s.togo) / 5, 0, 1)) if s.since > 4 else 0.0
    if ear.kick or ear.beat:
        st["push"] += 0.35
    if ear.beat:
        st["count"] += 1
        st["hop"] = 0.0
        if st["count"] % 4 == 0 and stall < 0.2:
            st["place"] = (st["place"] + 1) % 4
    if ear.snap:
        st["wob"] ^= 1
    st["hop"] += beats
    go = st["push"] * (1 - np.exp(-beats / 0.18))
    st["push"] -= go
    st["sing"] += ((h.level if h.on else 0.0) - st["sing"]) * (1 - np.exp(-beats / 0.12))
    sing = st["sing"]
    red = np.zeros(len(up), np.float32)
    ink = {k: np.zeros(len(up), np.float32) for k in ("red", "plate", "cone", "amber", "gold")}

    if star:
        # Five arms round the front. They start as red strokes, out of step, and lock together.
        way = 1 if (s.scene % 2 == 0) else -1
        st["turn"] = (st["turn"] + way * (0.045 * beats + 0.22 * go)) % 1.0
        lock = float(np.clip(s.since / 4, 0, 1)) ** 0.7
        where = (st["angle"] + st["turn"]) * 5
        arm = np.floor(where) % 5
        loose = (1 - lock) * np.sin(arm * 2.4 + s.since * 2.2) * 0.45
        off = np.abs((where + loose) % 1.0 - 0.5)
        wide = 0.13 + 0.07 * ear.thump + 0.05 * sing
        shape = np.clip((wide - off) / 0.03 + 0.5, 0, 1)
        core = np.clip((wide * 0.4 - off) / 0.03 + 0.5, 0, 1)
        shape *= st["near"] * float((0.75 + 0.25 * ear.thump) * alive)
        ink["red"] += shape * (1 - lock)
        ink["gold"] += shape * lock
        ink["plate"] += core * 0.5 * lock * (0.3 + 0.7 * sing) * alive
        # Scraps of the torn plate flutter in the gaps until the star has locked
        if lock < 1:
            ink["red"] += (off > 0.45) * st["near"] * float((1 - lock) * (0.4 + 0.6 * ear.crack) * alive)
    elif chorus:
        # A clean lap: two red Ls, half a lap apart, with the white of the plate pushed ahead
        way = 1 if s.drops % 2 else -1
        st["spin"] = (st["spin"] + way * (0.22 * beats + 0.8 * go)) % 8.0
        on = st["lap"] >= 0
        tail = (way * (st["spin"] - st["lap"])) % 4.0
        red = (on & (tail < 1.25 + 0.3 * sing)).astype(np.float32)
        nose = on & (tail > 3.6 - 0.25 * ear.thump)
        ink["red"] += red * (0.75 + 0.25 * ear.thump) * alive
        ink["plate"] += nose * (0.55 + 0.45 * sing) * alive
        # An arm out of the window along the front roof, pointing the way it's going
        x = at.x * way
        tip = -0.9 + 1.8 * min(1.0, st["hop"] / 0.45)
        arm = st["face"][:, 0] & st["high"] & (x < tip) & (x > tip - 1.0)
        ink["amber"] += arm * (1 - 0.6 * min(1.0, st["hop"])) * alive
    else:
        # The plate, on one face. The L jumps with each beat and slams back down.
        k = ROUTE[st["place"]]
        left, right = st["post"][:, k], st["post"][:, (k + 1) % 4]
        face, along = st["face"][:, k], st["along"][:, k]
        t = min(1.0, st["hop"] / 0.55)
        lift = 0.42 * 4 * t * (1 - t) * (0.35 + 0.65 * s.drive) * (1 - stall)
        cough = 0.55 + 0.45 * (st["clock"] % 1.0 < 0.5) if stall > 0.3 else 1.0
        stem = left & (up > lift) & (up < 1.02 - 0.75 * stall)
        foot = face & st["low"] & ~left & (along < 1.0 - 1.1 * lift - 0.35 * stall) & (up < 0.2)
        land = 1 - min(1.0, max(0.0, st["hop"] - 0.5) / 0.3) if st["hop"] > 0.5 else 0.0
        red = (stem | foot).astype(np.float32)
        # The white square: always there, filled out by the bass and lit up by the singing
        reach = 0.42 + 0.50 * max(ear.rumble * s.drive, sing)
        square = face & (right | st["high"]) & ~left
        edge = np.where(st["high"], along, 1 - up)
        bright = (0.28 + 0.62 * sing + 0.15 * ear.thump * s.drive) * (1 - 0.85 * stall)
        ink["plate"] += square * (edge < reach + 0.05) * bright * alive
        ink["red"] += red * (0.75 + 0.25 * land) * cough * alive
        ink["plate"] += foot * land * 0.35 * s.drive * (1 - stall) * alive
        # If it's round the corner, the front keeps the road and its white line, rolling by
        if k:
            line = (at.x * 2 - st["clock"] * 0.5 * (1 if k == 1 else -1)) % 1.0 < 0.5
            ink["plate"] += (st["face"][:, 0] & st["low"] & line & (red < 0.5)) * 0.55 * (1 - stall) * alive

    # --- cones at the foot of the front posts, orange with a white band, wobbling from side to side
    calm = (1 - 0.8 * stall) * alive
    lean = 1 if st["wob"] else -1
    tall = 0.34 + st["parity"] * float(0.14 * ear.crack * lean) + (0.22 * ear.crack if star else 0.0)
    cone = st["foot"] & (up < tall) & (red < 0.5)
    band = np.abs(up - tall * 0.55) < 0.04
    for k in ink:
        ink[k] *= 1 - 0.9 * cone
    ink["cone"] += (cone & ~band) * float((0.6 + 0.4 * ear.crack) * calm)
    ink["plate"] += (cone & band) * float(0.8 * calm)
    # --- hooted at: the front roof corners honk amber on the snare, one then the other
    if not chorus and s.drive > 0.3:
        horn = st["high"] & (at.z > 0.3) & (at.x * lean > 0.45)
        ink["amber"] += horn * ear.crack * 0.9 * (1 - stall) * alive
    rgb += np.stack(list(ink.values()), 1) @ np.stack([c[k] for k in ink]) * np.float32(s.light)
