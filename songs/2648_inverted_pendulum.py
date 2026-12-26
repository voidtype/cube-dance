"""A rod that only stands up because a machine won't let it fall. A blue cart runs along the front bottom rail with
the rod balanced on it: you see its tip as a block on the top rail, mint when it's upright, hot pink as it leans, with
the whole error between it and upright filled in. Every growl flicks it and the cart darts underneath. The kick is
the motor, pushing a blue bar out along the floor and up a post. The snare checks the plumb line: both posts, mint.
The far side of the cube does the same thing a moment late. The drop knocks the rod flat. The cart stops, considers,
swings it once, twice, right over, and slams it upright in white. After that it can balance, spin it like a
propeller, or hold a second rod upside down against the first."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Control - Original Mix", "artist": "Emperor", "bpm": 174.0, "seconds": 308}
SWATCHES = {"true": "#2dffa4", "error": "#ff145c", "motor": "#1f55ff", "slam": "#f4fbff"}
PAST = 48           # how many twelfths of a beat the far side can lag


def setup(cube):
    at = Place(cube)
    front = at.z > 0.6
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "x": at.x.astype(np.float32),
            "y": at.y.astype(np.float32), "front": front, "depth": np.clip((0.75 - at.z) / 1.5, 0, 1).astype(np.float32),
            "low": at.y < -0.8, "top": at.y > 0.8, "near": np.where(front, 1.0, 0.55).astype(np.float32),
            "lean": 0.05, "speed": 0.0, "cart": 0.0, "side": 1.0, "hinge": -1.0, "turn": 0.0, "spin": 1.0,
            "past": np.zeros((PAST, 3), np.float32), "tick": 0.0, "trail": np.zeros(cube.n, np.float32),
            "push": 0.0, "way": 1.0, "plumb": 0.0, "burst": 99.0, "stroll": 0.0}


def swing(b, side):
    """The rod's angle, b beats after the drop: knocked flat, a pause, two swings, right over, upright."""
    when = (0.0, 0.5, 2.0, 3.5, 5.5, 8.0)
    what = (0.0, 0.5, 0.5, -0.62, 0.80, 2.0)        # half turns, clockwise from upright
    k = max(0, min(4, int(np.searchsorted(when, b, side="right")) - 1))
    p = np.clip((b - when[k]) / (when[k + 1] - when[k]), 0, 1)
    p = p * p if k in (0, 4) else p * p * (3 - 2 * p)
    return side * np.pi * (what[k] + (what[k + 1] - what[k]) * p)


def render(f, rgb):
    st, c = f.state, f.colour
    h, x, y = st["hero"], st["x"], st["y"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, min(0.5, f.dt / s.span)
    if f.discontinuity:
        st["trail"][:] = 0
        st.update(burst=99.0, lean=0.05, speed=0.0, turn=0.0)
    alive = min(1.0, 3 * f.energy)
    busy = float(np.clip(1.3 * max(s.drive, s.storm) - 0.15, 0, 1))
    if s.drop:
        st["burst"], st["side"] = 0.0, -st["side"]
        st["trail"][:] = 0
    before, st["burst"] = st["burst"], min(99.0, st["burst"] + beats)
    burst = st["burst"]
    show = burst < 8                                # knocked down, swinging back up
    scene = s.scene % 4 if burst > 16 and s.drops and busy > 0.5 else 0
    spinning = scene in (1, 3)
    if before < 8 <= burst:
        st.update(lean=0.0, speed=0.0)

    # --- the balancing act: the growl flicks the rod, the machine brings it back
    if h.note:
        st["side"] = -st["side"] if f.cube.rng.random() < 0.7 else st["side"]
        st["speed"] += st["side"] * (1.3 + 2.6 * busy) * (0.6 + 0.6 * h.pitch)
    for _ in range(2):
        st["speed"] += beats / 2 * (-26 * st["lean"] - 3.2 * st["speed"])
        st["lean"] = float(np.clip(st["lean"] + beats / 2 * st["speed"], -0.75, 0.75))
    st["stroll"] += beats / 16
    goal = 0.35 * np.sin(6.283 * st["stroll"]) + 0.75 * st["lean"]
    st["cart"] += (goal - st["cart"]) * (1 - np.exp(-beats / 0.15)) if not show else 0.0
    if spinning:
        if ear.beat and ear.beats % 16 == 0:
            st["spin"] = -st["spin"]
        st["turn"] += st["spin"] * beats * 6.283 * (0.14 + 0.16 * ear.rumble)
    else:                                           # come round to upright the short way
        st["turn"] = (st["turn"] + np.pi) % (2 * np.pi) - np.pi
        st["turn"] *= np.exp(-beats / 0.3)
    st["hinge"] += ((0.0 if spinning or show and burst > 1.5 else -1.0) - st["hinge"]) * (1 - np.exp(-beats / 0.4))
    angle = swing(burst, st["side"]) if show else st["lean"] + st["turn"]
    cart = st["cart"] * -st["hinge"]

    # --- the far side does what the near side did a moment ago
    st["tick"] += beats * 12
    steps = min(PAST, int(st["tick"]))
    st["tick"] -= steps
    past = st["past"]
    if steps:
        past[steps:] = past[:PAST - steps].copy()
        past[:steps] = (angle, cart, st["hinge"])
    past[0] = (angle, cart, st["hinge"])
    lag = 0 if show else 40 if scene == 3 else 12
    row = past[(st["depth"] * lag).astype(int)]
    way, px, py = row[:, 0], x - row[:, 1], y - row[:, 2]
    sin, cos = np.sin(way), np.cos(way)
    off, along = np.abs(px * cos - py * sin), px * sin + py * cos
    wide = 0.17 + 0.05 * ear.thump
    rod = (off < wide) & (along > 0.1)
    if spinning:
        rod |= off < wide * 0.8                     # both ends of the propeller
    second = (np.abs(px * cos + (y - 1) * sin) < wide) & (y < 0.8) if scene == 2 else None
    wrong = min(1.0, abs(st["lean"]) / 0.38) if not show and not spinning else 1.0

    # --- the error: everything between upright and where the rod is
    if not spinning:
        phi = np.arctan2(px, np.maximum(py, 0.02) if not show else py)
        lo, hi = np.minimum(way, 0), np.maximum(way, 0)
        gapped = ((phi > lo) & (phi < hi)) * (y * 7 % 1.0 < 0.72) if not show else np.zeros_like(x)
        rgb += c["error"] * (gapped * st["near"] * (0.20 + 0.45 * busy) * wrong * alive)[:, None]
    st["trail"] *= np.exp(-beats / (1.5 if show else 0.55))
    np.maximum(st["trail"], rod, out=st["trail"])
    rgb += c["error"] * (st["trail"] ** 1.5 * st["near"] * (0.08 + 0.62 * busy) * alive)[:, None]

    # --- the kick is the motor: out along the floor from the cart, and up that side's post
    if ear.kick and s.drive > 0.3:
        st["push"], st["way"] = 1.0, -1.0 if st["way"] > 0 else 1.0
    st["push"] *= np.exp(-beats / 0.55)
    if st["push"] > 0.03:
        ahead = (x - cart) * st["way"]
        bar = np.where(st["low"], ahead > 0, (x * st["way"] > 0.8) & (y < 1.7 * st["push"] - 1)) * (st["push"] > 0.12)
        rgb += c["motor"] * (bar * st["near"] * (0.35 + 0.75 * st["push"]) * (0.2 + 0.8 * busy))[:, None]
    # and the bass hums in the rails under it
    rgb += c["motor"] * (st["low"] * st["near"] * 0.35 * ear.rumble * busy)[:, None]

    # --- the snare checks the plumb line: the posts
    if ear.snap and s.drive > 0.3:
        st["plumb"] = 1.0
    st["plumb"] *= np.exp(-beats / 0.40)
    if st["plumb"] > 0.03 and not show:
        post = st["at"].post * (np.abs(y) < 1.1 - 0.8 * (1 - st["plumb"]))
        rgb *= (1 - 0.8 * post * st["plumb"])[:, None]
        rgb += c["true"] * (post * st["near"] * st["plumb"] * (0.15 + 0.65 * busy))[:, None]

    if busy < 0.5:      # in the quiet the plumb line hangs in the front posts, longer the louder the growl
        line = st["at"].post * st["front"] * (np.abs(y) < 0.30 + 0.55 * h.level)
        rgb += c["true"] * (line * (1 - 2 * busy) * 0.24 * alive)[:, None]

    if second is not None:
        rgb *= (1 - 0.9 * second)[:, None]
        rgb += c["motor"] * (second * st["near"] * 0.6)[:, None]
        rgb += c["slam"] * (second * st["near"] * 0.35)[:, None]

    # --- the drop: the floor jumps when the rod lands. The slam: white, from the top rail down the posts
    if burst < 3:
        hit = np.abs((1 + y) / 2 - 0.55 * (burst - 0.4)) < 0.16
        rgb += c["motor"] * (hit * (burst > 0.4) * 1.0 + 0.9 * st["low"] * np.exp(-burst / 1.5))[:, None]
    if 8 <= burst < 14:
        gone = burst - 8
        fall = np.clip((2.4 * gone + 0.2 - (1 - y)) * 15, 0, 1) * (st["front"] | st["top"])
        rgb += (c["slam"] * np.exp(-gone / 0.7) + c["true"] * 0.7 * np.clip(1.3 - gone / 4, 0, 1)) * fall[:, None]

    rgb *= s.light
    # --- the rod and the cart, over everything
    lit = s.hero_light * max(0.25, alive) * (0.45 + 0.55 * busy)
    if not spinning and not show:                   # where upright is, always there
        mark = (np.abs(x) < 0.05) & st["top"] & st["front"]
        rgb += c["true"] * (mark * 0.7 * lit)[:, None]
    tone = c["true"] + (c["error"] - c["true"]) * (wrong if not show else 0.0)
    tone = c["slam"] * 0.9 if show or spinning else tone * 0.9 + c["slam"] * 0.12
    box = (np.abs(x - cart) < 0.26) & (np.abs(y - st["hinge"]) < 0.22) & st["front"]
    rgb *= (1 - np.maximum(rod * st["near"], box) * lit)[:, None]
    rgb += tone * (rod * ~box * st["near"] * lit)[:, None]
    rgb += (c["motor"] * 0.9 + c["slam"] * (0.12 + 0.3 * st["push"])) * (box * lit)[:, None]
