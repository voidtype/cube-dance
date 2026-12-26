"""A battery made of lemons. Fat waxy lemons sit in the corners, each with a copper nail in one side and a zinc one
in the other, and jumper leads get clipped on round the front, half an edge at a time. Every clip lets a sour
trickle of chartreuse creep a bit further round, and it dies at the loose end. Seven on, and still nothing.

The drop is the eighth clip, at the middle of the bottom edge: the loop is closed and violet-white current tears
round it, jumping down the side rails on the kick. The bass swells the lemons until they glow, and snares squirt
pips up the posts at the roof. Every eight bars it is wired differently: one way round, both ways and colliding,
polarity flipping left and right, then a dead short from corner to corner. In the breakdown the leads drop off.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Circuits", "artist": "Joe Ford/Jolliffe", "bpm": 174, "seconds": 274}
SWATCHES = {"lemon": "#ffe100", "rind": "#c98a00", "sour": "#a8ff2e", "copper": "#ff6f4a", "zinc": "#8ba0b8",
            "violet": "#7a24ff", "arc": "#e6d4ff", "red": "#d01414"}


def setup(cube):
    g, rng = Place(cube), cube.rng
    x, y = g.x, g.y
    # Once round a face from the middle of the bottom edge: left, up, across the top, down, back
    p = np.where(np.abs(y) >= np.abs(x), np.where(y < 0, -x / 8, 0.5 + x / 8), np.where(x < 0, 0.25 + y / 8, 0.75 - y / 8))
    p = (p % 1.0).astype(np.float32)
    front, back = g.z > 0.72, g.z < -0.72
    side = ~front & ~back
    ends = np.minimum(np.abs(np.abs(x) - 0.60), 9)
    reach = g.arm.astype(np.float32)
    flat = np.abs(y) > 0.8
    return {"hero": Hero("bass"), "score": Score(), "at": g, "p": p, "front": front.astype(np.float32),
            "back": back.astype(np.float32), "side": side, "deep": ((1 - g.z) / 2).astype(np.float32), "reach": reach,
            "skin": (0.72 + 0.28 * np.sin(23 * x + 3) * np.sin(21 * y + 17 * g.z)).astype(np.float32),
            "copper": flat & (ends < 0.07) & ~side, "zinc": ~flat & (np.abs(np.abs(y) - 0.60) < 0.07) & ~side,
            "near": np.where(g.z > -0.5, 1.0, 0.22).astype(np.float32),
            "jag": rng.random(256).astype(np.float32), "which": g.near % 8,
            "lap": 0.0, "clips": 0, "clip": 9.0, "trick": 0.0, "run": 0.0, "count": 0, "kick": 9.0, "snap": 0.0,
            "pips": [], "swell": np.zeros(8), "thump": 0.0, "closed": 99.0, "flip": 0}


def paint(rgb, colour, mask):
    rgb += np.multiply.outer(np.asarray(mask, np.float32), colour)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    g, h, p, front = st["at"], st["hero"], st["p"], st["front"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["pips"].clear()
        st.update(clips=0, count=0, closed=99.0, run=0.0)
    alive = float(min(1.0, 3 * f.energy))
    drive, bass = float(s.drive), float(h.level)

    if s.drop:
        st.update(closed=0.0, run=1.0, count=0, clips=8, kick=0.0, thump=1.0)
    going = s.storm > 0.7 or s.drops > 0 and drive > 0.6
    if s.togo < 6:
        going = False
    st["run"] = run = float(st["run"] + (going - st["run"]) * (1 - np.exp(-beats / 0.6)))
    st["closed"] += beats
    st["kick"] += beats
    st["clip"] += beats
    st["thump"] = thump = float(st["thump"] * np.exp(-beats / 0.4))
    st["snap"] = snap = float(st["snap"] * np.exp(-beats / 0.35))
    if ear.beat:
        st["count"] += 1
    if ear.kick:
        st["kick"], st["thump"], thump = 0.0, 1.0, 1.0
    if ear.snap:
        st["snap"] = snap = 1.0
        st["flip"] ^= 1

    # --- clipping the leads on -----------------------------------------------------------
    clips = 8 if going else int(np.clip(7 - s.togo // 4, 0, 7)) if s.togo < 32 else st["count"] // 4 % 8
    if clips != st["clips"]:
        if clips > st["clips"]:
            st["clip"] = 0.0
        st["clips"], st["trick"] = clips, 0.0
    end = clips / 8
    st["trick"] += beats * (0.16 + 0.10 * drive)
    idle = 1 - run
    if idle > 0.02:
        on = (p < end) * front
        lead = on * ((p * 48) % 1.0 < 0.5)  # a red and black lead
        paint(rgb, c["red"], lead * (0.45 * idle * alive))
        # sour trickles creep along and die at the loose end
        flow = (p - st["trick"]) * 4 % 1.0
        weak = np.clip((end - p) * 9, 0, 1)
        sour = on * np.clip((flow - 0.52) * 2.4, 0, 1) * weak
        head = front * (np.abs(p - min(st["trick"], end)) < 0.022) * (st["trick"] < end + 0.1)
        paint(rgb, c["sour"], (sour * (0.7 + 0.3 * thump) + head) * idle * alive)
        if clips and st["clip"] < 1.5:  # the jaw snaps shut and spits
            jaw = np.abs(p - (clips - 0.5) / 8) < 0.0625 * min(1.0, 0.3 + st["clip"] * 3)
            paint(rgb, c["arc"], jaw * front * float(np.exp(-st["clip"] / 0.4) * idle * alive))

    # --- the current -----------------------------------------------------------------------
    st["lap"] = lap = float((st["lap"] + beats * (0.28 + 0.22 * thump)) % 64)
    ring = front + 0.0
    white = np.zeros(g.n, np.float32)
    purple = np.zeros(g.n, np.float32)
    if run > 0.02:
        way = (s.scene + (s.drops > 1)) % 4
        if way == 1:  # both ways from the bottom, colliding at the top
            q = np.abs(p - 0.5) * 2
            trail = (q + lap) * 1.5 % 1.0
        elif way == 3:  # a dead short: bottom left and top right take turns
            q = np.abs((p - 0.125 - 0.5 * st["flip"] + 0.5) % 1 - 0.5) * 2
            trail = (q + lap * 1.2) * 1.25 % 1.0
        else:
            q = p
            trail = (p - lap) * 2 % 1.0  # bright head, long tail behind it
        spark = st["jag"][((p * 90).astype(np.int32) + int(lap * 24) * 7) % 256]
        body = np.clip(trail * 2.2 - 1.1, 0, 1)
        ring = front + 0.5 * st["back"] * (way == 3)
        if way == 2:  # the polarity flips, one half of the front at a time
            half = (g.x > 0) == bool(st["flip"])
            ring = ring * np.where(half, 1.0, 0.0).astype(np.float32)
        purple += ring * (0.05 + 0.95 * body * (0.35 + 0.65 * (spark > 0.35)))
        white += ring * np.clip(trail * 9 - 7.9, 0, 1)
        white += ring * (spark > 0.97 - 0.12 * snap) * 0.7
        # the kick jumps down the side rails, front to back
        gone = np.abs(st["deep"] - 1.3 * st["kick"]) < 0.17
        white += st["side"] * gone * (st["kick"] < 1.1) * 0.8
        purple += st["side"] * (st["deep"] < 1.3 * st["kick"]) * (0.8 * max(0.0, 1 - st["kick"]))
        if st["closed"] < 3:  # the last clip: it bursts both ways out of the bottom middle
            away = np.minimum(p, 1 - p) * 2
            t = st["closed"]
            lit = away < 1.4 * t
            fade = float(np.exp(-t / 0.8))
            white += (front + 0.6 * st["back"]) * lit * fade * (0.35 + 0.5 * (spark > 0.5))
        paint(rgb, c["violet"], np.minimum(purple, 1.0) * (run * alive))
        paint(rgb, c["arc"], np.minimum(white, 1.0) * (run * alive))

    # --- the lemons ----------------------------------------------------------------------------
    size = 0.27 + run * (0.02 + 0.17 * bass) + 0.05 * thump * max(drive, run)
    fruit = np.clip((size - st["reach"]) * 14, 0, 1)
    ripe = (0.36 + 0.10 * thump) * idle + run * (0.35 + 0.55 * bass)
    # before the loop is closed only those already wired have any juice in them
    wired = np.where((front > 0) & (p < end), 1.0, 0.55)
    fruit = fruit * st["skin"] * st["near"] * (wired * idle + run)
    rgb *= (1 - 0.85 * np.minimum(fruit * 1.5, 1))[:, None]
    paint(rgb, c["lemon"], fruit * (ripe * alive))
    peel = np.clip(1 - np.abs(st["reach"] - size) / 0.05, 0, 1) * st["near"]
    paint(rgb, c["rind"], peel * (0.6 * idle * alive))
    nails = 0.45 + 0.55 * max(run * bass, thump * drive)
    paint(rgb, c["copper"], st["copper"] * st["near"] * (nails * alive))
    paint(rgb, c["zinc"], st["zinc"] * st["near"] * (nails * alive))
    rgb *= s.light

    # --- pips, spat up the posts by the snare -----------------------------------------------------
    if ear.snap and run > 0.4:
        st["pips"] = st["pips"][-5:] + [[-0.8, 3.0 + 0.8 * g.lane[len(st["pips"]) * 7], len(st["pips"]) % 2]]
    for pip in st["pips"]:
        pip[0] += pip[1] * beats
        pip[1] -= 1.5 * beats
    st["pips"] = [q for q in st["pips"] if -1.1 < q[0] < 1.3]
    seeds = np.zeros(g.n, np.float32)
    for high, speed, odd in st["pips"]:
        seeds += np.abs(g.y - high) < 0.10
    if st["pips"]:
        shot = np.minimum(seeds, 1) * g.post * st["near"]
        rgb *= (1 - shot)[:, None]
        paint(rgb, c["lemon"], shot * (alive * s.hero_light))
        paint(rgb, c["arc"], shot * (0.4 * alive * s.hero_light))
