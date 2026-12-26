"""The wet-sponge stall at the school fair. Jeff is two cheeky white eyes as big as the corners
of the cube. They pop up along the top of the front, duck, and pop up at the bottom or on one side, and whatever
was thrown at him smacks both corners where he just was.

- Hero: Jeff's eyes. A note of the riff makes them jump, and the notes in between make them bulge and glance about.
- Mud: the kick slaps brown on a low corner, the snare slaps khaki on a high one. Each splat is lumpy with hard
  sides, and then it dribbles down the post under it. In a breakdown it's only Jeff, blinking, and slow drips.
- Drop: he gets it full in the face. One huge splat bursts from the middle of the front, then he shakes like a
  wet dog, and mud whips round the frame one way and then the other, a shake to a beat.
- Next drop: there are two of him, popping up in turn, and a bucket of green water comes down over everything every bar.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mucky Jeff", "artist": "Technimatic", "bpm": 130.0, "seconds": 229}
SWATCHES = {"mud": "#a83c06", "khaki": "#b08a1c", "eye": "#fff8ea", "water": "#12f0b4"}

# Where he pops up: the two front corners that are his eyes. Top, right, bottom, top, left, bottom.
SPOTS = [(3, 7), (5, 7), (1, 5), (3, 7), (1, 3), (1, 5)]
LOW, HIGH = (1, 5, 0, 1, 5, 4), (7, 3, 6, 3, 7, 2)  # corners: x is 4, y is 2, z is 1. Mostly the front.


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    middles = [((i >> 2 & 1) * 2 - 1, (i >> 1 & 1) * 2 - 1, (i & 1) * 2 - 1) for i in range(8)]
    middles.append((0, 0.9, 1))
    splats = []
    for n, (a, b, c) in enumerate(middles):
        dx, dy, dz = x - a, y - b, z - c
        far = np.sqrt(dx**2 + dy**2 + dz**2)
        lump = 0.20 * np.sin(17 * dx + 2.1 * n) + 0.20 * np.sin(19 * dy + 1.3 * n) + 0.20 * np.sin(18 * dz + n)
        side = np.hypot(dx, dz) + 0.06 * np.sin(23 * (dx + dz) + n)
        run = np.where(side < 0.22, b - y, 99.0)  # how far a dribble has to go to get here
        splats.append(((far * (1 + lump)).astype(np.float32), np.where(run > 0, run, 99.0).astype(np.float32)))
    eyes = {}
    for i in (1, 3, 5, 7):  # each is a corner piece and a little of the edges next to it
        a, b, _ = middles[i]
        dx, dy = (x - 0.90 * a), (y - 0.90 * b)
        on = (np.abs(dx) < 0.42) & (np.abs(dy) < 0.42) & (z > 0.72)
        eyes[i] = np.flatnonzero(on), dx[on], dy[on]
    return {"hero": Hero("stab", 300, 1100), "score": Score(), "at": g, "splats": splats, "eyes": eyes,
            "y": y, "angle": (g.around * 2 * np.pi).astype(np.float32), "front": np.clip(0.6 + 0.4 * z, 0, 1),
            "mud": [], "spot": 0, "hop": 9.0, "bulge": 0.0, "look": 1.0, "clock": 0.0, "kicks": 0, "snaps": 0,
            "snapped": 9.0, "shake": 0.0, "side": 1.0, "swing": 0.0, "whip": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, y = st["hero"], st["y"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["mud"].clear()
    alive = min(1.0, 3 * f.energy)
    st["clock"] += step
    st["hop"] += step
    st["snapped"] += step
    st["bulge"] *= np.exp(-step / 0.35)
    st["whip"] *= np.exp(-step / 0.5)
    second = s.drops >= 2
    storm = s.storm * min(1.0, 1.3 * s.drive) if s.since > 8 else s.storm
    shaking = storm * (1.0 if s.scene % 2 == 0 else 0.7)

    # --- who gets hit, and where: [beats old, which middle, colour, size] ---
    if h.note:
        st["bulge"], st["look"] = 1.0, -st["look"]
    wait = 0.9 if s.drive > 0.5 else 1.9
    if alive > 0.2 and (h.note and st["hop"] > wait or ear.beat and st["hop"] > 3.8):
        for i in SPOTS[st["spot"]]:
            st["mud"].append([0.0, i, 1, 0.58])
        st["spot"], st["hop"] = (st["spot"] + 1) % len(SPOTS), 0.0
    if ear.beat and s.drive > 0.3:
        st["mud"].append([0.0, LOW[st["kicks"] % len(LOW)], 0, 0.62 + 0.15 * storm])
        st["kicks"] += 1
        st["side"], st["whip"] = -st["side"], 1.0
    if ear.snap and st["snapped"] > 0.7 and s.drive > 0.3:
        st["mud"].append([0.0, HIGH[st["snaps"] % len(HIGH)], 1, 0.62 + 0.15 * storm])
        st["snaps"] += 1
        st["snapped"] = 0.0
    if s.drop:
        st["mud"] = [[0.0, 8, 0, 2.5]]
        st["hop"] = 0.0
    st["mud"] = [m for m in st["mud"] if m[0] < 4.5][-10:]

    # --- the mud: it lands in a tenth of a beat, sits, and dribbles ---
    coat = [np.zeros_like(y), np.zeros_like(y)]
    for m in st["mud"]:
        far, run = st["splats"][m[1]]
        size = m[3] * min(1.0, 0.45 + 5 * m[0])
        fresh = 0.50 + 0.50 * np.exp(-m[0] / 0.7)
        gone = np.clip((4.5 - m[0]) / 1.5, 0, 1)
        v = np.clip((size - far) * 22, 0, 1) * (fresh * gone)
        ran = 0.65 * m[0]
        v = np.maximum(v, np.clip((ran - run) * 25, 0, 1) * np.clip((run - ran + 1.3) * 4, 0, 1) * (0.72 * gone))
        np.maximum(coat[m[2]], v, out=coat[m[2]])

    # --- the shake: lumps of mud whipped round the frame, back and forth ---
    st["swing"] += (st["side"] - st["swing"]) * (1 - np.exp(-step / 0.16))
    if shaking > 0.02:
        turn = st["angle"] + 0.55 * st["swing"] + 0.12 * st["clock"]
        lumps = np.sin(5 * turn + 2.2 * y) + np.sin(8 * turn - 5 * y + 1) + 0.6 * np.sin(13 * turn + 7 * y)
        bits = np.clip((lumps - 0.85 + 0.55 * st["whip"]) * 7, 0, 1) * (shaking * (0.55 + 0.45 * st["whip"]))
        flip = lumps > 1.55
        np.maximum(coat[0], np.where(flip, 0, bits), out=coat[0])
        np.maximum(coat[1], np.where(flip, bits, 0), out=coat[1])

    # A breakdown: a puddle on the floor and slow drips down the posts
    calm = (1 - s.drive) * alive
    if calm > 0.05:
        drip = (0.5 * y + 0.22 * st["clock"] + st["at"].quarter * 0.37) % 1.0
        coat[0] = np.maximum(coat[0], calm * 0.60 * (drip < 0.20) * st["at"].post)
        ripple = y + 0.07 * np.sin(7 * st["at"].x + st["clock"]) + 0.07 * np.sin(6 * st["at"].z - st["clock"])
        coat[0] = np.maximum(coat[0], calm * 0.40 * (ripple < -0.86))

    brown = coat[0] * (1 - 0.7 * coat[1])
    rgb += c["mud"] * brown[:, None]
    rgb += c["khaki"] * coat[1][:, None]

    # --- the second time round, a bucket of water rinses it off once a bar ---
    if second and storm > 0.05 and s.since > 2:
        level = 1.25 - 2.9 * (s.since % 4) / 2.2
        depth = y - level + 0.10 * np.sin(6 * st["at"].x + 5 * st["at"].z)
        sheet = np.clip(depth * 20, 0, 1) * np.clip((0.62 - depth) * 6, 0, 1) * storm
        rgb *= (1 - 0.95 * sheet)[:, None]
        rgb += c["water"] * (sheet * (0.70 + 0.4 * np.clip(1 - 5 * depth, 0, 1)))[:, None]

    rgb *= alive * s.light * (1 - 0.7 * ear.lift**2 * (1 - s.storm))

    # --- Jeff ---
    pair = SPOTS[st["spot"]]
    if second and storm > 0.3 and ear.beats % 2:
        pair = tuple(i ^ (2 if pair in ((3, 7), (1, 5)) else 4) for i in pair)  # the other one's turn
    lid = min(1.0, 6 * st["hop"])
    if st["clock"] % 7 < 0.22 and s.drive < 0.5:
        lid *= 0.15  # a blink
    wide = 0.25 + 0.13 * st["bulge"]
    glance = 0.08 * st["look"]
    for i in pair:
        idx, dx, dy = st["eyes"][i]
        gap = np.hypot(dx, dy / max(lid, 0.05))
        pupil = np.hypot(dx - glance, dy + 0.02) < 0.06
        rgb[idx] *= np.where(gap < wide + 0.08, 0.05, 1.0)[:, None]  # a dark rim keeps the mud off
        rgb[idx] += c["eye"] * (np.clip((wide - gap) * 40, 0, 1) * ~pupil
                                * (alive * s.hero_light * (0.85 + 0.25 * st["bulge"])))[:, None]
