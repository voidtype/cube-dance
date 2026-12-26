"""The Crash at Crush, 1896: two empty locomotives aimed at each other for a crowd's amusement.
A bottle-green engine waits at the left end of the track and a brick-red one at the right, blunt noses,
lamps lit, rods going round. They nudge buffers, back off, and come again, the gap shutting in bites with
white steam laid flat behind. The kick works the green one's rods, the snare the red one's, and
the growling bass opens both fireboxes. The drop is the meeting: both noses rear up the front posts and
over the roof, a black A stands in the wreck, the boiler bursts in rings and hot rivets rain for sixteen bars.
The next drop sends them round the cube in opposite ways to meet at the front, over and over; the one
after piles them up again with the colours crossed, one engine climbing over the other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Collider - The Upbeats Remix", "artist": "Noisia/The Upbeats", "bpm": 172, "seconds": 338}
SWATCHES = {"green": "#00a348", "red": "#e0200a", "lamp": "#ffe2a0", "fire": "#ff7a00", "steam": "#b8c8d8"}


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.astype(np.float32).T
    ax = np.abs(x)
    rail = np.abs(y) > 1.0
    # From the middle of the floor out to a corner, up the post and along the roof back to the middle, 0 to 2
    climb = np.where(y < -1.05, 0.5 * ax / 1.3, np.where(y > 1.05, 2 - 0.5 * ax / 1.3, 0.5 + (y + 1.3) / 2.6))
    # Along the square seen from above, 0 at the middle of the front, 1 at the middle of the back
    side = np.where(z > 1.05, ax / 1.3 * 0.25, np.where(z < -1.05, 1 - ax / 1.3 * 0.25, 0.25 + (1.3 - z) / 2.6 * 0.5))
    leg = np.abs(ax - 0.44 * (1.3 - y))
    green, red = (np.array(list(bytes.fromhex(SWATCHES[k][1:])), np.float32) / 255 for k in ("green", "red"))
    return {"paint": np.where((x < 0)[:, None], green, red), "hero": Hero("bass"), "score": Score(), "x": x, "y": y, "ax": ax, "left": x < 0, "rail": rail,
            "post": ~rail, "climb": climb.astype(np.float32), "side": side.astype(np.float32), "leg": leg,
            "burst": np.hypot(np.hypot(x, y - 1.3), 0.6 * (z - 1.3)).astype(np.float32),
            "w": np.where(z > 1.0, 1.0, 0.30 + 0.12 * (z + 1.3)).astype(np.float32), "lane": at.lane.astype(np.float32),
            "gap": 1.0, "rod": np.zeros(2), "turn": np.zeros(2), "clink": 0.0, "crash": 999.0, "crashes": 0,
            "ring": 9.0, "fall": 0.0, "blow": 0.0, "lap": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, ax, left, rail = s.ear, st["x"], st["y"], st["ax"], st["left"], st["rail"]
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(crash=999.0, ring=9.0, clink=0.0, gap=1.0)
    alive = 0.12 + 0.88 * min(1.0, 3 * f.energy)
    w = st["w"] * np.float32(alive)
    st["crash"] = min(999.0, st["crash"] + beats)
    if s.drop:
        st["crash"], st["ring"], st["lap"] = 0.0, 0.0, 0.0
        st["crashes"] += 1
    wreck = st["crash"] < 64
    st["ring"] += beats
    st["clink"] *= np.exp(-beats / 0.8)
    st["rod"] *= np.exp(-beats / 0.45)
    if s.drive > 0.3:
        if ear.kick:
            st["rod"][0], st["turn"][0] = 1.0, st["turn"][0] + 1
            if wreck and st["ring"] > 1.8:
                st["ring"] = 0.0
        if ear.snap:
            st["rod"][1], st["turn"][1] = 1.0, st["turn"][1] + 1
    rod = np.where(left, st["rod"][0], st["rod"][1]).astype(np.float32)
    turn = np.where(left, st["turn"][0], st["turn"][1])
    hold = float(np.clip(s.togo / 16, 0, 1))
    fast = s.drive > 0.5 and s.opened > 32
    st["fall"] += beats * 0.55
    st["blow"] += beats * (0.25 + 0.55 * s.drive)
    paint = st["paint"]
    mode = (st["crashes"] - 1) % 4 if wreck else -1
    lap_mode = mode in (1, 3) and (mode == 1 or st["crash"] >= 32)

    if not wreck:
        # --- the approach, in bites ------------------------------------------------------
        cycle = 8 if fast else 16
        step = ear.beats % cycle
        goal = max(0.0, 1 - step / (cycle - 2)) ** 0.8
        if s.togo < 16:
            goal = 0.15 + 0.85 * hold
        elif step >= cycle - 2 and ear.beat and step == cycle - 2:
            st["clink"] = 1.0
        st["gap"] += (goal - st["gap"]) * (1 - np.exp(-beats / (0.16 if goal < st["gap"] else 0.7)))
        nose = 0.05 + 1.0 * st["gap"] - 0.05 * rod
        size = 0.68 * (0.45 + 0.55 * hold)
        back = ax - nose  # metres behind the nose
        body = np.clip(back / 0.03, 0, 1) * np.clip((size - back) / 0.03, 0, 1)
        plate = ((back * 4.2) % 1.0 > 0.34).astype(np.float32)  # boiler bands
        engine = body * plate * rail * (0.55 + 0.45 * rod)
        rgb += paint * (engine * w * (0.4 + 0.6 * hold))[:, None]
        fire = body * (1 - plate) * h.level * hold
        rgb += c["fire"] * (fire * rail * w)[:, None]
        # the rods: a block on each post that is thrown up on one hit and down on the next
        way = np.where(turn % 2 > 0, 1.0, -1.0)
        block = np.abs(y - way * 0.62 * (1 - 1.6 * rod)) < 0.30
        rgb += paint * (block * st["post"] * (0.35 + 0.65 * rod) * w * s.drive * hold)[:, None]
        # steam lies flat behind them
        trail = np.clip((back - size) / 0.05, 0, 1) * (((back * 1.1 - st["blow"] + st["lane"] * 3) % 1.0) < 0.2)
        rgb += c["steam"] * (trail * rail * (0.30 + 0.4 * ear.air) * w * hold)[:, None]
        # lamps, and the buffers when they touch
        lamp = np.clip(1.5 - np.abs(back) / 0.07, 0, 1) * rail
        rgb += c["lamp"] * (lamp * w * 1.0)[:, None]
        spark = (np.abs(ax - 0.75 * (1 - st["clink"])) < 0.07) * rail * (st["clink"] > 0.05)
        rgb += c["lamp"] * (spark * w * (0.4 + 0.6 * st["clink"]))[:, None]
    elif lap_mode:
        # --- round the cube in opposite ways, meeting at the front every bar ----------------------
        st["lap"] = (st["lap"] + beats / 8) % 1.0
        # two of each, half a lap apart: while one pair is behind the cube the other is at the front
        amount = {"green": np.zeros_like(x), "red": np.zeros_like(x)}
        lamps = np.zeros_like(x)
        ways = {1: np.where(left, -st["side"], st["side"])}
        ways[-1] = -ways[1]
        lift = {k: st["post"] * (np.abs(y - k * 0.55 * (1 - 1.5 * v)) < 0.32) for k, v in ((1, st["rod"][0]), (-1, st["rod"][1]))}
        for sign, tone, hit, ahead in ((1, "green", st["rod"][0], 0), (-1, "red", st["rod"][1], 0),
                                       (1, "green", st["rod"][0], 1), (-1, "red", st["rod"][1], 1)):
            back = (2 * st["lap"] + ahead - ways[sign]) % 2.0
            body = (back < 0.36) * ((back * 11) % 1.0 > 0.2)
            amount[tone] += body * rail * np.float32(0.75 + 0.25 * hit)
            lamps += (back < 0.05) * rail
            amount[tone] += (back > 0.05) * (back < 0.36) * lift[sign]
        for tone, much in (*amount.items(), ("lamp", lamps)):
            rgb += c[tone] * (much * w).astype(np.float32)[:, None]
        # the front posts carry on working, so the crowd always has an engine in front of it
        way = np.where(turn % 2 > 0, 1.0, -1.0)
        block = (np.abs(y - way * 0.6 * (1 - 1.6 * rod)) < 0.34) * st["post"] * (st["w"] > 0.9)
        rgb += paint * (block * (0.45 + 0.55 * rod) * alive)[:, None]
    else:
        # --- the wreck: nose to nose, up the posts, over the roof --------------------------------
        up = min(2.0, 0.5 + 3 * st["crash"])
        climb = st["climb"]
        solid = climb < up
        if mode == 2:  # crossed: the colours climb through each other
            swap = ((climb * 2 - st["crash"] / 2) % 2.0) < 1.0
            paint = np.where((left ^ swap)[:, None], c["green"], c["red"])
        folds = (climb * 6 - 0.25 * np.floor(st["crash"]) + 0.5 * left) % 1.0  # crumpled plates, shoved on each beat
        plate = folds > 0.42
        rgb += paint * (solid * plate * w * (0.62 + 0.38 * rod))[:, None]
        rgb += c["fire"] * (solid * (np.abs(folds - 0.2) < 0.08) * w * (0.35 + 0.65 * h.level))[:, None]
        head = np.clip(1.5 - np.abs(climb - up) / 0.06, 0, 1) * (up < 2)
        rgb += c["lamp"] * (head * w)[:, None]
        # the black A
        rgb *= (st["leg"] > 0.24)[:, None]
        rim = np.abs(st["leg"] - 0.29) < 0.05
        rgb += c["fire"] * (rim * w * min(1.0, st["crash"]) * (0.6 + 0.4 * h.level))[:, None]
    if wreck:
        ring = np.clip(1.5 - np.abs(st["burst"] - 2.1 * st["ring"]) / 0.13, 0, 1) * np.exp(-st["ring"] / 1.6)
        rgb += c["steam"] * (ring * w)[:, None]
    # hot rivets rain in the wreck, and a few are still coming down for the rest of the song
    if st["crashes"]:
        many = 0.75 if wreck else 0.2 * s.drive * hold
        drop = (y / 2.6 + st["fall"] * (0.8 + 0.5 * st["lane"]) + 5 * st["lane"]) % 1.0
        rivet = np.exp(-drop / 0.035) * ((st["lane"] * 7 % 1.0) < many) * st["post"]
        rgb += c["lamp"] * (rivet * w)[:, None]
    np.minimum(rgb, 1, out=rgb)
    rgb *= s.light
