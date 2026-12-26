"""A vending machine that has taken his money. Only a shelf or two is stocked, with fat packets, tangerine, turquoise and
cherry, and the rest of the machine is black. On the top shelf the silver coil turns, turns, and pushes one packet off
the end. It hangs by the corner while he thumps the machine on every kick, then falls down the black front post and
lands in the tray at the bottom, where the ones he's won pile up. The horns make packets light up.

The last one sticks: gold, swinging, and nothing else lit for two beats. So he tips the machine over. Everything
leans, every coil spins at once, and the whole stock comes tumbling down the posts with gold coins skipping
through it. He does it every 64 beats, and whenever the bass or the drums have been away and come back.
"""
import numpy as np

from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Give It Up", "artist": "KC", "bpm": 125.05, "seconds": 318}
SWATCHES = {"tangerine": "#ff6a00", "turquoise": "#00cfc0", "cherry": "#ff0f45", "coil": "#b8d0f0", "coin": "#ffc21a"}
ROUND, TIP = 64.0, 14.0  # beats from one tipping to the next, and how long the avalanche lasts
CELL = 0.90


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    front, back = z > 0.93, z < -0.93
    # Along the shelves, carrying on round the corners
    u = np.where(front, x, np.where(back, 5.4 - x, np.where(x > 0, 2.7 - z, z - 2.7)))
    side = ~front & ~back
    return {"x": x, "y": y, "u": u, "front": front, "side": side,
            "top": y > 0.93, "tray": front & (y < -0.93), "low": side & (y < -0.93),
            "posts": front & (np.abs(x) > 0.93), "post": (np.abs(x) > 0.93) & (np.abs(z) > 0.93),
            "lane": (x > 0) * 2 + (z > 0) * 1,
            "hero": Hero("stab", 350, 2000), "score": Score(fade=False),
            "pos": TIP, "slide": 0.0, "goal": 0.0, "hot": 0.0, "hot_at": 0.0, "next": 0, "won": 0, "falls": [], "bounce": 0.0,
            "swing": 0.4, "speed": 0.0, "shake": 0.0, "side_on": 1, "coil": 0.0, "fall": 0.0, "lean": 0.0,
            "bass": 0.0, "usual": 0.0, "away": 0.0, "drums": 0.0}


def render(f, rgb):
    st, c, x, y = f.state, f.colour, f.state["x"], f.state["y"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(pos=TIP, lean=0.0, shake=0.0, swing=0.4, speed=0.0, won=0, falls=[], away=0.0, usual=0.0)
    alive = min(1.0, 6 * f.energy)
    playing = s.drive > 0.35
    paint = np.stack((c["tangerine"], c["turquoise"], c["cherry"]))

    # --- has the bass, or the drums, been away? -------------------------------------------------------
    st["bass"] += (ear.rumble - st["bass"]) * (1 - float(np.exp(-beats / 1.0)))
    st["usual"] += (ear.rumble - st["usual"]) * (1 - float(np.exp(-beats / 24.0)))
    st["drums"] = 0.0 if ear.kick or ear.snap else st["drums"] + beats
    missing = st["bass"] < 0.6 * st["usual"] or st["drums"] > 3
    back = st["away"] > 3 and not missing and f.energy > 0.15 and ear.beat
    st["away"] = st["away"] + beats if missing else (0.0 if ear.beat else st["away"])

    before = st["pos"]
    st["pos"] += beats if playing or before < TIP else 0.0
    if ear.beat:  # keep the count on the beat that's heard
        st["pos"] += 0.4 * (round(st["pos"]) - st["pos"])
    if st["pos"] >= ROUND or (back or s.drop) and st["pos"] > TIP + 14:
        st["pos"], st["side_on"], st["fall"], st["falls"] = 0.0, -st["side_on"], 0.0, []
    pos, front = st["pos"], st["front"]
    if pos >= TIP > before:
        st["won"] = 0

    # --- the thump ------------------------------------------------------------------------------------
    if ear.kick:
        st["shake"] = 1.0
        st["speed"] += 2.6 * (1 if st["speed"] >= 0 else -1)
    st["shake"] *= float(np.exp(-beats / 0.22))
    st["bounce"] *= float(np.exp(-beats / 0.5))
    st["speed"] += beats * (-9.0 * st["swing"] - 1.1 * st["speed"])
    st["swing"] = float(np.clip(st["swing"] + beats * st["speed"], -1.0, 1.0))
    if h.note:
        st["hot"], st["hot_at"], st["next"] = 1.0, ((st["next"] * 2) % 3 - 1) * CELL, st["next"] + 1
    st["hot"] *= float(np.exp(-beats / 0.6))

    if pos < TIP:
        avalanche(f, rgb, st, c, paint, pos, alive, ear, beats)
        return

    part, left = pos - TIP, ROUND - pos
    trip, turn = int(part // 8), part % 8
    side = st["side_on"] * (1 if trip % 2 else -1)  # which post the next one falls down
    stuck = left < 10 or st["away"] > 3
    dark = left < 2 or st["away"] > 3  # nothing but the packet that won't let go

    # --- the top shelf: the coil turns, and the row moves up by one --------------------------------------
    turning = turn < 3 and not stuck
    if turning:
        st["coil"] += beats * 1.4
        st["goal"] += beats / 3 * side
    elif int(before - TIP) != int(part):
        st["goal"] = round(st["goal"])
    st["slide"] += (st["goal"] - st["slide"]) * (1 - float(np.exp(-beats / 0.12)))
    shiver = 0.05 * st["shake"] * np.sin(5 * np.pi * pos)
    if not dark:
        along = st["u"] / CELL + 0.5 - st["slide"] + shiver
        which = np.floor(along)
        packet = st["top"] & (np.abs(along - which - 0.5) < 0.33) & (front | st["side"])
        kind = (which % 3).astype(int)
        hot = st["hot"] * front * (np.abs(x - st["hot_at"]) < 0.5)
        level = packet * np.where(front, 0.70 + 0.30 * st["shake"] + 0.3 * hot, 0.35)
        rgb += paint[kind] * (level * alive)[:, None]
        rgb += (packet * hot * 0.25 * alive)[:, None]
        if turning:  # silver wire shows in the gaps behind them
            wire = st["top"] & front & ~packet & ((x / 0.34 + y / 0.5 - st["coil"] * 2 * side) % 1 < 0.5)
            rgb += c["coil"] * (wire * alive * 0.9)[:, None]
        # and every other time round, a second shelf lower down at the sides
        if trip % 2:
            along = st["u"] / CELL - 0.25 * int(pos) * (1 if trip % 4 == 1 else -1)
            which = np.floor(along)
            packet = st["low"] & (np.abs(along - which - 0.5) < 0.33)
            rgb += paint[(which % 3).astype(int)] * (packet * alive * (0.45 + 0.25 * st["shake"]))[:, None]

    # --- one packet over the edge: it hangs, he thumps, it drops ------------------------------------------------
    colour = trip % 3
    if turn >= 2.5 and not stuck:
        if turn < 5:
            hang, tilt = 0.75 - 0.35 * (turn - 2.5) / 2.5 + 0.06 * st["shake"], 0.30 * st["swing"]
        else:
            hang, tilt = 0.40 - 3.2 * (turn - 5) ** 2, 0.0
        if hang < -1.0:
            if not st["falls"] or st["falls"][-1] != trip:
                st["falls"].append(trip)
                st["won"] = min(3, st["won"] + 1)
                st["bounce"] = 1.0
        else:
            one = st["posts"] & (x * side > 0) & (np.abs(y - hang + tilt * (x - 1.15 * side)) < 0.36)
            rgb *= (1 - one)[:, None]
            rgb += paint[colour] * (one * 1.1 * alive)[:, None]
            rgb += (one * 0.18 * alive)[:, None]

    # --- the tray, with what he's won so far ---------------------------------------------------------------------
    if not dark:
        cell = np.floor((x + 1.35) / CELL)
        slot = np.array([1, 0, 2])  # the middle fills first
        full = np.zeros(3)
        full[slot[: st["won"]]] = 1
        full = full[np.clip(cell, 0, 2).astype(int)]
        inside = np.abs((x + 1.35) / CELL - cell - 0.5) < 0.38
        hop = 0.6 + 0.4 * max(st["bounce"], st["shake"])
        rgb += paint[(cell + st["side_on"]).astype(int) % 3] * (st["tray"] * inside * full * hop * alive)[:, None]
        edge = st["tray"] & ~(inside & (full > 0)) & (y > -1.2)  # the lip of the tray
        rgb += c["coil"] * (edge * (0.10 + 0.6 * st["bounce"]) * alive)[:, None]

    # --- the packet that won't let go ----------------------------------------------------------------------------
    if stuck:
        px, turned = 1.1 * st["side_on"], 0.5 * st["swing"]
        dx, dy = (x - px) * st["side_on"], y - 0.95
        a, b = np.cos(turned) * dx + np.sin(turned) * dy, -np.sin(turned) * dx + np.cos(turned) * dy
        held = front & (np.abs(a) < 0.5) & (b < 0.42) & (b > -0.80 + 0.35 * st["swing"])
        rgb *= (1 - held)[:, None]
        rgb += c["coin"] * (held * alive * (0.65 + 0.35 * st["shake"]))[:, None]


def avalanche(f, rgb, st, c, paint, pos, alive, ear, beats):
    x, y = st["x"], st["y"]
    # Over it goes in one beat, rocks every two, and is let down again at the end
    goal = st["side_on"] * (0.42 + 0.18 * np.cos(np.pi * pos)) * (1.0 if pos < TIP - 3 else 0.0)
    st["lean"] += (goal - st["lean"]) * (1 - float(np.exp(-beats / 0.22)))
    st["fall"] += beats * (1.0 + 0.6 * ear.thump)
    co, si = np.cos(st["lean"]), np.sin(st["lean"])
    a, b = co * x + si * y, -si * x + co * y
    glow = np.where(st["front"], 1.0, 0.6) * alive
    fading = float(np.clip((TIP - pos) / 3, 0, 1))

    # The shelves, leaning, top and bottom running opposite ways as their coils spin
    way = np.where(b > 0, -1.0, 1.0)
    run = np.where(st["side"], st["u"], a) / CELL + st["fall"] * way
    which = np.floor(run)
    packet = (np.abs(run - which - 0.5) < 0.34) & ~st["post"]
    rgb += paint[(which % 3).astype(int)] * (packet * glow * fading * (0.75 + 0.25 * ear.thump))[:, None]

    # Down the posts
    lane = st["lane"]
    drop = y / CELL + st["fall"] * 1.25 + 0.37 * lane + 0.2 * st["side_on"] * x
    which = np.floor(drop)
    packet = st["post"] & (np.abs(drop - which - 0.5) < 0.34)
    rgb += paint[((which + lane) % 3).astype(int)] * (packet * glow * fading)[:, None]
    coin = st["post"] & ((y / 1.4 + st["fall"] * 1.9 + 0.5 * lane) % 1 < 0.10)
    rgb *= (1 - coin)[:, None]
    rgb += c["coin"] * (coin * glow * 1.2 * fading)[:, None]

    # And the heap, deepest on the side it's tipped to
    deep = -1.35 + 0.95 * min(1.0, pos / 10) * (0.75 + 0.35 * st["side_on"] * x / 1.35) * fading + 0.08 * ear.thump * fading
    pile = (st["u"] / 0.6 + 0.5 * (np.floor(y / 0.35) % 2))
    heap = (y < deep) & st["front"]
    rgb *= (1 - heap)[:, None]
    rgb += paint[((np.floor(pile) + 2 * np.floor(y / 0.35)) % 3).astype(int)] * (heap * (pile % 1 > 0.16) * glow * (0.7 + 0.3 * ear.thump))[:, None]
