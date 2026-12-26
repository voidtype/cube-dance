"""The Amber Room, stolen in the war and never found. Carved panels of honey, cognac and treacle glow on the front
wall as if hundreds of candles stood behind them. One at a time they're turned edge-on to a gold sliver, slid along
into a black crate and gone, until only nail holes are left in grey plaster. Then dark, and a crack opens in one
crate: a fan of amber light swings out of it and throws the whole lost room back on the walls, trembling for as
long as the bass holds. Later a second crate cracks and the two fans cross. The next time the light falls from above."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Amber", "artist": "Tek Genesis", "bpm": 90.0, "seconds": 149}
SWATCHES = {"honey": "#ffb52e", "cognac": "#e8620c", "treacle": "#8c2204", "gilt": "#ffe6a0", "plaster": "#7d8ea3"}
FRONT = (2, 10, 0, 1)  # left post, ceiling, right post, floor: the front wall's four sides


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    walk = np.abs(p).argmin(axis=1)
    u = p[np.arange(cube.n), walk]
    third = np.clip(np.floor((u + 0.72) / 0.48), 0, 2).astype(int)
    panel = at.edge * 3 + third
    mid = (third - 1) * 0.48
    crate = np.asarray(cube.corners).copy()
    # The order they're taken in: never two neighbours running
    wall = [e * 3 + k for k in (1, 0, 2) for e in FRONT]
    rank = np.full(36, 99)
    rank[wall] = np.arange(12)
    tone = cube.rng.integers(0, 3, (36, 4))
    carved = np.clip(np.floor((u - mid + 0.24) / 0.12), 0, 3).astype(int)
    x, y, z = p.T
    fans = []  # how each light is seen from a crate: floor left, floor right, ceiling right, ceiling left
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        fans.append((np.arctan2(1 - sy * y, (1 - sx * x) + 0.8 * (1 - z)) / (np.pi / 2)).astype(np.float32))
    home = [crate & (z > 0) & (x * sx > 0) & (y * sy > 0) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    posts = [at.post & (z > 0) & (x * sx > 0) for sx in (-1, 1, 1, -1)]
    return {"hero": Hero("stab", 280, 1400), "score": Score(), "u": u, "off": (u - mid).astype(np.float32), "panel": panel,
            "rank": rank, "wall": wall, "edge": at.edge, "crate": crate, "front": z > 0.6, "tone": tone[panel, carved], "x": x, "y": y, "z": z,
            "far": (np.hypot(x + 1, y + 1) / 2 + 0.3 * (1 - z)).astype(np.float32), "fans": fans, "home": home, "posts": posts,
            "candle": (cube.rng.random(36) * 6.28).astype(np.float32), "taken": 0.0, "swing": 0.0, "open": 0.0,
            "lit": np.zeros(36, np.float32), "next": 0, "room": 0.0, "gild": 0.0, "odd": 0, "box": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats, off, panel = s.ear, f.dt / s.span, st["off"], st["panel"]
    if f.discontinuity:
        st.update(taken=0.0, room=0.0, open=0.0)
        st["lit"][:] = 0
    alive = min(1.0, 4 * f.energy)
    power = max(s.drive, s.storm)
    tones = np.stack((c["honey"], c["cognac"], c["cognac"] * 0.55 + c["treacle"] * 0.45))
    amber = tones[st["tone"]]
    back = s.drops > 0 and s.storm > 0.45  # the lost room is back
    st["room"] += (back - st["room"]) * (1 - np.exp(-beats / (0.06 if back else 1.5)))
    room = st["room"]
    st["odd"] ^= int(ear.beat)
    st["gild"] = 1.0 if ear.snap else st["gild"] * np.exp(-beats / 0.30)

    st["box"] = 1.0 if ear.kick else st["box"] * np.exp(-beats / 0.25)

    # Each note is a candle carried past the next panel
    if h.note:
        round_ = [e * 3 + k for e, k in ((2, 0), (2, 1), (2, 2), (10, 0), (10, 1), (10, 2), (0, 2), (0, 1), (0, 0), (1, 2), (1, 1), (1, 0))]
        st["lit"][round_[st["next"] % 12]] = 1.0
        st["next"] += 1
    st["lit"] *= np.exp(-beats / 0.7)
    flicker = 0.80 + 0.13 * np.sin(5.1 * f.t + st["candle"]) + 0.07 * np.sin(12.7 * f.t + 2.3 * st["candle"])

    # --- the theft ---------------------------------------------------------------------------
    if room < 0.98:
        st["taken"] = 0.0 if back else (st["taken"] + beats / (4 if s.span > 0.45 else 8)) % 15
        gone = st["taken"] - 1 - st["rank"]  # above 0 once somebody's hands are on it
        turn = np.clip(1 - gone * 1.6, 0, 1)[panel]  # it's turned edge-on...
        slide = np.clip(gone * 2 - 1.2, 0, 1.0)[panel]  # ...and slid into the crate
        width = 0.205 * turn
        whole = (np.abs(off) < width) & (turn > 0.08) & st["front"] & ~st["crate"]
        candle = (0.42 + 0.14 * ear.thump * power) * flicker[panel] + 0.5 * st["lit"][panel]
        rgb += amber * (whole * candle * (1 - room))[:, None]
        now = int(st["taken"] - 1)
        if st["taken"] > 1.2 and now < 12:
            edge, k = divmod(st["wall"][now], 3)
            far = np.clip((st["taken"] - 1 - now) * 2 - 1.2, 0, 1)
            sliver = (st["edge"] == edge) & (np.abs(st["u"] - (k - 1) * 0.48 - far * (1 - (k - 1) * 0.48)) < 0.04) & (far < 1)
            rgb *= (1 - sliver)[:, None]
            rgb += c["gilt"] * (sliver * (1 - room))[:, None]
        # The gilt mouldings on the panels that are still up catch the snare
        rim = (np.abs(np.abs(off) - 0.205) < 0.02) & (turn >= 1) & st["front"] & ~st["crate"]
        rgb += c["gilt"] * (rim * (0.25 + 0.75 * st["gild"]) * (1 - room))[:, None]
        # Nail holes, and grey plaster where a note goes looking for what hung there
        bare = (slide > 0.5) & st["front"] & ~st["crate"]
        nail = np.abs(np.abs(off) - 0.17) < 0.022
        rgb += c["plaster"] * (bare * (0.60 * nail + 0.45 * st["lit"][panel] + 0.22 * ear.thump * power) * (1 - room))[:, None]
        # The crates knock on the kick, and shine for a moment as a panel goes in
        packed = float(np.clip(1 - abs(st["taken"] % 1 - 0.95) * 5, 0, 1)) * (st["taken"] > 1)
        rgb += c["cognac"] * (st["crate"] * st["front"] * (0.45 * st["box"] * power + 0.4 * packed) * (1 - room))[:, None]

    # --- the crack ------------------------------------------------------------------------------
    if room > 0.02:
        scene, above = s.scene % 4, s.drops % 2 == 0
        level = max(ear.rumble, 0.85 * ear.thump)
        st["open"] += (level - st["open"]) * (1 - np.exp(-beats / (0.05 if level > st["open"] else 0.35)))
        opened = st["open"]
        shown = st["far"] < 0.25 + 2.2 * s.since  # the light has to reach the walls first
        # While the bass holds the panels tremble on their nails
        shake = 0.05 * opened * np.sin(41 * f.t + st["candle"] * 3)[panel]
        up = np.abs(off + shake) < 0.20
        if scene == 2:  # half the room, then the other half
            up &= (panel % 2) == st["odd"]
        plate = up & ~st["crate"] & shown
        st["swing"] += beats * (0.25 if scene != 3 else 0.5)
        fan = np.zeros(len(off), np.float32)
        ways = ((3, 2) if above else (0, 1)) if scene in (1, 3) else ((2,) if above else (0,))
        for i, k in enumerate(ways):
            aim = 0.5 + 0.40 * np.sin(np.pi * (st["swing"] + 0.5 * i))
            fan = np.maximum(fan, np.abs(st["fans"][k] - aim) < 0.13 + 0.17 * opened)
        ghost = st["front"] * (0.20 + 0.24 * opened)
        light = plate * (ghost + fan * (0.50 + 0.42 * opened) + 0.55 * st["front"] * st["lit"][panel])
        rgb += amber * (light * flicker[panel] * room)[:, None]
        # The snare runs along every gilt moulding on the front
        rim = (np.abs(np.abs(off) - 0.225) < 0.02) & st["front"] & ~st["crate"] & shown
        rgb += c["gilt"] * (rim * st["gild"] * room)[:, None]
        rgb += c["cognac"] * (st["crate"] * st["front"] * 0.6 * st["box"] * room)[:, None]  # every crate knocks
        # The crack itself: the crate blazes, and a hard bright line runs up its post
        for k in ways:
            blaze = float(np.clip(1.4 - s.since / 2, 0.35 + 0.65 * opened, 1))
            rgb[st["home"][k]] = c["gilt"] * (blaze * room)
            tall = np.abs(st["y"] - (1 if above else -1)) < 0.4 + 1.3 * max(opened * 0.6, float(np.exp(-s.since / 3)))
            line = st["posts"][k] & tall & (np.abs(st["x"]) > 0.86) & (st["z"] > 0.86)
            rgb += c["gilt"] * (line * blaze * room)[:, None]

    rgb *= alive * s.light
