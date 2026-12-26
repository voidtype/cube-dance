"""A crippled moonship. Its systems are ice-blue lines of data on the edges of the frame, and they fail one
by one: a red blink, then nothing, until there's one faint blue dot crossing behind a huge grey moon, out
of contact. When the weight lands the engine lights: a white-hot nose tears round the front with a long
orange burn behind it, as long as the bass is loud. The burn becomes a launch down the posts, an eclipse,
two ships that pass head on. After the real drop the ball below isn't grey any more. It's blue, it's
bigger every eight bars, and at the end it's what's left: home."""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, ball, inside, skin

API = 1
SONG = {"title": "Voyage XIII", "artist": "Grey Code", "bpm": 171.68, "seconds": 203}
SWATCHES = {"data": "#4fb4ff", "burn": "#ff6a00", "red": "#d81400", "white": "#fff2d8", "moon": "#9a9da6",
            "sea": "#0a5cff", "cloud": "#bfeaff"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    lap = np.where(np.abs(y) >= np.abs(x), np.where(y > 0, (x + 1) / 2, 2 + (1 - x) / 2),
                   np.where(x > 0, 1 + (1 - y) / 2, 3 + (y + 1) / 2)) / 4 % 1  # once round the front
    p = np.stack((x, y, z), 1)
    axis = np.abs(p).argmin(axis=1)
    front, back = z > 0.74, z < -0.74
    # the order they fail in: back, sides, and the four in front last
    ends = np.array([[p[at.edge == e, 2].mean(), p[at.edge == e, 1].mean(), p[at.edge == e, 0].mean()] for e in range(12)])
    fails = np.empty(12, int)
    fails[np.argsort(ends[:, 0] + 0.1 * ends[:, 1] + 0.05 * ends[:, 2])] = np.arange(12)
    pits = np.sin(5.1 * cube.xyz[:, 0] + 2 * np.sin(4.3 * cube.xyz[:, 1])) * np.sin(6.2 * cube.xyz[:, 1] + 1.7 * cube.xyz[:, 2])
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "lap": lap, "front": front, "back": back,
            "side": ~front & ~back, "along": p[np.arange(at.n), axis], "fail": fails[at.edge],
            "post": (np.abs(x) > 0.74) & (np.abs(z) > 0.74), "xyz": cube.xyz.astype(np.float32),
            "pits": (pits > 0.35).astype(np.float32), "sea": np.sin(3.1 * cube.xyz[:, 0] + 1.3 * np.sin(3 * cube.xyz[:, 1])) > 0.35,
            "near": np.where(front, 1.0, np.where(back, 0.45, 0.65)), "deep": (1 - z) / 2,
            "usual": 0.0, "over": 0.0, "lit": 99.0, "lits": 0, "burn": 0.0, "on": False,
            "ship": 0.0, "dot": 0.55, "scroll": 0.0, "orbit": 0.0, "kick": 0.0, "snare": 9.0, "size": 0.0,
            "alive": 12, "died": 9.0, "beats": 0, "push": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, dt / s.span
    if f.discontinuity:
        st.update(usual=0.0, over=0.0, lit=99.0, lits=0, burn=0.0, on=False, alive=12, beats=0, size=0.0)
    up = min(1.0, 5 * f.energy)
    close = float(np.clip((s.togo - 1) / 6, 0, 1))
    front, lap, near = st["front"], st["lap"], st["near"]
    if ear.beat:
        st["beats"] += 1
    if ear.kick:
        st["kick"] = 1.0
    st["kick"] *= np.exp(-b / 0.5)
    st["snare"] = 0.0 if ear.snap and st["snare"] > 0.7 else st["snare"] + b
    st["push"] += (h.level - st["push"]) * (1 - np.exp(-b / 0.15))

    # --- is the engine on? It lights when the song gets much heavier than it has been, or on the drop
    loud = ear._loud
    if s.drive > 0.5:
        st["usual"] = loud if st["usual"] == 0 else st["usual"] + (loud - st["usual"]) * (1 - np.exp(-dt / 10))
        st["over"] = st["over"] + dt if loud > 1.3 * st["usual"] and s.opened > 24 else 0.0
    go = s.drop or st["over"] > 0.2 and not st["on"]
    if go:
        st["on"], st["lit"], st["ship"], st["over"] = True, 0.0, 0.62, 0.0
        st["lits"] += 1
    if s.calm > 4 and st["lit"] > 8:
        st["on"] = False
    st["lit"] += b
    st["burn"] += (float(st["on"]) - st["burn"]) * (1 - np.exp(-b / (0.05 if st["on"] else 3)))
    burn, lit = st["burn"], st["lit"]
    scene = int(lit // 32) % 4 if st["on"] else 0
    home = s.drops > 0

    # --- the systems, failing edge by edge
    st["scroll"] += b * 0.25
    quiet = (1 - burn) * up
    working = 12 - min(8, s.opened // 12) if s.drive > 0.4 else 3 if not home else 0
    if working != st["alive"]:
        st["alive"], st["died"] = working, 0.0
    st["died"] += b
    if quiet > 0.02:
        okay = st["fail"] >= 12 - st["alive"]
        dash = ((st["along"] * 2.5 + st["scroll"] * np.where(g.edge % 2, 1, -1) * 2) % 1.0 < 0.52)
        surge = 0.36 + 0.55 * st["kick"] * s.drive
        rgb += c["data"] * (okay * dash * surge * near * quiet * close * (0.45 + 0.55 * s.drive))[:, None]
        if st["died"] < 2.5:
            gone = st["fail"] == 11 - st["alive"]
            rgb += c["red"] * (gone * (st["died"] % 1.0 < 0.5) * 0.9 * quiet * close)[:, None]
        if st["snare"] < 1 and s.drive > 0.4:  # a short circuit jumps out from the middle of each front edge
            arc = front * np.clip(1 - np.abs(np.abs(st["along"]) - st["snare"] * 1.1) / 0.16, 0, 1)
            rgb += c["cloud"] * (arc * 0.85 * quiet * close)[:, None]

    # --- the ball: a grey moon, and after the drop the Earth
    st["orbit"] += b * (0.022 if burn < 0.5 else 0.05)
    want = 1.0 if not home else 0.85 + 0.12 * min(4, int(s.since // 32))
    st["size"] += (want - st["size"]) * (1 - np.exp(-b / 6))
    swing = np.sin(st["orbit"] * np.pi)
    if home:
        there = np.array([0.35 * swing, -1.45, 1.25])
    elif scene == 1:
        there = np.array([1.5 * np.sin(st["orbit"] * 2 * np.pi), 0.9 * np.cos(st["orbit"] * 2 * np.pi), 1.25])
    else:
        there = np.array([1.15 * swing, -0.85, 1.25])
    d = ball(st["xyz"] - there.astype(np.float32), 1.12 * max(0.05, st["size"]))
    body = inside(d, 0.03)
    seen = up * (0.35 + 0.65 * close)
    if home:
        tone = np.where(st["sea"][:, None], c["cloud"] * 0.8, c["sea"])
        rgb *= (1 - body)[:, None]
        rgb += tone * (body * (0.50 + 0.25 * st["push"] * s.drive) * seen)[:, None] + c["cloud"] * (skin(d, 0.09) * 0.6 * seen)[:, None]
    else:
        shade = np.clip(0.75 + 0.6 * (st["xyz"][:, 0] - there[0]), 0.25, 1) * (1 - 0.6 * st["pits"])
        rgb *= (1 - body)[:, None]
        rgb += c["moon"] * (body * shade * (0.42 - 0.18 * burn) * seen + skin(d, 0.08) * 0.30 * seen)[:, None]
    clear = 1 - body

    # --- the burn
    if burn > 0.02:
        pace = 0.25 if scene != 3 else 0.125  # laps a beat
        st["ship"] = (st["ship"] + b * pace * (1.8 if lit < 2 else 1)) % 1.0
        ragged = 0.75 + 0.5 * g.grain
        flame = np.zeros(g.n)
        if lit < 2.0:
            length = 0.15 + 0.8 * np.sin(min(1.0, lit / 2) * np.pi / 2)
        else:
            length = 0.30 + 0.30 * st["push"] + 0.10 * st["kick"]
        if scene == 2:  # a launch: two fires down the front posts, out along the ground
            reach = (0.35 + 0.50 * st["push"] + 0.25 * st["kick"]) * ragged
            flame = np.clip(1.15 - (1 - g.up) / reach, 0, 1) * st["post"] * near
            wide = np.clip(st["snare"] * 1.3, 0, 1)
            smoke = (g.up < 0.13) * ((1 - np.abs(g.x)) < wide) * np.clip(1.5 - st["snare"], 0, 1) * near
            rgb += c["burn"] * (smoke * 0.75 * burn)[:, None]
            nose = (g.up > 0.87) * (front | st["side"]) * (0.35 + 0.65 * st["kick"]) * near
        else:
            ways = [(st["ship"], 1)] if scene != 3 else [(st["ship"], 1), (0.25 - st["ship"], -1)]
            nose = np.zeros(g.n)
            for where, way in ways:
                behind = (way * (where - lap)) % 1.0
                tail = length * (0.62 if scene == 3 else 1) * ragged
                flame = np.maximum(flame, np.clip(1 - behind / tail, 0, 1) * front)
                nose = np.maximum(nose, (behind < 0.055) * front)
                other = (way * (where + 0.5 - lap)) % 1.0  # its twin on the far side of the frame
                flame = np.maximum(flame, np.clip(1 - other / (0.7 * tail), 0, 1) * st["back"] * 0.55)
            if scene == 1:  # the moon comes between
                flame, nose = flame * clear, nose * clear
                rgb += c["white"] * (skin(d, 0.09) * front * 0.7 * burn)[:, None]
        heat = np.clip(flame * 1.6, 0, 1)[:, None]
        rgb *= (1 - 0.85 * np.clip(flame * 3, 0, 1) * burn)[:, None]
        rgb += (c["red"] * (1 - heat) + c["burn"] * heat) * ((flame > 0) * (0.30 + 0.75 * flame) * (0.75 + 0.35 * st["kick"]) * burn * close)[:, None]
        rgb += c["white"] * (nose * 1.0 * burn * close)[:, None]
        # the snare fires the side thrusters, from the crowd to the back
        if st["snare"] < 1.2:
            jet = np.clip(1 - np.abs(st["deep"] - st["snare"]) / 0.22, 0, 1) * st["side"]
            rgb += c["cloud"] * (jet * 0.85 * burn * close)[:, None]
        # and the kick shakes the four front corners
        rgb += c["burn"] * (g.corner * front * st["kick"] * 0.55 * burn * close)[:, None]
    rgb *= s.light

    # --- the one dot still talking
    st["dot"] = (st["dot"] + b / 24) % 1.0
    behind = (st["dot"] - lap) % 1.0
    ahead = np.minimum(behind, 1 - behind)
    speck = np.maximum(np.clip(1.4 - ahead / 0.022, 0, 1), 0.55 * np.clip(1 - behind / 0.10, 0, 1)) * front
    hidden = 1.0 if close < 1 or home else 0.25 + 0.75 * clear
    ping = 0.65 + 0.45 * st["push"]
    tone = c["burn"] * 0.5 + c["white"] * 0.5 if home else c["data"] * 0.75 + c["cloud"] * 0.25
    rgb += tone * (speck * hidden * ping * up * (1 - burn) * s.hero_light)[:, None]
