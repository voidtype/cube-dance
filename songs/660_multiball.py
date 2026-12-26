"""A pinball table standing on its end. Two red flippers lie along the bottom rail at the front, and on every kick one
of them snaps up its post and bats a steel-white ball round the frame. The corners are bumpers: whichever the ball
hits goes off and throws a ring down its edges, teal lamps blink in turn between them, and each stab adds amber to
the score along the roof. The ball gets faster the longer the drums play. The drop is multiball: six balls loose and
both flippers flapping. Then the ladders run up to a jackpot, the table goes TILT and lurches in amber with its
flippers dead, and the ball gets stuck between bumpers that take turns to blow.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Frenetica", "artist": "Wolfgang Gartner", "bpm": 130.0, "seconds": 459}
SWATCHES = {"steel": "#eef4ff", "red": "#ff1206", "amber": "#ffa000", "teal": "#00c9ad"}
# 0 multiball, 1 jackpot, 2 tilt, 3 stuck in the bumpers
FIRST, AGAIN = (0, 1, 3, 2), (0, 3, 2, 1)
LOOP = (1, 3, 7, 5)                              # the front corners in order: right is 4, up is 2, front is 1


def setup(cube):
    x, y, z = np.clip(cube.xyz / 1.3, -1, 1).astype(np.float32).T
    q = np.stack((x, y, z), 1)
    axis = np.abs(q).argmin(axis=1)
    q = q[np.arange(cube.n), axis]
    front = z > 0.8
    # Lamps: short lengths along every edge, odd and even
    lamp = np.floor((q + 1) * 4.5).astype(int) + axis
    gap = ((q + 1) * 4.5) % 1.0
    corner = (x > 0) * 4 + (y > 0) * 2 + (z > 0) * 1
    routes = {(a, a ^ bit): cube.route(a, a ^ bit) for a in range(8) for bit in (1, 2, 4)}
    balls = [{"a": LOOP[i % 4], "b": LOOP[(i + 1) % 4], "was": None, "hop": 0} for i in range(6)]
    return {"hero": Hero("stab"), "score": Score(), "x": x, "y": y, "z": z, "front": front, "right": (x > 0).astype(int), "wide": np.abs(x), "corner": corner,
            "off": 1 - np.abs(q), "lamp": lamp, "gap": (gap > 0.12) & (gap < 0.88), "routes": routes, "rng": cube.rng,
            "balls": balls, "clock": 0.0, "kick": 0.0, "snap": 0.0, "hit": 0.0, "points": 0.0, "shown": 0.0,
            "flip": np.zeros(2), "arm": 0, "bump": np.full(8, 9.0), "lean": 0.0, "goal": 0.5, "blink": 0}


def paint(rgb, colour, light):
    rgb += colour * light.astype(np.float32)[:, None]


def roll(rgb, st, c, ball, place, power, roam, trail=0.55):
    """Move one ball to its place in the beat, setting off the bumper at each corner, and draw it."""
    hop, u = int(np.floor(place)), np.float32(place % 1.0)
    if hop != ball["hop"]:
        ball["hop"] = hop
        here, last = ball["b"], ball["a"]
        ways = [here ^ bit for bit in (1, 2, 4) if here ^ bit != last]
        near = [w for w in ways if w & 1]
        if near and st["rng"].random() > roam:
            ways = near
        ball["was"], ball["a"], ball["b"] = (last, here), here, ways[int(st["rng"].integers(len(ways)))]
        st["bump"][here] = 0.0
    ids, far = st["routes"][ball["a"], ball["b"]]
    tail = np.clip(1 - (u - far) / trail, 0, 1) * (far <= u)
    rgb[ids] += c["steel"] * ((np.abs(far - u) < 0.11) * np.float32(1.3) + tail * 0.55).astype(np.float32)[:, None] * np.float32(power)
    if ball["was"] and u < trail:                       # the end of its trail is still on the edge before
        ids, far = st["routes"][ball["was"]]
        rgb[ids] += c["steel"] * (np.clip((far - 1 + trail - u) / trail, 0, 1) * np.float32(0.55 * power)).astype(np.float32)[:, None]


def flippers(rgb, st, c, power):
    """Red bats hinged in the two bottom corners: along the rail at rest, up the post when they flip."""
    up, wide = st["flip"].astype(np.float32)[st["right"]], st["wide"]
    rail = (st["y"] < -0.8) & (wide > 0.14 + 0.73 * up)
    post = (wide > 0.8) & (st["y"] < -1 + 1.25 * up)
    paint(rgb, c["red"], (rail | post) * st["front"] * (0.75 + 0.60 * up) * power)


def bumpers(rgb, st, c, power, reach, first, second):
    """A corner that's been hit: the lacing blazes and a ring runs out along its edges."""
    age = st["bump"][st["corner"]]
    glow = np.exp(-age / 0.45)
    ring = np.abs(st["off"] - reach * np.minimum(1, age / 0.6)) < 0.10
    depth = np.where(st["front"], 1.0, 0.75)
    paint(rgb, c[first], (st["off"] < 0.22) * glow * 1.2 * depth * power)
    paint(rgb, c[second], ring * (st["off"] > 0.2) * np.clip(1.5 - age * 1.3, 0, 1) * depth * power)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    b = 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st["bump"][:] = 9.0
        st["points"] = 0.0
    alive = min(1.0, 3 * f.energy)
    busy = s.drive > 0.4
    show = s.storm > 0.4 and s.drops > 0
    # The table keeps time with the beat it hears
    drift = (f.audio.beat - st["clock"] + 0.5) % 1.0 - 0.5
    st["clock"] += b + drift * (1 - np.exp(-b * 1.5))
    for name, slow in (("kick", 0.35), ("snap", 0.35), ("hit", 0.35)):
        st[name] *= np.exp(-b / slow)
    st["bump"] += b
    st["flip"] *= np.exp(-b / 0.28)
    if s.drop:
        st["bump"][:] = 0.0
        st["flip"][:] = 1.0
        st["points"] = 0.0
    if (s.ear.beat or s.ear.kick) and busy:
        if st["kick"] < 0.35:
            st["arm"] ^= 1
            st["blink"] += 1
            st["goal"] = -st["goal"]
            st["flip"][st["arm"]] = 1.0
            if show:
                st["flip"][:] = 1.0
        st["kick"] = 1.0
    if s.ear.snap and busy:
        st["snap"] = 1.0
    if h.note:
        st["hit"] = 1.0
        st["points"] += 1
    x, y, front = st["x"], st["y"], st["front"]
    odd = (st["lamp"] + st["blink"]) % 2 == 0

    if not show:
        # Lamps between the bumpers, taking turns; the ones on the sides only answer the snare
        base = 0.20 + 0.45 * st["kick"] if busy else 0.24 + 0.15 * st["hit"]
        paint(rgb, c["teal"], odd * st["gap"] * front * (y > -0.8) * base * alive)
        paint(rgb, c["teal"], ~odd * st["gap"] * ~front * (st["z"] > -0.8) * 0.75 * st["snap"] * alive)
        # The score fills the roof from the left, sixteen stabs to the roll-over
        st["shown"] += ((st["points"] % 17) / 16 - st["shown"]) * (1 - np.exp(-b / 0.15))
        score = (y > 0.8) * front * ((x + 1) / 2 < st["shown"])
        paint(rgb, c["amber"], score * (0.45 + 0.6 * st["hit"]) * alive)
        rate = (1 if s.opened < 64 else 2) if busy else 0.5
        flippers(rgb, st, c, alive * (1.0 if busy else 0.45))
        bumpers(rgb, st, c, alive, 0.7, "steel" if busy else "amber", "amber")
        rgb *= np.float32(s.light)
        roll(rgb, st, c, st["balls"][0], st["clock"] * rate, alive * s.hero_light, 0.10)
        if busy and s.opened >= 160:                   # a second ball once the table's hot
            roll(rgb, st, c, st["balls"][1], st["clock"] * rate + 0.5, alive * s.hero_light, 0.25)
        return

    scene = (AGAIN if s.drops % 2 == 0 else FIRST)[int(s.scene) % 4]
    if s.since < 16:
        scene = 0
    if scene == 0:                                     # six balls loose
        flippers(rgb, st, c, 1.1 * alive)
        paint(rgb, c["teal"], odd * st["gap"] * front * (y > -0.8) * (0.10 + 0.75 * st["kick"]) * alive)
        bumpers(rgb, st, c, alive, 0.9, "amber", "red")
        for i, ball in enumerate(st["balls"]):
            roll(rgb, st, c, ball, st["clock"] * 2 + i / 3, 1.1 * alive, 0.08 if i < 4 else 0.6, 0.28)
    elif scene == 1:                                   # the ladders light up both posts to the jackpot in the roof
        beat = st["clock"] % 4
        climb = np.where(np.abs(x) > 0.8, (y + 1) / 2, 1 + (1 - np.abs(x)) / 2) * (y > -0.8)
        level = np.float32(1.6 * min(1.0, beat / 3))
        rung = st["gap"] * front * (climb > 0.05)
        paint(rgb, c["amber"], rung * (climb < level) * (0.55 + 0.55 * st["kick"]) * alive)
        paint(rgb, c["steel"], rung * (np.abs(climb - level) < 0.12) * 1.2 * alive)
        won = np.exp(-(beat - 3) / 0.5) if beat >= 3 else 0.0
        paint(rgb, c["teal"], (y > 0.8) * (0.15 + 1.2 * won) * odd * alive)
        flippers(rgb, st, c, 1.1 * alive)
        for i in (0, 1):
            roll(rgb, st, c, st["balls"][i], st["clock"] * 2 + i / 2, alive, 0.5)
        bumpers(rgb, st, c, 0.8 * alive, 0.6, "red", "teal")
    elif scene == 2:                                   # TILT
        st["lean"] += (st["goal"] - st["lean"]) * (1 - np.exp(-b / 0.15))
        d = y - 1.7 * np.float32(st["lean"]) * x
        table = np.abs(d) < 0.42 + 0.22 * st["kick"]
        near = np.where(front, 1.0, 0.30 + 0.6 * st["snap"])
        blink = 0.80 + 0.20 * np.sin(st["clock"] * 4 * np.pi)
        paint(rgb, c["amber"], table * near * blink * (0.75 + 0.45 * st["kick"]) * alive)
        paint(rgb, c["red"], (np.abs(np.abs(d) - 0.85) < 0.12) * near * (0.4 + 0.8 * st["snap"]) * alive)
        side = (x * st["lean"] < 0) & (np.abs(x) > 0.8)   # the ball slides to the low side and hits it
        paint(rgb, c["steel"], side * front * (y < -0.55) * (0.4 + 0.8 * st["kick"]) * alive)
    else:                                              # stuck: the four front bumpers take turns, twice a beat
        turn = int(st["clock"] * 2)
        if turn != st["balls"][0]["hop"]:
            st["balls"][0]["hop"] = turn
            st["bump"][LOOP[turn * 3 % 4]] = 0.0
            st["bump"][LOOP[turn * 3 % 4] ^ 1] = 0.0
        age = st["bump"][st["corner"]]
        blast = np.clip((1.0 * np.minimum(1, age / 0.35) - st["off"]) * 20, 0, 1) * np.clip(1.4 - age, 0, 1)
        near = np.where(front, 1.0, 0.25)
        cross = (st["corner"] == 3) | (st["corner"] == 5) | (st["corner"] == 2) | (st["corner"] == 4)
        paint(rgb, c["red"], blast * cross * near * alive)
        paint(rgb, c["teal"], blast * ~cross * near * alive)
        bumpers(rgb, st, c, alive, 1.0, "steel", "steel")
        paint(rgb, c["amber"], odd * st["gap"] * ~front * (st["z"] > -0.8) * 0.8 * st["snap"] * alive)
    rgb *= np.float32(s.light)
