"""Two tunnel crews dig towards each other under a mountain. A rose lamp works in from the left wall and a blue
one from the right, along the rails, each kick and snare a blow that moves a lamp on and shakes the dark block of
rock between them. A lantern swings at each mouth with the melody. Now and then both stop and listen, and only a
glint of the other's hammer comes through the stone.

The drop is the breakthrough: everything black but one fist-sized hole, white hot. Then both colours pour through
it and come out on the other side, the rock falls away down the posts, and one straight lamplit bore is left with
rose carts running one way and blue the other. Each breakthrough leaves its bore on another edge, later there are
two, and then the tunnels run the other way through the hill. A long breakdown closes the rock again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "True Romance", "artist": "D-Bridge, Vegas", "bpm": 174.0, "seconds": 391}
SWATCHES = {"rose": "#ff2468", "blue": "#1a58ff", "lamp": "#ffe0a8", "rock": "#56606e"}


def setup(cube):
    at = Place(cube)
    axis = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    halls = []
    for k, along, across in ((0, at.x, at.z), (2, at.z, at.x)):  # tunnels from left to right, then front to back
        rails = np.flatnonzero(axis == k)
        ends = np.flatnonzero(axis != k)
        # each of the four headings is dug to its own depth
        heading = (at.y[rails] > 0) * 2 + (across[rails] > 0)
        bores = []
        for up, near in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
            on = (across * near > 0) & ((axis == 1) | (axis == k) & (at.y * up > 0))
            idx = np.flatnonzero(on)
            post, a, h = axis[idx] == 1, along[idx], at.y[idx] * up
            # the way through: up one post, along the bore, down the other, 0 to 6
            way = np.where(post, np.where(a < 0, 1 + h, 5 - h), 3 + a)
            bores.append((idx, way.astype(np.float32), ~post, a.astype(np.float32)))
        halls.append({"rails": rails, "a": along[rails].astype(np.float32), "heading": heading, "ends": ends,
                      "left": along[ends] < 0, "bores": bores,
                      # from the hole outwards: along the rail, then over the end wall
                      "far": (np.abs(along) + np.where(axis != k, 0.6 * (1 - at.y), 0)).astype(np.float32),
                      "right": along > 0, "posts": np.flatnonzero(axis == 1), "pleft": along[axis == 1] < 0})
    return {"at": at, "halls": halls, "hero": Hero("lead", 322, 1060), "score": Score(), "depth": np.array([0.12, 0.12]),
            "shown": np.array([0.12, 0.12]), "blow": np.zeros(2), "jolt": 0.0, "side": 0, "lantern": np.zeros(2),
            "swing": 0.0, "storm": False, "since": 999.0, "through": 0, "loud": 0.0, "usual": 0.0, "peak": 0.0,
            "heard": 0.0, "low": 0.0, "gone": 0.0, "full": 0.0, "carts": [], "string": 0, "glow": np.zeros(5)}


def weight(f, S, s, beats, hit):
    """True on the frame the rock gives way: the full weight arrives, or comes back after a gap."""
    if f.discontinuity:
        S["loud"] = S["usual"] = S["peak"] = S["heard"] = S["low"] = S["gone"] = S["full"] = 0.0
        S["storm"], S["since"], S["through"], S["carts"] = False, 999.0, 0, []
        S["depth"][:] = 0.12
    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.2 * f.energy
    S["heard"] += beats * (now > 0.004)
    S["loud"] += (now - S["loud"]) * (1 - np.exp(-beats / 0.9))
    S["usual"] += (now - S["usual"]) * (1 - np.exp(-beats / (1.0 if S["heard"] < 6 else 14.0)))
    S["peak"] = max(S["peak"] * np.exp(-beats / 700), S["usual"])
    S["since"] = min(999.0, S["since"] + beats)
    weak = S["loud"] < 0.72 * S["peak"]
    S["low"] = S["low"] + beats if weak else S["low"] if S["low"] > 2.5 else 0.0
    S["gone"] = S["gone"] + beats if weak else 0.0
    jump = not S["storm"] and S["heard"] > 24 and S["loud"] > max(1.9 * S["usual"], 0.6 * S["peak"])
    back = S["storm"] and S["low"] > 2.5 and S["loud"] > 0.9 * S["peak"] and hit
    event = bool(s.drop or S["since"] > 16 and (jump or back))
    if event:
        S["storm"], S["since"], S["low"], S["gone"], S["carts"] = True, 0.0, 0.0, 0.0, []
        S["through"] += 1
    elif S["storm"] and S["gone"] > 16:  # the rock closes again
        S["storm"] = False
        S["depth"][:] = S["shown"][:] = 0.12
    S["full"] = S["full"] + beats if not S["storm"] and S["loud"] > 0.15 else 0.0
    if S["full"] > 8:
        S["storm"], S["since"], S["through"] = True, 32.0, max(1, S["through"])
    return event


def render(f, rgb):
    S, c, at = f.state, f.colour, f.state["at"]
    h = S["hero"]
    s = S["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    weight(f, S, s, beats, ear.kick or ear.beat)
    since, storm = S["since"], S["storm"]
    S["blow"] *= np.exp(-beats / 0.5)
    S["jolt"] *= np.exp(-beats / 0.35)
    S["lantern"] *= np.exp(-beats / 1.4)
    S["glow"] *= np.exp(-beats / 0.8)
    S["swing"] += beats * np.pi / 4
    if h.note:
        S["side"] ^= 1
        S["lantern"][S["side"]] = 1.0
        S["string"] = (S["string"] + 2) % 5  # the next lamp on the string
        S["glow"][S["string"]] = 1.0

    if not storm:
        H = S["halls"][0]
        listening = ear.beats % 32 >= 27
        for side, hit in ((0, ear.kick), (1, ear.snap)):
            if hit:
                S["blow"][side] = S["jolt"] = 1.0
                if not listening:  # slower and slower as the rock gets harder
                    S["depth"][side] += (0.88 - S["depth"][side]) * 0.022
        S["shown"] += (S["depth"] - S["shown"]) * (1 - np.exp(-beats / 0.12))
        rails, a = H["rails"], H["a"]
        left = a < 0
        lag = np.array([0.72, 0.9, 0.82, 1.0], np.float32)[H["heading"]]
        depth = np.where(left, S["shown"][0], S["shown"][1]) * lag
        inside = 1 - np.abs(a)  # how far in from the mouth
        blow = np.where(left, S["blow"][0], S["blow"][1])
        face = (inside < depth) & (inside > depth - 0.13)
        props = (inside < depth - 0.13) & ((inside * 7) % 1.0 < 0.28)
        hush = 0.35 if listening else 1.0
        light = face * (0.42 + 0.75 * blow) * hush + props * 0.20
        tone = np.where(left[:, None], c["rose"], c["blue"])
        rgb[rails] += tone * (light * alive)[:, None]
        rgb[rails] += c["lamp"] * (face * blow * 0.55 * hush * alive)[:, None]
        # The rock, a dull block that jumps a little at every blow
        shake = 0.05 * S["jolt"] * np.sin(70 * S["jolt"])
        stone = (inside > depth + 0.10 + shake) & (((a + shake) * 11 + at.lane[rails] * 3) % 1.0 < 0.22)
        rgb[rails] += c["rock"] * (stone * alive * (0.36 + (0.75 if listening else 0.25) * S["jolt"]))[:, None]
        rgb *= s.light
        # The lanterns at the mouths
        posts, first = H["posts"], H["pleft"]
        for side in (0, 1):
            hang = 0.30 * np.sin(S["swing"] + np.pi * side)
            lamp = (np.abs(at.y[posts] - hang) < 0.13 + 0.12 * S["lantern"][side]) & (first == (side == 0))
            tone = c["rose"] if side == 0 else c["blue"]
            power = (0.16 + 0.75 * S["lantern"][side]) * alive * s.hero_light
            rgb[posts] += (tone + 0.35 * c["lamp"] * S["lantern"][side]) * (lamp * power)[:, None]
        return

    block = int(since // 32)
    H = S["halls"][block // 2 % 2 if since >= 8 else 0]
    if since < 8:
        # --- the breakthrough -------------------------------------------------------------
        rails, a = H["rails"], H["a"]
        fist = (np.abs(a) < 0.13 + 0.05 * ear.thump) * np.exp(-max(0.0, since - 3) / 1.0)
        front = max(0.0, since - 0.35) / 0.65
        far = H["far"]
        # They pour until the fourth beat. Then the last of it drops away with the stone.
        level = 1.2 - 2.4 * float(np.clip((since - 4) / 2.6, 0, 1)) ** 1.6
        wet = np.flatnonzero((far < front) & (at.y < level))
        surge = 0.40 + 0.60 * np.square(np.sin(np.float32(1.5 * np.pi) * (far[wet] - np.float32(since))))
        # rose came from the left, so now it runs out on the right
        rgb[wet] += np.where(H["right"][wet][:, None], c["rose"], c["blue"]) * surge[:, None]
        rgb[rails] += c["lamp"] * (fist * 1.2)[:, None]
        if since > 3.6:  # lumps of rock going down the posts
            posts = H["posts"]
            drop = level + 0.5 * (at.lane[posts] - 0.3)
            lump = np.abs(at.y[posts] - drop) < 0.09
            rgb[posts] += c["lamp"] * (lump * 0.7)[:, None]
        come = np.clip((since - 5.5) / 1.5, 0, 1)
    else:
        come = 1.0
    if come <= 0:
        return

    # --- the bore, and the carts in it --------------------------------------------------------
    pick = S["through"] - 1 + block
    bores = [H["bores"][pick % 2 * 2]]
    if block > 0:
        bores.append(H["bores"][pick % 2 * 2 + 1])  # the one right across the hill
    if since > 6:
        if ear.kick:
            S["carts"].append([0.0, 0])
        if ear.snap:
            S["carts"].append([0.0, 1])
    for cart in S["carts"]:
        cart[0] += beats * 2.4
    S["carts"] = [x for x in S["carts"] if x[0] < 7.5][-8:]
    for idx, way, rail, a in bores:
        dig = np.abs(a) < come
        rgb[idx] += c["lamp"] * (rail * dig * (0.15 + 0.16 * ear.rumble) * alive)[:, None]
        for kind, tone in ((0, c["rose"]), (1, c["blue"])):
            load = np.zeros(len(idx), np.float32)
            for went, which in S["carts"]:
                if which == kind:
                    behind = went - (way if kind == 0 else 6 - way)
                    # a hard block with a short glow dragged after it
                    load += (behind > 0) * np.where(behind < 0.55, 1.0, np.clip(0.5 - 0.6 * (behind - 0.55), 0, 1)).astype(np.float32)
            rgb[idx] += tone * load[:, None]
        rgb[idx] *= s.light
        # the string of lamps down the bore, one for every note
        slot = np.clip(((a + 1) * 2.5).astype(int), 0, 4)
        bulb = rail & (np.abs((a + 1) * 2.5 % 1.0 - 0.5) < 0.24) & dig
        rgb[idx] += c["lamp"] * (bulb * (0.28 + 0.95 * S["glow"][slot]) * alive * s.hero_light)[:, None]
