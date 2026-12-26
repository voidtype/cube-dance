"""A chalk outline gets up. It starts flat on the floor square inside yellow crime-scene tape, one arm twitching on the
snare. Then it props itself on an elbow, up one front post. Then it stands: the front posts are its legs and arms,
the head is a block on the top front bar, and the head's mouth opens with every word of the rap.
From there it swaggers: a foot lifts and stamps on each beat, the arms swing the other way, and the snare is the
police photographer's flash in a different corner each time. Every eight bars the scene moves on: the strut, tape
wound round everything with a clean gap where the figure was, a quarrel between two of them, and the beacons."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Guess Whos Back", "artist": "Eminem", "bpm": 112.23, "seconds": 293}
SWATCHES = {"chalk": "#fff8ea", "tape": "#ffc400", "red": "#ff1626", "blue": "#1433ff", "flash": "#cfe4ff"}
CAMERAS = (7, 2, 3, 6, 5, 0, 1, 4)


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    at = Place(cube)
    front = z > 0.95
    post = (np.abs(x) > 0.96) & (np.abs(z) > 0.96)
    legs = [np.flatnonzero(front & post & (x * side > 0)) for side in (-1, 1)]
    far = [np.flatnonzero(~front & post & (x * side > 0)) for side in (-1, 1)]
    head = np.flatnonzero(front & (y > 0.96))
    floor = np.flatnonzero(front & (y < -0.96))
    # Chalk is a line round something, so the outside chords are the bright ones
    line = np.where((np.abs(x) > 1.2) | (np.abs(y) > 1.2), 1.0, 0.42).astype(np.float32)
    # Along the bars and up the posts, for the stripes on the tape
    run = np.where(post, y, np.where(np.abs(x) > 0.96, z, x)) + 0.9 * np.where(post, x + z, y)
    chalk = line * (0.68 + 0.32 * (cube.rng.random(cube.n) > 0.25))
    return {"hero": Hero("voice", 260, 1500), "score": Score(fade=False), "at": at, "x": x, "y": y, "z": z, "legs": legs,
            "far": far, "head": head, "floor": floor, "front": front, "post": post, "low": y < -0.96, "high": y > 0.96,
            "run": run.astype(np.float32), "chalk": chalk.astype(np.float32),
            "camera": [np.clip(1.5 - g / 0.42, 0, 1).astype(np.float32) for g in at.gaps.T],
            "step": 0, "since": 1.0, "arm": 0.0, "shot": 0.0, "where": 0, "scroll": 0.0, "tug": 0.0, "nod": 0.0,
            "mouth": 0.0, "stamp": 0.0, "up": 0.0, "count": 0, "look": 0.0, "wind": 0.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    y, x, chalk = st["y"], st["x"], st["chalk"]
    if f.discontinuity:
        st.update(count=0, up=0.0, shot=0.0)

    def ease(name, to, beats):
        st[name] += (to - st[name]) * (1 - np.exp(-step / beats))

    # --- what the sounds do ---------------------------------------------------------------
    st["since"] = min(1.0, st["since"] + step)
    st["stamp"] *= np.exp(-step / 0.35)
    st["shot"] *= np.exp(-step / 0.28)
    st["tug"] *= np.exp(-step / 0.4)
    if ear.beat:
        st["step"] += 1
        st["count"] += 1
        st["since"], st["stamp"] = 0.0, 1.0
    if ear.snap and st["shot"] < 0.3:
        st["shot"], st["arm"] = 1.0, 1.0
        st["where"] = (st["where"] + 1) % 8
    if ear.kick:
        st["tug"] = 1.0
    st["arm"] *= np.exp(-step / 0.5)
    ease("mouth", h.level if h.on else 0.0, 0.07)
    ease("look", 2 * h.pitch - 1 if h.on else 0.0, 0.8)
    if s.drop:
        st["count"] = max(st["count"], 32)
    later = bool(f.track and (f.track.progress or 0) > 0.15)
    count = st["count"] + 32 * later
    act = 0 if count < 16 else 1 if count < 32 else 2
    scene = (count - 32) // 32 % 4 if act == 2 else -1
    busy = 0.35 + 0.65 * float(np.clip(1.3 * s.drive, 0, 1))
    ease("up", (0.0, 0.52, 1.0)[act], 0.7 if act == 2 else 1.5)
    up = st["up"]
    st["scroll"] += step * (0.10 + 0.22 * ear.rumble) * (1 if scene != 1 else 1.6)
    st["wind"] += step / 16

    # --- the tape: yellow and black, always hard-edged ------------------------------------------
    stripes = (st["run"] / 0.52 - st["scroll"] * 2.2) % 1.0 < 0.62
    if scene == 1:
        # wound round the whole frame, except where the figure walks
        turn = (y / 1.25 + st["at"].around * 2 - st["wind"] * 2 + 0.05 * st["tug"]) % 1.0
        where = (turn < 0.50).astype(np.float32)
        strong = 0.95
    else:
        where = np.zeros(f.cube.n, np.float32)
        side = ~st["front"] & ~st["post"]
        if act == 0:
            where[st["high"] & ~st["post"]] = 1.0  # strung along the top, over the body
        elif act == 1:
            where[st["high"] & side | st["high"] & (x > 0) & ~st["post"]] = 1.0
        elif scene == 0:
            where[st["low"] & ~st["post"]] = 1.0  # it walks behind the tape
            where[st["high"] & side] = 0.7
        elif scene == 2:
            where[side] = 1.0
            where[st["front"] & ~st["post"] & (np.abs(x) < 0.30 + 0.14 * st["tug"])] = 1.0  # between the two of them
        else:
            where[st["low"] & ~st["post"]] = 0.8
        strong = 0.95
    tape = where * stripes * strong * (0.60 + 0.30 * st["tug"] + 0.15 * ear.rumble) * alive
    rgb += c["tape"] * tape[:, None]

    # --- the beacons turn on the back of the frame, and take over every fourth scene --------------
    if act == 2:
        beam = (st["at"].around - st["wind"] * (4 if scene == 3 else 2)) % 0.5
        lit = (beam < (0.14 if scene == 3 else 0.10)) & (st["post"] | st["high"])
        which = ((st["at"].around - st["wind"] * (4 if scene == 3 else 2)) % 1.0 < 0.5)[:, None]
        power = (1.0 if scene == 3 else 0.85) * np.where(st["front"], 0.75 if scene == 3 else 0.0, 1.0)
        rgb += np.where(which, c["red"], c["blue"]) * (lit * power * busy * alive)[:, None]

    # --- the photographer --------------------------------------------------------------------------
    corner = CAMERAS[st["where"]]
    rgb += c["flash"] * (st["camera"][corner] * st["shot"] ** 1.3 * busy * alive * 0.95)[:, None]

    if act == 2 and (count - 32) % 32 == 31:  # the last beat of every eight bars drops out, and only the head is left
        rgb *= 0.08
    # --- the figure -----------------------------------------------------------------------------------
    man = np.zeros(f.cube.n, np.float32)
    gap = np.zeros(f.cube.n, np.float32)  # keep the tape off its edges
    swing = st["since"] * (2 - st["since"])
    lift = np.sin(np.pi * min(1.0, st["since"] * 1.25)) if st["since"] < 0.8 else 0.0
    talk = 0.62 + 0.38 * st["mouth"]
    if act == 0:
        flat = st["low"]
        man[flat] = 0.8
        # one arm jerks up the right post with the snare
        i = st["legs"][1]
        man[i] = np.maximum(man[i], np.clip((-0.95 + 1.0 * st["arm"] - y[i]) / 0.04, 0, 1))
        # and the head end of it mumbles
        j = st["floor"]
        man[j] = np.where(np.abs(x[j] + 0.75) < 0.05 + 0.30 * st["mouth"], 0.0, 0.9)
    elif act == 1:
        man[st["floor"]] = 0.85
        i = st["legs"][0]
        man[i] = np.clip((-1.35 + 2.7 * up + 0.35 * st["arm"] - y[i]) / 0.04, 0, 1)
        j = st["legs"][1]
        man[j] = np.clip((-0.95 + 0.8 * st["arm"] - y[j]) / 0.04, 0, 1)
        k = st["head"]
        man[k] = (np.abs(np.abs(x[k] + 0.75) - 0.08 - 0.12 * st["mouth"]) < 0.10) * 1.0
    else:
        first = st["step"] % 2
        for side in (0, 1):
            swung = (side == first)
            foot = 0.62 * lift if swung else 0.0
            hip = 0.10 + 0.10 * (1 if swung else -1) * swing
            reach = 0.55 + (0.28 if swung else -0.22) * (2 * swing - 1) + (0.40 * st["arm"] if side == st["where"] % 2 else 0)
            power = 1.0 if scene != 2 else (1.0 if (st["count"] // 4) % 2 == side else 0.16)
            for group, strength in ((st["legs"][side], power), (st["far"][side], 0.0 if scene != 2 else 0.5 * power)):
                if not strength:
                    continue
                h_ = y[group]
                leg = (h_ > -1.36 + foot) & (h_ < hip - 0.04)
                arm = np.abs(h_ - reach) < 0.36
                man[group] = np.maximum(leg * 1.0, arm * 0.92) * strength * (0.8 + 0.2 * st["stamp"])
            # the shoe slides in along the floor bar as the foot comes down
            i = st["floor"]
            inward = 1.35 - x[i] * (1 if side else -1)
            shoe = (inward < (0.95 if not swung else 0.55 + 0.4 * swing)) & (inward > 0)
            man[i] = np.maximum(man[i], shoe * (0.0 if swung and lift > 0.35 else 1.0) * power)
        # the head nods from side to side, and talks
        k = st["head"]
        heads = ((-0.68, 1.0), (0.68, 1.0)) if scene == 2 else ((0.0, 1.0),)
        for n, (place, _) in enumerate(heads):
            mine = 1.0 if scene != 2 or (st["count"] // 4) % 2 == n else 0.25
            open_ = 0.03 + 0.27 * st["mouth"] * (mine > 0.5)
            middle = place + (0.16 if scene != 2 else 0.05) * (1 if first else -1) * swing + 0.10 * st["look"]
            off = np.abs(x[k] - middle)
            size = 0.42 if scene != 2 else 0.22
            man[k] = np.maximum(man[k], ((off > open_) & (off < open_ + size)) * talk * mine)
        gap[st["front"]] = 1.0 if scene == 1 else 0.0
    if act == 2 and scene == 1:  # tape everywhere but where it stood
        rgb *= (1 - np.clip(gap * (man > 0.05), 0, 1))[:, None]
    ghost = 0.35 if s.drive < 0.3 else 1.0
    if s.drive < 0.3 and act == 2:  # the beat stops: only the voice and a thin line are left
        rgb *= 0.35
    rgb *= (1 - 0.92 * (man > 0.05))[:, None]
    rgb += c["chalk"] * (man * chalk * (1 - 0.9 * (act == 2 and (count - 32) % 32 == 31) * (y < 0.9)) * alive * max(ghost, 0.75))[:, None]
