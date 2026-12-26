"""Bad Boy: a hockey player who lives in the penalty box.

The bottom of the cube is a rink: scratched white ice with a red line and two blue ones. In a glass pen on
the front right corner a scarlet block paces, and bangs the boards whenever the singer opens his mouth. Amber
blocks along the top front count his time away. While the drums play, two blue shirts skate about and
taunt him. At the drop the door bangs open and he is out: long scarlet slashes carve round the front of the
frame, throwing ice up every corner he turns. Then he flattens people, end to end, a bang every other beat;
spins on one skate, a tilted red ring round the whole rink; and takes his bow with both arms up under
the goal light until the whistle goes and the glass shuts on him for a moment.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bad Boy - Back Again", "artist": "Danny Byrd", "bpm": 175, "seconds": 294}
SWATCHES = {"scarlet": "#ff1420", "ice": "#c4e6ff", "blue": "#1048ff", "amber": "#ff9a10", "white": "#ffffff"}


def loop(a, b):
    """Once round a square, 0 to 4: along the bottom, up the right, back along the top, down the left."""
    side = np.argmax(np.stack((-b, a, b, -a)), axis=0)
    along = np.stack((a, b, -a, -b))[side, np.arange(len(a))]
    return ((side + (along + 1) / 2) % 4).astype(np.float32)


def setup(cube):
    at = Place(cube)
    rng = np.random.default_rng(99)
    front = at.z > 0.84
    depth = ((1 - at.z) / 2).astype(np.float32)
    long = np.where(at.post, at.y, np.where(at.x**2 > at.z**2, at.z, at.x))
    chip = rng.random((40, 61))[((long + 1.1) * 14).astype(int) % 40, at.run % 61].astype(np.float32)
    floor = at.y < -0.84
    # the pen is the lower half of the front right post and the ice next to it
    pen = (at.x > 0.2) & (at.z > 0.2) & (at.y < 0.12)
    walk = np.where(at.y < -0.86, at.x - 1, at.y + 1)  # -0.8 on the ice to 1.1 up the post
    return {"hero": Hero("voice", 300, 1400), "score": Score(), "at": at, "front": front, "depth": depth,
            "u": loop(at.x, at.y),
            "lag": loop(at.x, at.y) + np.where(np.abs(at.z) < 0.84, 0.8 * depth, 0).astype(np.float32), "chip": chip, "floor": floor, "roof": at.y > 0.84, "pen": pen, "walk": walk,
            "glass": pen & ((np.abs(at.x - 0.27) < 0.07) | (np.abs(at.z - 0.27) < 0.07) | (np.abs(at.y - 0.05) < 0.07)),
            "back": at.z < -0.84, "head": 1.0, "bang": 0.0, "pace": 0.0, "n": 0, "door": 0.0,
            "spray": np.zeros(4), "shirts": np.array([2.5, 3.5]), "to": np.array([2.5, 3.5]),
            "turn": 0.0, "hit": 0.0, "side": 1, "age": 0.0, "kick": 0.0}


def render(f, rgb):
    st, c, h, at = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    u, front, chip, y = st["u"], st["front"], st["chip"], at.y
    alive = 0.4 + 0.6 * min(1.0, 3 * f.energy)
    held = 0.2 + 0.8 * np.clip((s.togo - 1) / 9, 0, 1)
    out = s.storm > 0.5 or (s.drops > 0 and s.drive > 0.75)

    # --- what's heard ---
    for name, slow in (("bang", 0.6), ("door", 1.2), ("hit", 0.9), ("kick", 0.5)):
        st[name] *= np.exp(-beats / slow)
    st["spray"] *= np.exp(-beats / 0.9)
    st["age"] += beats
    if s.drop:
        st["door"], st["head"], st["n"], st["age"] = 1.0, 1.0, 0, 0.0
        st["spray"][1] = 1.2
    if h.note:
        st["bang"] = 1.0
    if ear.beat:
        st["n"] += 1
        st["kick"] = 1.0
        if st["n"] % 2 == 0:
            st["to"] = st["to"] + np.where(f.cube.rng.random(2) > 0.35, 1, -1)
            st["hit"], st["side"] = 1.0, -st["side"]
    n = st["n"]
    st["shirts"] += (st["to"] - st["shirts"]) * (1 - np.exp(-beats / 0.22))
    scene = s.scene % 4 if s.drops < 2 else (2, 0, 1, 3)[s.scene % 4]
    if s.since < 8:
        scene = 0
    whistle = out and scene == 3 and n % 32 >= 28
    if whistle:
        scene = -1

    # --- the ice ---
    ice = st["floor"] & (at.lane < 0.55)
    rough = 0.55 + 0.45 * chip
    ripple = np.clip(1 - np.abs(np.abs(at.x) - 1.15 * (1 - st["kick"])) / 0.16, 0, 1) * st["kick"] * s.drive
    rgb += c["ice"] * (ice * ((0.5 if out else 0.30) * rough + 0.6 * ripple) * alive * held)[:, None]
    rail = st["floor"] & (st["front"] | st["back"])
    line = rail & (np.abs(at.x) < 0.07)
    blues = rail & (np.abs(np.abs(at.x) - 0.42) < 0.05)
    rgb[line] = c["scarlet"] * 0.8 * held
    rgb[blues] = c["blue"] * 0.9 * held

    # --- the blue shirts, a pair of blocks shoved round the front and back ---
    if s.drive > 0.4 or out:
        for place in st["shirts"]:
            gap = np.abs((u - place + 2) % 4 - 2)
            body = np.clip((0.17 - gap) * 25, 0, 1) * (front * 1.0 + st["back"] * 0.6)
            rgb += c["blue"] * (body * (0.75 + 0.35 * st["kick"]) * max(s.drive, 0.4) * held)[:, None]

    if not out or whistle:
        # --- in the pen, with the clock running ---
        left = int(np.ceil(s.togo / 4)) if s.togo < 32 else 8 - (n // 4) % 8
        slot = (at.x + 0.84) / 1.68 * 8
        clock = st["roof"] & front & (np.abs(at.x) < 0.84) & (slot % 1 > 0.18) & (slot < left)
        tick = 0.55 + 0.35 * st["kick"] * (slot > left - 1)
        rgb += c["amber"] * (clock * tick * alive)[:, None]
        glass = 0.22 + 0.75 * st["bang"] + 0.6 * whistle
        rgb += c["ice"] * (st["glass"] * glass * alive)[:, None]
        rgb += c["scarlet"] * (st["pen"] * 0.17 * alive)[:, None]
        # the far posts answer the drums, so the rink is never still
        if s.drive > 0.4:
            step = (n % 4 + 0.5) / 4 * 2 - 1
            board = at.post & (at.x < 0) & (np.abs(y - step) < 0.22)
            rgb += c["ice"] * (board * (0.2 + 0.7 * st["kick"]) * s.drive * held)[:, None]
            banner = st["roof"] & ~front & (chip > 0.55)
            rgb += c["amber"] * (banner * (0.16 + 0.35 * st["hit"]) * s.drive * held)[:, None]
        rgb *= s.light
        st["pace"] += beats * (0.25 + 0.25 * (s.drive > 0.5) + 0.35 * st["bang"])
        there = abs(st["pace"] % 2 - 1) * 1.6 - 0.62
        gap = np.abs(st["walk"] - there)
        man = np.clip((0.21 + 0.10 * st["bang"] - gap) * 22, 0, 1) * st["pen"]
        rgb *= (1 - man)[:, None]
        rgb += c["scarlet"] * (man * (0.85 + 0.3 * h.shine) * s.hero_light)[:, None]
        rgb += c["white"] * (man * 0.45 * st["bang"] * s.hero_light)[:, None]
    else:
        # --- out ---
        glow = 0.9 + 0.3 * h.shine
        red = np.zeros(f.cube.n, np.float32)
        white = np.zeros(f.cube.n, np.float32)
        if scene == 0:       # carving: two strokes a bar, long and short
            was = st["head"]
            st["head"] += beats * (0.45 + 0.95 * st["kick"])
            if int(was) != int(st["head"]):
                st["spray"][int(st["head"]) % 4] = 1.0
            for off, much in ((0.0, 1.0), (2.0, 0.9)):
                behind = (st["head"] + off - st["lag"]) % 4   # it cuts away down the sides too
                tail = 0.88 + 0.2 * st["bang"]
                cut = np.clip((tail - behind) * 6, 0, 1) * (0.45 + 0.65 * np.clip(1 - behind / tail, 0, 1))
                red += cut * much * np.where(front, 1.0, 0.6)
                white += np.clip((0.13 - behind) * 25, 0, 1) * much * front
        elif scene == 1:     # flattening people: along the top and bottom, then the post goes
            go = np.clip(st["age"] % 2, 0, 2)
            way = 1 if int(st["age"] // 2) % 2 else -1
            x = at.x * way
            run = -1.1 + 2.2 * min(1.0, go * 1.05) ** 1.6
            bar = (front | st["back"]) & ~at.post
            behind = run - x
            red += bar * (behind > 0) * np.clip(1.1 - behind / 1.5, 0, 1) * np.clip(2.0 - go, 0, 1) * (0.5 + 0.5 * front)
            if go > 0.92:
                gone = go - 0.92
                smash = np.clip((0.35 + 1.6 * gone - np.abs(y)) * 10, 0, 1) * (chip > 0.2 + 0.6 * gone)
                wall = at.post & (x > 0.8)
                red += wall * smash * (1.1 - 0.6 * gone)
                white += wall * smash * (chip > 0.72) * (1.2 - gone)
                shove = (~at.post) & (x > 0.84) & (np.abs(st["depth"] - gone * 0.9) < 0.12)
                rgb += c["blue"] * (shove * 1.0)[:, None]
        elif scene == 2:     # spinning on one skate
            st["turn"] += beats * np.pi / 4 * (0.6 + 0.8 * st["kick"])
            tilt = 0.62 * (at.x * np.cos(st["turn"]) + at.z * np.sin(st["turn"]))
            lift = 0.35 * np.sin(st["turn"] * 0.5)
            red += np.clip((0.27 + 0.10 * st["kick"] - np.abs(y - tilt - lift)) * 14, 0, 1)
            other = np.abs(y + tilt + lift)
            rgb += c["ice"] * (np.clip((0.09 - other) * 25, 0, 1) * 0.85)[:, None]
        elif scene == 3:     # both arms up under the goal light
            up = -1 + 2.1 * np.clip((st["age"] % 2) * 1.5, 0, 1)
            arms = at.post & (y < up) & (y > up - 1.5)
            red += arms * np.where(at.z > 0, 1.0, 0.5)
            white += at.post * front * np.clip((0.12 - np.abs(y - up + 0.1)) * 25, 0, 1)
            spin = (at.around - st["age"] / 8) * 2 % 1
            rgb += c["amber"] * (st["roof"] * (spin < 0.42) * (0.85 - 0.8 * spin))[:, None]
        # ice thrown off each corner, up the posts and away down the sides
        for k in range(4):
            much = st["spray"][k]
            if much > 0.05:
                gap = np.abs((u - k + 2) % 4 - 2)
                far = np.where(front, gap, st["depth"] * 1.3 + gap * 2)
                fly = np.clip((1.05 * (1.15 - much) + 0.15 - far) * 9, 0, 1) * (chip > 0.62)
                rgb += c["ice"] * (fly * much * 0.9)[:, None]
        if st["door"] > 0.05:   # the pen flies apart
            shard = st["pen"] & (chip > 0.35)
            white += shard * st["door"]
        red = np.minimum(red, 1.3)
        rgb *= (1 - 0.85 * np.minimum(red, 1))[:, None]
        rgb *= s.light
        rgb += c["scarlet"] * (red * glow * s.hero_light)[:, None]
        rgb += c["white"] * (white * 0.9 * s.hero_light)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
