"""The woodpecker toy on its pole. In the quiet parts one front post is a thin birch rod with a red-headed bird clinging to it that
rattles down in jerks, tipping one way and the other, until it reaches the bottom with a green click and the toy is
turned over. Later a second toy joins on the other front post, going up. When the beat
is in, gravity goes: every post has a bird, some rattling up while others rattle down, two on each pole passing
through each other, and the pine-green frame answers up, down, up, down: top square, then bottom square."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Up & Down", "artist": "Shiba San", "bpm": 124, "seconds": 348}
SWATCHES = {"birch": "#ffd9a0", "head": "#ff1408", "pine": "#00c86a", "white": "#fff6e8"}
WAY = (1, -1, -1, 1)  # front left, front right, back left, back right


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    at = Place(cube)
    post = (np.abs(x) > 0.93) & (np.abs(z) > 0.93)
    which = np.where(z > 0, 0, 2) + (x > 0)
    # Left or right on its own pole, to tip the bird, and the inner strips for the rod
    lean = (x - np.sign(x) * 1.15) / 0.2 * np.where(z > 0, 1, -1)
    rod = post & (np.abs(x) < 1.0)
    rail = ~post
    return {"hero": Hero("voice"), "score": Score(), "at": at, "post": post, "which": which, "lean": lean, "rod": rod,
            "rail": rail, "tall": (y + 1.35) / 2.7, "top": rail & (y > 0), "low": rail & (y < 0), "x": x, "z": z,
            "end": np.abs(y) > 0.93, "t": 0.0, "hit": np.zeros(2), "peck": 0.0, "crowd": 0.0, "wide": 0.0, "shock": 9.0,
            "tap": -1, "up": 0.0, "loud": 0.0, "most": 0.28, "duo": 0.0, "quiet": 0.0, "since": 999.0}


def jerk(t):
    """Four quick slips a beat, each one a drop and a stop."""
    n = np.floor(t * 4)
    return (n + min(1.0, (t * 4 - n) * 2.6)) / 4


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["hit"][:] = 0
        st.update(shock=9.0, crowd=0.0, since=999.0, quiet=0.0)
    if f.energy > 0.04:
        st["t"] += beats
    if ear.beat:
        st["t"] += 0.6 * (round(st["t"]) - st["t"])
    t, tall = st["t"], st["tall"]
    alive = min(1.0, 3 * f.energy)
    # How loud it is next to a full-weight beat, so a long quiet intro isn't taken for the real thing
    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean())) if wave is not None and len(wave) else 0.3 * f.energy
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-dt / 0.2))
    st["most"] = max(st["loud"], 0.28, st["most"] * np.exp(-dt / 200))
    full = float(np.clip((st["loud"] / st["most"] - 0.42) / 0.25, 0, 1))
    st["since"] += beats
    st["up"] = st["up"] + beats if full > 0.9 else 0.0
    st["quiet"] = st["quiet"] + beats if full < 0.5 else max(0.0, st["quiet"] - 2 * beats)
    if s.drop or st["quiet"] > 6 and st["up"] > 0.7 and ear.beat:
        if st["since"] > 16:
            st["since"], st["shock"] = 0.0, 0.0
        st["quiet"] = 0.0
    st["shock"] += beats
    st["crowd"] += (full - st["crowd"]) * (1 - np.exp(-beats / (0.3 if full > st["crowd"] else 1.0)))
    crowd = st["crowd"]
    scene = int(st["since"] // 32) % 3 if st["since"] < 900 else int(t // 32) % 3

    # Up, down: the kick lights the top square, then the bottom one
    st["hit"] *= np.exp(-beats / 0.75)
    if ear.beat:
        st["hit"][int(round(t)) % 2] = 1.0
    st["peck"] = 1.0 if int(t * 4) != st["tap"] else st["peck"] * np.exp(-beats / 0.12)
    st["tap"] = int(t * 4)
    up, down = st["hit"]
    # The middle of each side lights first and the light runs out to the posts
    along = np.where(np.abs(st["z"]) > 0.93, np.abs(st["x"]), np.abs(st["z"])) / 1.35
    for part, hit in ((st["top"], up), (st["low"], down)):
        reach = 1.25 - hit
        ring = part * (np.abs(along - 0.9 * reach) < 0.27) * (0.35 + 0.65 * hit) * (hit > 0.12)
        rgb += c["pine"] * (ring * crowd * alive * 0.95)[:, None]
    # The clap clicks both ends of the poles
    rgb += c["white"] * (st["end"] * st["post"] * ear.crack * crowd * alive * 0.55)[:, None]

    # The poles and the birds
    lap = 8.0 if crowd < 0.5 else 4.0
    j = jerk(t) / lap
    tip = (1 if int(t * 4) % 2 else -1) * (0.035 + 0.05 * st["peck"])
    want = 1.0 if t > 32 or st["since"] < 900 else 0.0
    st["duo"] += (want - st["duo"]) * (1 - np.exp(-beats / 0.5))
    landed = (t % lap) - 0.8 * lap  # beats since the bird reached the end of its pole
    if crowd < 0.5 and 0 <= landed < 1.6:
        run = np.abs(st["x"] + 1.1 - 1.5 * landed) < 0.32
        rgb += c["pine"] * (st["low"] * (st["z"] > 0.93) * run * (1 - landed / 1.6) * alive)[:, None]
        run = np.abs(st["x"] - 1.1 + 1.5 * landed) < 0.32
        rgb += c["pine"] * (st["top"] * (st["z"] > 0.93) * run * (1 - landed / 1.6) * alive * st["duo"])[:, None]
    for p in range(4):
        there = 1.0 if p == 0 else max(crowd, st["duo"]) if p == 1 else crowd
        if there < 0.02:
            continue
        mine = st["post"] & (st["which"] == p)
        lane, lean = tall[mine], st["lean"][mine]
        glow = np.zeros((len(lane), 3), np.float32)
        glow += c["birch"] * (st["rod"][mine] * (0.30 + 0.12 * crowd))[:, None]
        birds = 1 if crowd < 0.5 else 2
        for b in range(birds):
            way = -1 if crowd < 0.5 else WAY[p] * (1 if b == 0 else -1)
            if scene == 1 and birds == 2:  # everyone together: all up, then all down
                way = 1 if int(t // lap) % 2 == 0 else -1
            q = (j + 0.5 * b * (scene != 1) + (0.25 * p if scene == 2 else 0) + 0.12 * b * (scene == 1)) % 1.0
            y0 = (q if way > 0 else 1 - q) * 0.86 + 0.07
            if birds == 1:
                y0 = 0.93 - 0.86 * min(1.0, q * 1.25)  # and a rest at the end
                y0 = 1 - y0 if p == 1 else y0
                way = 1 if p == 1 else -1
            d = lane - y0 - tip * lean
            size = 0.085 + 0.02 * crowd
            body = np.abs(d) < size
            head = np.abs(d - 0.6 * size) < 0.5 * size
            behind = -d * way
            trail = np.clip(1 - behind / (0.30 + 0.10 * crowd), 0, 1) * (behind > 0)
            glow += c["birch"] * (trail * 0.55 * (0.5 + 0.5 * crowd))[:, None]
            glow[body] = c["white"] * 0.95
            glow[head] = c["head"] * (0.85 + 0.35 * st["peck"])
            # Each peck throws a scarlet flicker off the pole
            flick = np.abs(np.abs(d) - size - 0.05) < 0.022
            glow += c["head"] * (flick * st["peck"] * 0.8)[:, None]
        rgb[mine] = rgb[mine] * (1 - 0.8 * there) + glow * there * alive

    # The voice calls up and down: a white mark slides on the front rails, higher notes nearer the middle
    call = np.clip(1 - np.abs(np.abs(st["x"]) - 0.95 * (1 - h.level)) / 0.12, 0, 1) * (st["z"] > 0.93) * st["rail"]
    rail = st["top"] if int(t // 2) % 2 == 0 else st["low"]
    rgb += c["white"] * (call * rail * h.shine * alive * 0.9)[:, None]

    # Gravity goes: a scarlet square shoots up the frame while another falls
    if st["shock"] < 2.5:
        q = st["shock"] / 2
        band = np.maximum(np.abs(tall - q) < 0.07, np.abs(1 - tall - q) < 0.07)
        rgb += c["head"] * (band * alive * (1 - 0.3 * q))[:, None]
    rgb *= s.light * (0.6 + 0.4 * max(full, float(crowd)))
