"""A hand boiler, the love-meter from the novelty shop. A pool of raspberry spirit lies along the floor rail; four
warm peach fingers close round the foot of each front post, and the red climbs the glass as the voice holds on,
hesitates, and slides back when it lets go, the pool shrinking by as much as the columns grow. The drop is a proper
squeeze: it races up both posts and boils under the ceiling, fat pink bubbles knocking along the top rail."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, skin

API = 1
SONG = {"title": "All This Love", "artist": "The Similou", "bpm": 125.01, "seconds": 236}
SWATCHES = {"spirit": "#ff0038", "bubble": "#ff5f9e", "palm": "#ff8a3c", "glass": "#3fc8d8", "froth": "#ffe3ea"}
SPOTS = ((-0.95, 1), (-0.48, 1), (0.0, 1), (0.48, 1), (0.95, 1), (-1, 0.1), (1, 0.1), (0.0, -1))  # bubbles under the lid


def setup(cube):
    g = Place(cube)
    at = np.stack((g.x, g.y, g.z), 1)
    upright = (np.abs(g.x) > 0.75) & (np.abs(g.z) > 0.75)
    fore = g.z > 0.7
    # once round the front face: up the left post, over, down the right one and back along the floor
    ax, ay = g.x, g.y
    side = np.abs(ax) > np.abs(ay)
    loop = np.where(side, np.where(ax < 0, (ay + 1) / 2, 2 + (1 - ay) / 2), np.where(ay > 0, 1 + (ax + 1) / 2, 3 + (1 - ax) / 2))
    spots = [np.linalg.norm(at - (x, 1.0, z), axis=1).astype(np.float32) for x, z in SPOTS]
    curl = np.arctan2(g.z - np.sign(g.z) * 0.885, g.x - np.sign(g.x) * 0.885) / (2 * np.pi)
    return {
        "hero": Hero("voice", 300, 1000), "score": Score(), "xyz": np.asarray(cube.xyz, np.float32),
        "upright": upright, "fore": fore, "front_post": upright & fore, "back_post": upright & ~fore,
        "x": g.x.astype(np.float32), "y": g.y.astype(np.float32), "up": g.up.astype(np.float32),
        "right": (g.x > 0).astype(int), "floor": (g.y < -0.75) & ~upright, "loop": (loop / 4).astype(np.float32),
        "pool": np.where(fore, np.abs(g.x), 0.35 + 0.8 * (1 - g.z)).astype(np.float32),
        "spots": np.array(spots), "curl": curl.astype(np.float32),
        "finger": ((g.up * 11) % 1 < 0.62) & (g.up < 0.37), "which": np.clip((g.up * 11).astype(int), 0, 3),
        "outer": np.maximum(np.abs(g.x), np.abs(g.z)) > 0.97,
        "level": np.array([0.05, 0.05]), "speed": np.zeros(2), "grip": 0.0, "fizz": 0.0, "size": np.zeros(8), "want": np.zeros(8),
        "knock": 0.0, "glint": 0.0, "tilt": 0.0, "lean": 1.0, "run": 0.0, "turn": 0, "rise": 9.0,
    }


def paint(rgb, mask, tone):
    rgb += np.multiply.outer(np.asarray(mask, np.float32), tone)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, min(0.25, f.dt / s.span)
    if f.discontinuity:
        st["level"][:], st["speed"][:], st["size"][:], st["want"][:] = 0.05, 0, 0, 0
        st.update(grip=0.0, knock=0.0, glint=0.0, rise=9.0)
    alive = min(1.0, 3 * f.energy)
    big = s.storm > 0.6 and s.drops > 0
    going = float(np.clip(1.5 * s.drive, 0, 1))
    pinch = float(np.clip((6 - s.togo) / 6, 0, 1))
    scene = (s.scene + 2 * (s.drops >= 2)) % 4 if big else -1
    if s.since < 14:
        scene = 0  # whatever comes later, a drop always boils first
    boiling = big and scene in (0, 2) and s.since > 0.6

    # --- the hand
    st["grip"] += (max(h.held, 0.7 * going) - st["grip"]) * (1 - np.exp(-beats / 1.5))
    if ear.beat:
        st["turn"] += 1
        st["lean"] = -st["lean"]
        if boiling:  # two or three fat ones come up under the lid, always one over the crowd's side
            st["want"][:] *= 0.0
            for k in (st["turn"] * 2 % 5, (st["turn"] * 2 + 3) % 5, 5 + st["turn"] % 3):
                st["want"][k] = 0.30 + 0.16 * h.level
        if st["turn"] % 2 == 0:
            st["rise"] = 0.0
    if ear.kick:
        st["knock"] = 1.0
    if ear.snap:
        st["glint"] = 1.0
    st["knock"] *= np.exp(-beats / 0.38)
    st["glint"] *= np.exp(-beats / 0.22)
    if not boiling:
        st["want"][:] = 0
    st["size"] += (st["want"] - st["size"]) * (1 - np.exp(-beats / np.where(st["want"] > st["size"], 0.12, 0.35)))
    st["fizz"] += beats * (0.35 + 0.5 * going + 0.3 * h.level)
    st["rise"] += beats
    st["run"] += beats * (0.10 + 0.05 * ear.rumble)

    # --- how high the spirit stands in each post. It overshoots, and it takes its time
    if big:
        goal = np.array([1.12, 1.12]) if scene in (0, 2) else np.array([0.0, 0.0])
        stiff, drag = (60, 11) if s.since < 6 else (14, 5)
    else:
        warm = 0.10 + 0.42 * st["grip"] + 0.34 * h.level
        swing = 0.13 * going * st["lean"]
        goal = np.array([warm + swing, warm - swing]) * (1 - pinch) + 0.03
        stiff, drag = 5, 3.2
    if s.drop:
        st["level"][:], st["speed"][:] = 0.0, 1.0
    st["speed"] += (stiff * (goal - st["level"]) - drag * st["speed"]) * beats
    st["level"] = np.clip(st["level"] + st["speed"] * beats, 0, 1.2)
    level = st["level"][st["right"]]
    ripple = 0.03 * np.sin(6.283 * (st["curl"] + 1.5 * st["fizz"]))
    depth = level + ripple - st["up"]
    wet = depth > 0
    # gaps of vapour go up through the red
    gas = (st["up"] * 2.6 + 0.35 * st["curl"] - st["fizz"] + 0.4 * st["right"]) % 1.0 < 0.26
    red = wet * np.where(gas, 0.10, 1.0)
    much = {-1: 1.0, 0: 0.85, 1: 0.0, 2: 0.32, 3: 0.0}[scene]
    power = alive * (0.62 + 0.38 * max(h.level, st["knock"] * going))
    paint(rgb, red * st["front_post"], c["spirit"] * (much * power))
    if going > 0.4:
        paint(rgb, red * st["back_post"] * ~gas, c["spirit"] * (0.45 * much * power))
    if much:
        paint(rgb, (np.abs(depth - 0.03) < 0.035) * st["upright"], c["froth"] * (0.95 * alive * max(much, 0.5)))

    # --- the pool in the bottom bulb: what isn't up the glass is down here
    if scene in (-1, 0, 2):
        left = max(0.0, 1.0 - 0.85 * float(st["level"].mean())) * (0.85 + 0.15 * st["knock"])
        paint(rgb, (st["pool"] < left) * st["floor"], c["spirit"] * (0.65 * power * (1 - 0.5 * big)))

    # --- warm fingers, closing one after another, tighter on every kick
    if scene in (-1, 0):
        shut = np.clip(4 * st["grip"] - st["which"] * 0.8, 0, 1)
        hold = st["finger"] * st["front_post"] * shut * (0.35 + 0.65 * st["knock"] * going + 0.3 * h.level * (1 - going))
        rgb *= (1 - 0.75 * np.minimum(1, hold))[:, None]
        paint(rgb, hold, c["palm"] * (0.95 * alive * (1 - pinch)))

    # --- the pool sloshing from side to side in the whole cube
    if scene == 1:
        st["tilt"] += (0.62 * st["lean"] - st["tilt"]) * (1 - np.exp(-beats / 0.45))
        top = -0.15 + st["tilt"] * st["x"] + 0.10 * h.level - st["y"]
        body = (top > 0) * np.where(gas, 0.15, 1.0) * np.where(st["fore"], 1.0, 0.1)
        paint(rgb, body, c["spirit"] * (0.95 * power))
        paint(rgb, np.abs(top) < 0.07, c["froth"] * (0.9 * alive))
        drip = (st["y"] > 0.75) & st["fore"] & (np.abs(st["x"] - 1.4 * st["tilt"]) < 0.42)
        paint(rgb, drip, c["bubble"] * (0.9 * alive * (0.4 + 0.6 * st["knock"])))
    # --- one huge bubble coming up through everything, every other beat
    if scene == 2:
        centre = np.array([0.0, -1.9 + 2.0 * st["rise"], 0.65], np.float32)
        shell = skin(ball(st["xyz"] - centre, 1.15), 0.24)
        paint(rgb, shell, c["bubble"] * (1.15 * alive))
    # --- the spirit going round and round the front, up one post and down the other
    if scene == 3:
        way = -1 if s.drops >= 2 else 1
        slug = (st["loop"] * 3 - way * 3 * st["run"]) % 1.0
        body = (slug < 0.58 + 0.12 * st["knock"]) * st["fore"]
        paint(rgb, body, c["spirit"] * power)
        paint(rgb, ((slug if way < 0 else np.abs(slug - 0.60)) < 0.07) * st["fore"], c["froth"] * alive)
        paint(rgb, st["back_post"] * (st["up"] < 0.75 * st["knock"]), c["palm"] * (0.8 * alive))

    # --- boiling under the lid
    if st["size"].max() > 0.04:
        fat = np.zeros(len(rgb), np.float32)
        rim = np.zeros(len(rgb), np.float32)
        for gap, r in zip(st["spots"], st["size"]):
            if r > 0.04:
                r = r * (1 + 0.25 * st["knock"])
                fat = np.maximum(fat, gap < r)
                rim = np.maximum(rim, np.abs(gap - r) < 0.055)
        rgb *= (1 - 0.8 * fat)[:, None]
        paint(rgb, fat, c["bubble"] * (0.85 * alive * (0.6 + 0.4 * st["knock"])))
        paint(rgb, rim, c["froth"] * (0.9 * alive))

    # the snare is a tap on the glass
    paint(rgb, st["outer"] * st["upright"] * ~wet * (rgb[:, 0] < 0.1), c["glass"] * (alive * (0.05 + 0.8 * st["glint"] * going) * (1 - pinch)))
    rgb *= min(1.0, s.light + 0.15 * s.hero_light) * (1 - 0.5 * pinch)
