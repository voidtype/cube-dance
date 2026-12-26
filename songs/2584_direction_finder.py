"""Finding one voice with a radio direction finder.

A tall copper hoop turns on its axis inside the frame, sweeping the front from post to post with embers trailing
behind it. One front post is where the voice is: it glows rose as tall as the singing is loud, but only while the
hoop points its way, and dies when the hoop swings off. Kicks shove the hoop along, snares ping the voice's corner.
The hoop doubles back, narrower each time, closing in. At the drop it locks on and the voice comes in for real:
rose rings roll out of that one corner through the whole cube, one for each kick and a white-hot one for each
snare. Later a second corner answers and the two sets of rings cut holes in each other where they cross.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Love To Me", "artist": "Dimension", "bpm": 174, "seconds": 253}
SWATCHES = {"copper": "#ff7a1c", "ember": "#7a1f02", "rose": "#ff2f6d", "blush": "#ff9db8"}
RINGS = 10


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    spots = np.array([[1.3, -1.3, 1.3], [-1.3, 1.3, 1.3], [-1.3, -1.3, 1.3], [1.3, 1.3, 1.3]], np.float32)
    far = np.stack([np.linalg.norm(cube.xyz - p, axis=1) for p in spots]).astype(np.float32)
    posts = [((np.abs(x - side) < 0.36) & (z > 0.95)).astype(np.float32) for side in (1.3, -1.3)]
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z, "far": far,
            "posts": posts, "front": np.where(z > 0.95, 1.0, np.clip(0.42 + 0.3 * z, 0.1, 0.7)).astype(np.float32),
            "swing": 0.0, "push": 0.0, "aim": 0.0, "warm": np.zeros(cube.n, np.float32), "ping": 9.0,
            "size": np.full(RINGS, 99.0), "hot": np.zeros(RINGS, bool), "who": np.zeros(RINGS, int), "next": 0, "calls": 0}


def send(st, hot, who):
    j = st["next"] % RINGS
    st["size"][j], st["hot"][j], st["who"][j] = 0.0, hot, who
    st["next"] += 1


def render(f, rgb):
    st, c, hero = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, hero)
    ear, beats, x, y, z = s.ear, f.dt / s.span, st["x"], st["y"], st["z"]
    if f.discontinuity:
        st["warm"][:] = 0
        st["size"][:] = 99.0
        st["ping"], st["push"] = 9.0, 0.0
    alive = min(1.0, 3 * f.energy)
    storm = float(np.clip((s.storm - 0.6) / 0.25, 0, 1))
    near = float(np.clip((18 - s.togo) / 16, 0, 1)) if s.togo < 18 else 0.0  # closing in on the voice
    brace = float(np.clip((8 - s.togo) / 7, 0, 1)) if s.togo < 8 else 0.0
    side = 0 if s.drops % 2 == (1 if storm > 0.5 else 0) else 1  # which front post the voice is on
    there = 1.3 if side == 0 else -1.3

    # --- the hoop: swings from post to post, shoved by each kick -------------------------------------------
    if ear.kick:
        st["push"] = 1.0
    st["push"] *= np.exp(-beats / 0.30)
    st["swing"] += beats * (0.20 + s.drive * (0.12 + 1.5 * st["push"])) * (1 + 1.2 * near)
    reach = 1.3 * (1 - 0.85 * near)
    want = there + (np.cos(st["swing"]) - 1) * reach * (1 if there > 0 else -1)
    if storm > 0.5:
        want = there
    st["aim"] += (want - st["aim"]) * (1 - np.exp(-beats / 0.10))
    p = st["aim"]
    off = np.abs(1.3 * x - p * z) / np.hypot(1.3, p)
    hoop = np.clip((0.17 + 0.10 * st["push"] - off) / 0.02, 0, 1) * np.maximum(st["front"], 0.45)
    # while the drums play its counterweight swings the other way, so the two cross in the middle of the front
    other_way = np.abs(1.3 * x + p * z) / np.hypot(1.3, p)
    counter = (other_way < 0.13 + 0.12 * st["push"]) * st["front"] * s.drive * (1 - near) * (1 - storm)
    rgb += np.outer(counter * (1 - hoop) * (0.35 + 0.45 * st["push"]) * alive, c["rose"])
    st["warm"] = np.maximum(st["warm"] * np.exp(-beats / 1.6), hoop).astype(np.float32)
    trail = st["warm"] * (st["warm"] > 0.16) * (1 - hoop)
    quiet = 1 - 0.75 * brace
    rgb += np.outer(trail * 0.75 * quiet * alive * (1 - storm), c["ember"])
    rgb += np.outer(hoop * (0.60 + 0.40 * st["push"]) * quiet * alive * (1 - 0.45 * storm), c["copper"])

    # --- the ping: each snare answers from the voice's corner ----------------------------------------------
    st["ping"] += beats
    if ear.snap:
        st["ping"] = 0.0
    if storm < 0.95 and st["ping"] < 1.5:
        d = np.abs(st["far"][side] - 2.4 * st["ping"] - 0.1)
        rgb += np.outer((d < 0.17) * st["front"] * (1 - st["ping"] / 1.5) * (0.25 + 0.65 * s.drive) * (1 - storm) * quiet * alive, c["blush"])

    # --- the drop: rings rolling out of one corner ---------------------------------------------------------
    st["size"] += beats * 1.35
    act = s.scene % 4 if s.drops < 2 else (s.scene + 1) % 4
    if s.drop:  # it was calling all along: the rings are already right across the cube
        st["size"][:] = 99.0
        for r in (3.9, 2.6, 1.3):
            send(st, False, side)
            st["size"][(st["next"] - 1) % RINGS] = r
    if storm > 0.3 and (s.drop or ear.kick or ear.snap or ear.beat) and (ear.snap or st["size"].min() > 0.5 or s.drop):
        st["calls"] += 1
        other = 1 - side
        who = side if act == 0 or act == 1 and not ear.snap else other if act == 1 else (side, other)[st["calls"] % 2] if act == 3 else side
        send(st, bool(ear.snap and not s.drop), who)
        if act == 2:  # two at once, from both lower corners
            send(st, bool(ear.snap), 2 if side == 0 else 3)
    if storm > 0.02:
        soft, hot = np.zeros_like(x), np.zeros_like(x)
        wide = 0.25 + 0.12 * hero.level
        for j in range(RINGS):
            r = st["size"][j]
            if r > 4.6:
                continue
            band = (np.abs(st["far"][st["who"][j]] - r) < wide * (0.7 if st["hot"][j] else 1.0)).astype(np.float32)
            if st["hot"][j]:
                hot = np.abs(hot - band)
            else:
                soft = np.abs(soft - band)  # where two rings cross they cut each other out
        both = soft * hot
        soft, hot = soft - both, hot - both
        lift = st["front"] * storm * alive
        rgb *= (1 - 0.85 * np.maximum(soft, hot) * storm)[:, None]
        rgb += np.outer(soft * lift * (0.80 + 0.20 * ear.thump), c["rose"])
        rgb += np.outer(hot * lift * (0.65 + 0.35 * ear.crack), c["blush"])
    rgb *= s.light

    # --- the voice: a rose column as tall as it's loud, only while the hoop points that way ------------------
    for k, post in enumerate(st["posts"]):
        at = 1.3 if k == 0 else -1.3
        tuned = float(np.clip(1.15 - abs(p - at) / 1.5, 0, 1))
        tuned = tuned if k == side else 0.45 * tuned  # a false bearing on the other post
        tall = 0.15 + 1.25 * hero.level * (0.45 + 0.55 * tuned)
        column = post * (np.abs(y) < tall)
        power = tuned * (0.25 + 0.75 * hero.level) * alive * s.hero_light
        rgb *= (1 - column * min(1.0, power * 1.5))[:, None]
        rgb += np.outer(column * power * (1 - 0.35 * storm), c["rose"])
        tip = post * (np.abs(np.abs(y) - tall) < 0.07)
        rgb += np.outer(tip * power, c["blush"])
    np.clip(rgb, 0, 1, out=rgb)
