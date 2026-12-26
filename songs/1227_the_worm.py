"""One fat vermilion tube with no breaks and no letters, like a space agency's old logo drawn live.

In the bare parts a short worm inches round the front of the cube, lurching with each beat, on dead white
back posts. The more the acid squelches, the harder its body bends, until it's all curves. On the
drop it bites its own tail: the front closes into one ring that swells and pumps, and white
crosses snap in its corners. Then it's an endless knot through the whole cube, then a body tied in
tight curls, then two worms, mirror twins, that climb the front and meet nose to nose.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Worm - Original Munich Version", "artist": "ZZT", "bpm": 124.12, "seconds": 317}
SWATCHES = {"worm": "#ff2606", "hot": "#ff9a3c", "bone": "#dfe6ff"}
RING = (1, 3, 7, 5)                                # the front, clockwise
KNOT = (1, 3, 7, 5, 4, 6, 7, 3, 2, 0, 1, 5)        # half of it on the front, never away for long


def setup(cube):
    at = Place(cube)
    legs = {}
    for a in range(8):
        for d in (4, 2, 1):
            idx, along = cube.route(a, a ^ d)
            side = np.abs(at.x if d == 2 else at.y)[idx]  # which side of the tube, -1 to 1
            low, high = np.percentile(side, (4, 96))
            side = np.clip((side - low) / max(high - low, 1e-3) * 2 - 1, -1, 1)
            legs[a, a ^ d] = (np.array(idx), along.astype(np.float32), side.astype(np.float32))
    crosses = [np.array(cube.corner[i]) for i in (1, 7, 3, 5)]
    return {"hero": Hero("lead", 220, 1400), "score": Score(), "legs": legs, "crosses": crosses,
            "dead": np.flatnonzero(at.post & (at.z < 0) & ~at.corner), "head": 1.5, "beats": 0.0, "live": False,
            "since": 99.0, "lurch": 0.0, "curl": 0.0, "bend": 0.0, "waves": 1.5, "size": 1.2, "pump": 0.0,
            "snap": 0.0, "pair": 0, "times": 0, "heavy": 0.0, "most": 0.34, "calm": 0.0}


def weigh(f, st):
    """How heavy the low end is, against the heaviest heard."""
    wave = f.audio.wave
    if wave is None or len(wave) < 32:
        return st["score"].drive
    total = np.cumsum(np.asarray(wave).mean(axis=1), dtype=np.float64)
    n = len(total) // 16
    now = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
    st["heavy"] += (now - st["heavy"]) * (1 - np.exp(-f.dt / (0.12 if now > st["heavy"] else 0.7)))
    st["most"] = max(0.34, st["heavy"], st["most"] * np.exp(-f.dt / 300))
    return st["heavy"] / st["most"]


def draw(st, path, head, long, body, hot, curl, closed=False):
    """Lay a worm along a loop of corners, its nose ``head`` edges in and ``long`` edges of body behind."""
    n = len(path)
    for i in range(n):
        idx, along, side = st["legs"][path[i], path[(i + 1) % n]]
        if closed:
            back = (head - i - along) % n
            shape = 1.0
        else:
            # The turn of the loop that this edge was last crossed on
            back = (head - i - along + 0.12) % n - 0.12
            if back.min() > long + 0.1:
                continue
            shape = np.clip((back + 0.02) * 14, 0, 1) * np.clip((long - back) * 9, 0, 1)
        swing = np.sin(2 * np.pi * (st["waves"] * back - st["bend"]))
        fat = 1.6 - 1.15 * curl
        tube = np.clip((fat - np.abs(side - curl * swing)) / 0.2 + 0.5, 0, 1) * shape
        # A swelling runs from nose to tail with every beat
        swell = 0.5 + 0.5 * np.cos(2 * np.pi * (back / 2 - st["pump"]))
        lit = tube * (0.2 + 0.8 * swell ** 2)
        body[idx] = np.maximum(body[idx], lit)
        tip = 0 if closed else np.clip(1 - np.abs(back - 0.04) / 0.13, 0, 1)
        hot[idx] = np.maximum(hot[idx], tube * np.maximum(tip, 0.6 * np.maximum(swell - 0.75, 0) * 4 * st["lurch"]))


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(live=False, since=99.0, beats=0.0, size=1.2, calm=0.0, curl=0.0)
    alive = min(1.0, 5 * f.energy)

    weight = weigh(f, st)
    was = st["live"]
    st["live"] = weight > (0.38 if was else 0.52)
    st["calm"] = 0.0 if st["live"] else st["calm"] + step
    if s.drop or st["live"] and not was and st["since"] > 24:
        st["live"], st["since"], st["beats"] = True, 0.0, 0.0
        st["times"] += 1
        st["head"] = 2.0
    st["since"] += step
    live = st["live"]
    st["beats"] += step
    st["lurch"] = 1.0 if ear.kick or ear.beat else st["lurch"] * np.exp(-step / 0.3)
    if ear.snap:
        st["pair"] += st["snap"] < 0.3
        st["snap"] = 1.0
    else:
        st["snap"] *= np.exp(-step / 0.4)

    scene = (int(st["beats"] // 32) + max(0, st["times"] - 1)) % 4 if live else -1
    if live and st["since"] < 16:
        scene = 0  # every drop closes the ring first
    # The acid bends it
    acid = h.shine * (0.45 + 0.55 * h.level)
    want = {-1: 0.85 * acid, 0: 0.6 * acid, 1: 0.7 * acid, 2: 0.95, 3: 0.75 * acid}[scene]
    st["curl"] += (want - st["curl"]) * (1 - np.exp(-step / 0.35))
    st["waves"] += ((3.0 if scene == 2 else 1.5) + 1.5 * h.pitch - st["waves"]) * (1 - np.exp(-step / 2.0))
    st["bend"] += step * (0.5 + 0.8 * acid)
    rate = {-1: 0.5, 0: 1.0, 1: 1.0, 2: 0.75, 3: 1.0}[scene]
    st["head"] += step * rate * (0.45 + 1.8 * st["lurch"])
    st["pump"] += step * (0.35 + 0.5 * st["lurch"])

    body, hot = np.zeros(f.cube.n, np.float32), np.zeros(f.cube.n, np.float32)
    curl = st["curl"]
    surge = np.exp(-st["since"] / 2.0)
    if scene == -1:
        # It grows while it's left alone, and shrinks to a stub just before the drop
        grown = 1.3 + 1.5 * min(1.0, st["calm"] / 64)
        if s.togo < 8:
            grown = 0.5 + 0.1 * s.togo
        st["size"] += (grown - st["size"]) * (1 - np.exp(-step / 2.0))
        draw(st, RING, st["head"], st["size"], body, hot, curl)
        bright = 0.72
    elif scene == 0:
        st["size"] = 3.0
        bite = min(4.0, st["since"] * 4 if st["since"] < 2 else 4.0)
        if bite < 3.9:
            draw(st, RING, st["head"], bite, body, hot, curl)
        else:
            draw(st, RING, st["head"], 4, body, hot, curl, closed=True)
            if st["times"] % 2 == 0:  # later rings have a second one behind, seen through the first
                draw(st, (0, 4, 6, 2), st["head"], 1.6, body, hot, curl)
        bright = 1.0
    elif scene == 1:
        draw(st, KNOT, st["head"], 5.0, body, hot, curl)
        bright = 1.0
    elif scene == 2:
        draw(st, KNOT, st["head"], 7.0, body, hot, curl)
        bright = 1.1
    else:
        # Mirror twins: up the two front posts, and nose to nose along the top
        nose = 2.2 * (0.5 - 0.5 * np.cos(np.pi * st["beats"] / 4))
        for path in ((0, 1, 3, 7), (4, 5, 7, 3)):
            for i in range(3):
                idx, along, side = st["legs"][path[i], path[i + 1]]
                back = nose + 0.35 - i - along
                swing = np.sin(2 * np.pi * (st["waves"] * back - st["bend"]))
                tube = np.clip((1.6 - 1.15 * curl - np.abs(side - curl * swing)) / 0.2 + 0.5, 0, 1)
                tube = tube * np.clip(back * 14, 0, 1) * (along <= 0.5 if i == 2 else 1.0)
                swell = 0.5 + 0.5 * np.cos(2 * np.pi * (back / 2 - st["pump"]))
                body[idx] = np.maximum(body[idx], tube * (0.3 + 0.7 * swell ** 2))
                hot[idx] = np.maximum(hot[idx], tube * np.clip(1 - np.abs(back - 0.05) / 0.15, 0, 1))
        bright = 1.0

    rgb[st["dead"]] += c["bone"] * ((0.42 if live else 0.16) * alive)
    if live:  # the clap: white crosses in opposite corners of the front, over the ring
        for i in range(2):
            idx = st["crosses"][(st["pair"] % 2) * 2 + i]
            body[idx] *= 1 - st["snap"]
            hot[idx] *= 1 - st["snap"]
            rgb[idx] += c["bone"] * (st["snap"] * 0.95)
    rgb *= s.light
    rgb *= (1 - np.minimum(1, body * 1.5))[:, None]
    glow = s.hero_light * alive * bright * (1 + 0.25 * surge)
    rgb += c["worm"] * (body * (1 - 0.6 * hot) * glow)[:, None]
    rgb += c["hot"] * (hot * (0.55 + 0.45 * h.shine) * glow)[:, None]
