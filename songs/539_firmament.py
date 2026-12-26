"""The fixed stars on a turning dome. One pole star burns still in a top front corner and the rest wheel round it with
the shutter open, dragging long star trails through whole edges of the cube: one trail close round the pole, two on the
sky's equator, one far down. A lead note runs white along one trail. At the drop the pole snaps across the front to
the opposite corner, and thick arcs of ice and violet already stand on all four posts, rolling away from it. Each drop
holds more sky than the last, and in the last one a second pole star burns where the first one was."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Firmament (Extended Mix)", "artist": "Funkin Matt", "bpm": 132.0, "seconds": 401}
SWATCHES = {"ice": "#dcefff", "indigo": "#4a26ff", "violet": "#9a2cff", "deep": "#1474ff"}
START = np.array([1, 1, -1], np.float32) / np.sqrt(3)  # the pole star's corner, at the front once it's turned
OVER = np.array([2, -1, 1], np.float32) / np.sqrt(6)  # it swings this way, down across the front
AXLE = np.cross(START, OVER).astype(np.float32)
SWING = float(np.arccos(-1 / 3))  # as far as the opposite corner of the front
EDGE = np.array([0.20, 1.19, 1.95, 2.94], np.float32)  # three belts of sky, in radians from the pole
STARS = np.array([1, 2, 1], np.float32)  # how many trails in each belt
WAY = np.array([1, 1, -1], np.float32)
LEAN = np.array([1.5, 0.0, -1.5], np.float32)  # so that a trail also runs outward along the edges it crosses


def setup(cube):
    way = cube.xyz / np.linalg.norm(cube.xyz, axis=1, keepdims=True)
    # Each light in terms of the swing: moving the pole only mixes the first two of these
    x, _, z = cube.xyz.T
    return {"hero": Hero("lead", 350, 1100), "score": Score(),
            "p": (way @ START).astype(np.float32), "q": (way @ OVER).astype(np.float32), "e": (way @ AXLE).astype(np.float32),
            "post": np.flatnonzero((np.abs(x) > 0.85) & (np.abs(z) > 0.85)), "near": (x > 0)[(np.abs(x) > 0.85) & (np.abs(z) > 0.85)],
            "rot": 0.0, "goal": 0.0, "lag": 0.0, "tail": 0.2, "flare": np.zeros(4, np.float32),
            "notes": 0, "pole": 0.0, "clock": 99.0, "size": 0}


def sky(st, a):
    """For a pole swung by a: how far each light is from it, and its bearing."""
    ca, sa = np.float32(np.cos(a)), np.float32(np.sin(a))
    far = np.arccos(np.clip(ca * st["p"] + sa * st["q"], -1, 1))
    return far, np.arctan2(ca * st["q"] - sa * st["p"], st["e"])


def which_drop(f, heard):
    """How many drops the song has had. The deck knows even if we joined halfway."""
    song = f.track
    if not song or not song.phrases or song.elapsed is None:
        return heard
    kinds = [""] + [p.kind for p in song.phrases]
    return sum(p.kind == "chorus" != was and p.time <= song.elapsed + 0.3 for was, p in zip(kinds, song.phrases))


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["flare"][:] = 0
        st.update(lag=st["goal"], tail=0.2, clock=99.0)
    alive = 0.35 + 0.65 * min(1.0, 3 * f.energy)
    if s.drop:
        st["goal"] = SWING - st["goal"]  # to the opposite corner, at once
        st.update(clock=0.0, pole=1.0, size=min(3, max(1, which_drop(f, s.drops))))
    st["clock"] = min(999.0, st["clock"] + beats)
    clock, size = st["clock"], st["size"]
    party = s.storm > 0.45 and size > 0
    fresh = clock < 8
    st["lag"] += (st["goal"] - st["lag"]) * (1 - np.exp(-beats / 0.45))  # the trails whip after it

    # --- how fast it turns, and how long the shutter has been open, as a share of the whole circle
    act = s.scene % 3 if party else -1
    pace = (0.62, 0.45, 0.80)[act] if party else 0.12 + 0.30 * s.drive
    st["rot"] = (st["rot"] + (-1.0 if f.reverse else 1.0) * beats * pace * (0.7 + 0.9 * ear.thump * s.drive)) % (40 * np.pi)
    if fresh:
        goal = 0.16 + 0.05 * size
    elif party:
        goal = 0.24 + 0.02 * size
        if act == 1:  # the shutter opens and shuts every two bars
            goal = 0.12 + 0.26 * min(1.0, clock % 8 / 6.5)
    else:
        goal = 0.31 if s.drive < 0.5 else 0.25 + 0.06 * min(1.0, s.opened / 64)
    # Bass controls exposure. Every clap briefly closes the shutter.
    goal *= 1 + s.drive * (0.36 * ear.rumble - 0.45 * ear.crack)
    st["tail"] += (goal - st["tail"]) * (1 - np.exp(-beats / (0.1 if fresh else 0.5 if party else 1.5)))

    st["flare"] *= np.exp(-beats / 0.6)
    st["pole"] *= np.exp(-beats / 1.2)
    if h.note:
        st["notes"] += 1
        st["flare"][(1, 0, 2, 3)[st["notes"] % 4]] = 1.0
        st["pole"] = max(st["pole"], 0.6)

    # --- the trails ---------------------------------------------------------------------------------
    far, bearing = sky(st, st["lag"])
    lane = (far > EDGE[1]).astype(np.int8) + (far > EDGE[2])
    inside = (far > EDGE[0]) & (far < EDGE[3]) & (np.abs(far - EDGE[1]) > 0.035) & (np.abs(far - EDGE[2]) > 0.035)
    turn = 2 * np.pi / STARS
    raw = WAY[lane] * (st["rot"] * (0.8, 1.0, 1.25)[act] * 1.0 - bearing) + LEAN[lane] * far
    gone = raw % turn[lane]  # how far back along the trail, 0 at its star
    second = (lane == 1) & (raw % (2 * np.pi) >= np.pi)
    trail = np.where(lane == 0, 0, np.where(lane == 2, 3, np.where(second, 2, 1)))
    room = st["tail"] * turn[lane]
    back = gone / room
    on = np.flatnonzero(inside & (back < 1))
    back, gone, trail = back[on], gone[on], trail[on]
    push = (0.72 + 0.28 * ear.thump + 0.12 * size * fresh) if party else 0.62 + 0.20 * ear.thump * s.drive
    paint = np.stack((c["violet"], c["indigo"], c["violet"], c["deep"]))[trail]
    hot = np.maximum(st["flare"][trail] * 0.8, np.clip((0.34 - gone) * 9, 0, 1) * 0.95)[:, None]  # its star leads the way
    power = (1 - 0.55 * back) * push * alive
    # A broken exposure leaves pinpricks behind the star on offbeat hats.
    if s.drive > 0.1:
        dotted = (trail % 2 == int(ear.beats // 8) % 2) & (back > 0.24)
        power *= 1 - 0.84 * ear.air * dotted * ((back * 6 % 1) < 0.54)
    rgb[on] += (paint * (1 - hot) + c["ice"] * hot) * power[:, None]

    # --- the drop: thick arcs round the new pole, standing on the posts from the first beat ------------
    if party:
        post = st["post"]
        ring = (far[post] / 0.62 - 0.22 * clock - 0.23 * ear.thump + 0.19 * ear.crack * st["near"]) % 1
        ice = ring < 0.5
        gap = ring % 0.5 > 0.21 + 0.04 * size + 0.06 * ear.rumble  # black between the arcs, less of it each time
        hold = float(np.clip((9 - clock) / 2, 0, 1))
        full = 0.62 + 0.14 * size
        level = np.where(ice, full * hold + (1 - hold) * 0.72 * st["near"], full * hold)
        level = np.where(gap, 0.0, level)
        tone = np.where(ice[:, None], c["ice"] * hold + c["violet"] * (1 - hold), c["violet"])
        rgb[post] = np.maximum(rgb[post], tone * (level * (0.85 + 0.15 * ear.thump) * alive)[:, None])

    # Dark only for the last beats before a drop, the pole star last
    lamp = 1.0 if clock < 8 else min(1.0, 2.2 * np.sqrt(s.light))
    rgb *= float(lamp)

    # --- the one that never turns ----------------------------------------------------------------------
    keep = 0.35 + 0.65 * s.hero_light
    for k, at in enumerate((st["goal"], SWING - st["goal"])):
        ca, sa = np.cos(at), np.sin(at)
        gap = 1 - (np.float32(ca) * st["p"] + np.float32(sa) * st["q"])  # small near it
        if k and not (party and size == 3):
            if party:  # the corner it left stays dark. Only the last drop has a second pole star
                rgb[gap < 1 - np.cos(0.34)] = 0
            break
        reach = 1 - np.cos(0.17 + 0.09 * st["pole"])
        dot = np.flatnonzero(gap < reach)
        halo = np.flatnonzero((gap >= reach) & (gap < 1 - np.cos(0.32 + 0.09 * st["pole"])))
        rgb[halo] *= 0.1  # a little night round it
        rgb[dot] = c["ice"] * float((0.70 + 0.30 * max(st["pole"], h.level)) * keep * alive)
    np.clip(rgb, 0, 1, out=rgb)
