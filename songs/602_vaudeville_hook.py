"""The hook that drags bad acts off a vaudeville stage. It's as big as the cube: a chrome J with its eye on the
top rail, its shank down one post, its curl along the floor and its tip turned up the next post. In the verses
it swings from post to post, knocking a row of boxed yellow footlights alight in triplets, and each stab flashes
down the steel. The drop puts a giant red bow tie on stage, the hook snags it and yanks it off sideways, and
the next act is shoved on from the other wing: juggling balls, a harlequin, a top hat, quicker every time.
In a breakdown a lone limelight looks round an empty stage while the tip of the hook waits.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hook Shot", "artist": "Wolfgang Gartner", "bpm": 128.85, "seconds": 429}
SWATCHES = {"chrome": "#e8f4ff", "steel": "#3f78b8", "foot": "#ffb400", "bow": "#ff0a12", "green": "#19e05a",
            "pink": "#ff3fa0", "lime": "#f4ffd2"}
BOXES = 24                                             # footlights, six to a side
BILL = np.cumsum([0, 4, 8, 4, 4, 4, 2, 2, 1, 1, 1, 1])     # when each act of a 32-beat bill goes on


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # The way round the outside, 8 to a lap, a post at every even number
    side = np.abs(x) > np.abs(z)
    lap = np.where(side, np.where(x > 0, 3 - z, 7 + z), np.where(z > 0, 1 + x, 5 - x)).astype(np.float32) % 8
    box = lap * (BOXES / 8)
    return {"hero": Hero("stab", 250, 1800), "score": Score(), "xyz": np.stack((x, y, z), 1), "y": y, "lap": lap,
            "walls": [(x, z), (-z, x), (-x, -z), (z, -x)],
            "floor": y < -0.72, "roof": y > 0.72, "box": box.astype(int) % BOXES,
            "boxed": (np.abs(box % 1 - 0.5) < 0.30) & (y < -0.72), "lit": np.zeros(BOXES),
            "clock": 0.0, "hook": 0.0, "flash": 0.0, "kick": 0.0, "third": 0, "tilt": 0.0, "lean": 1}


def way_round(a):
    return (a + 4) % 8 - 4


def draw_hook(rgb, st, c, at, face, power, flash, clock, reach=1.0):
    """The J: eye, shank, curl and tip. ``q`` runs down the steel from the eye to the tip."""
    y = st["y"]
    ahead = way_round(st["lap"] - np.float32(at)) * face
    shank = (np.abs(ahead) < 0.17) & (y > 1.0 - 2.05 * reach)
    eye = st["roof"] & (np.abs(ahead) < 0.42)
    curl = st["floor"] & (ahead > -0.17) & (ahead < 2.05) & (reach > 0.95)
    tip = (np.abs(ahead - 2.0) < 0.17) & (y < -0.25) & (reach > 0.95)
    q = np.where(tip, 5 + y, np.where(curl, 2 + ahead, 1 - y))
    on = np.flatnonzero(shank | eye | curl | tip)
    q = q[on]
    # Chrome: hard bands of white and steel that slide along the metal, and a flash that runs to the point
    band = ((q * 1.5 - clock * 0.5) % 1.0) < 0.38
    run = np.clip(1 - np.abs(q - (1 - flash) * 5.5) / 0.7, 0, 1) * (flash > 0.02)
    white = np.clip(band * 0.75 + run, 0, 1)[:, None]
    tone = c["steel"] * np.float32(0.55) + (c["chrome"] - c["steel"] * np.float32(0.55)) * white
    rgb[on] = tone * (np.float32(power) * (1.1 + 0.5 * run))[:, None]


def act(rgb, st, c, which, wall, slide, clock, tilt, power):
    """One turn of the show in one wall, ``slide`` off centre."""
    across, out = st["walls"][wall]
    on = np.flatnonzero(out > 0.72)
    u, v = across[on] - np.float32(slide), st["y"][on]
    u, v = u * np.cos(tilt) - v * np.sin(tilt), v * np.cos(tilt) + u * np.sin(tilt)
    au, av = np.abs(u), np.abs(v)
    if which == 0:                                     # the bow tie, polka dotted
        body = (au < 1.30) & (av < 0.10 + 1.75 * au)
        dots = np.hypot((v * 2.2 + 0.5) % 1 - 0.5, (u * 2.2 + 0.2) % 1 - 0.5) < 0.24
        rgb[on] += c["bow"] * (body * np.where(dots & (body), 0.12, 1.0) * power)[:, None].astype(np.float32)
    elif which == 1:                                   # juggling balls going round in threes
        for k, tone in enumerate((c["green"], c["foot"], c["bow"])):
            a = 2 * np.pi * (clock / 3 + k / 3)
            ball = np.hypot(u - 1.12 * np.sin(a), v - 1.12 * np.cos(a)) < 0.42
            rgb[on] += tone * (ball * np.float32(power * 1.15))[:, None]
    elif which == 2:                                   # the harlequin: a diamond in two colours
        gap = au + av
        body = (gap > 1.12) & (gap < 1.62)
        flip = ((u * v > 0) ^ (int(clock * 1.5) % 2 == 0))[:, None]
        rgb[on] += np.where(flip, c["pink"], c["green"]) * (body * np.float32(power))[:, None]
    else:                                              # a white top hat with a red band
        crown, brim = (au < 0.62) & (v > -0.7), (av > 0.72) & (v < 0) & (au < 1.25)
        sash = (np.abs(v + 0.60) < 0.14) & (au < 1.2)
        rgb[on] += c["chrome"] * ((crown | brim) * np.float32(power * 0.9))[:, None]
        rgb[on] += c["bow"] * (sash * np.float32(power))[:, None]


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    if f.discontinuity:
        st["lit"][:] = 0
    b = 0.0 if f.freeze else f.dt / s.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    show = s.storm > 0.4 and s.drops > 0
    empty = s.drive < 0.4 and not show
    was = st["clock"]
    st["clock"] = 0.0 if s.drop else was + b
    clock = st["clock"]
    if h.note:
        st["flash"] = 1.0
        st["lean"] = -st["lean"]
    st["flash"] *= np.exp(-b / 0.45)
    if s.ear.beat and s.drive > 0.4:
        st["kick"] = 1.0
    st["kick"] *= np.exp(-b / 0.35)
    st["tilt"] += (0.10 * st["lean"] * (0.3 + st["flash"]) - st["tilt"]) * (1 - np.exp(-b / 0.08))
    st["lit"] *= np.exp(-b / 0.35)
    third = int(clock * 3)
    step = third != st["third"]
    st["third"] = third
    scene = (int(s.scene) + 2 * (s.drops % 2 == 0)) % 4
    acts = show and scene in (0, 2)

    # --- where the hook is ---
    hooks = []
    if empty:                                          # just the point of it, waiting in the wings
        hooks = [(2.0 * round(st["hook"] / 2), 1, 0.45, 0.16 + 0.12 * h.level)]
    elif not show:                                     # a pendulum, post to post, two beats a swing
        swing, part = divmod(clock / 2, 1)
        ease = 0.5 - 0.5 * np.cos(np.pi * min(1.0, part / 0.6))
        turn = int(swing) // 2 % 4 * 2 if s.opened >= 32 else 0      # later it works its way round the house
        here = turn + 2 * (ease if int(swing) % 2 == 0 else 1 - ease)
        st["hook"] = here * way
        hooks = [(st["hook"], 1, 0.80 + 0.25 * st["flash"], 1.0)]
    elif not acts:                                     # it stalks the house, a post a beat in three quick steps
        beat, part = divmod(clock, 1)
        stride = min(3, int(part * 3) + 1) / 3
        st["hook"] = ((beat + stride) * 2 * way) % 8
        hooks = [(st["hook"], way, 1.0, 1.0)]
        if scene == 3:                                 # two of them, face to face, wrestling over the floor
            pull = 0.55 * np.sin(clock * np.pi / 2) + 0.25 * st["flash"]
            hooks = [(pull, 1, 1.0, 1.0), (4 + pull, 1, 1.0, 1.0)]

    # --- footlights: they run in triplets, and the hook knocks them on as it goes over ---
    if step and not empty:
        front = 6 if s.opened < 32 and not show else BOXES
        st["lit"][[(third * way + j) % front for j in range(0, front, 6)]] = 0.75
    if h.note and not empty:
        st["lit"][(3 * int(clock)) % 6:: 6] = 1.0
    for at, *_ in hooks:
        if not empty:
            near = np.abs(way_round((np.arange(BOXES) + 0.5) * 8 / BOXES - at)) < 0.3
            st["lit"][near] = 1.0
    glow = (0.30 if acts else 0.07) + st["lit"] if not empty else np.full(BOXES, 0.05)
    rgb += c["foot"] * (st["boxed"] * glow[st["box"]].astype(np.float32) * np.float32(alive * s.light))[:, None]

    # --- the limelight on an empty stage ---
    if empty:
        a = clock * np.pi / 8
        spot = np.array([np.sin(a), 0.75 * np.sin(1.7 * a), np.cos(a)], np.float32) * 1.05
        gap = np.sqrt(np.square(st["xyz"] - spot).sum(axis=1))
        disc = np.clip((0.46 + 0.10 * h.level - gap) * 25, 0, 1)
        rgb += c["lime"] * (disc * np.float32((0.50 + 0.6 * h.level) * alive * s.light))[:, None]

    # --- the bill ---
    if acts:
        beat = clock % 32
        n = int(np.searchsorted(BILL, beat, "right")) - 1
        n = min(n, len(BILL) - 2)
        since, left = beat - BILL[n], BILL[n + 1] - beat
        turn = int(clock // 32) * 11 + n
        wing = (1 if turn % 2 == 0 else -1) * way        # dragged off this way, and the next comes on from the other
        wall = 0 if s.drops < 2 or n == 0 else turn % 4   # later the acts play to every side of the house
        # On with a shove that overshoots, off with a yank. The first act of a drop is simply there.
        on = 0.0 if clock < 1 else 2.6 * np.exp(-since * 7) * np.cos(since * 9)
        quick = min(0.8, 0.45 * (BILL[n + 1] - BILL[n]))
        off = np.clip(1 - left / quick, 0, 1) ** 2 * 2.8
        slide = wing * (on + off)
        power = alive * (1.05 + 0.35 * st["kick"] + 0.3 * st["flash"]) + 0.4 * np.exp(-s.since / 0.8)
        act(rgb, st, c, turn % 4, wall, slide, clock, st["tilt"], np.float32(power))
        act(rgb, st, c, turn % 4, (wall + 2) % 4, slide, clock, st["tilt"], np.float32(0.8 * power))   # and to the trees
        # The hook sneaks in from the wing, then goes off with the act
        sneak = np.clip(1 - (left - quick) / quick, 0, 1)
        if sneak > 0:
            post = 2 * wall + (2 if wing > 0 else 0)
            hooks = [(post + wing * off * 0.8, -wing, 1.1, 1.0 if sneak > 0.6 else sneak)]
    rgb *= np.float32(1.0 if empty else s.light)
    for at, face, power, reach in hooks:
        draw_hook(rgb, st, c, at, face, power * alive * s.hero_light, st["flash"], clock, reach)
