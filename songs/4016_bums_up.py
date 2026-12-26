"""Ducks with their bums in the air. A flat jade waterline cuts the four posts at waist height. Each sung "ooh" tips
one duck: a pointed white tail shoots up out of the water with two orange feet paddling at nothing beside it.

When the music stops for the name, all four ducks are caught bum up and freeze stiff in the dark. When it comes back they
all upend at once, the waterline shoots to the roof, and you're under the pond: jade light wobbling on the ceiling, white
bellies floating in it, and a ring of white necks snapping orange beaks down at you. The next time the pond is tipped on
its side and the necks shoot across, and the time after that there's a pond above and one below, beak to beak.
With no bass the pond is calm and drains to your ankles, one slow duck at a time.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Barbra Streisand (Original Mix)", "artist": "Duck Sauce", "bpm": 128, "seconds": 194}
SWATCHES = {"jade": "#00d68f", "deep": "#00594a", "white": "#fff6e4", "orange": "#ff5a00", "moon": "#9fd8ff"}
RING = [0, 1, 3, 2]     # round the posts, one after the other


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    post = np.flatnonzero((np.abs(x) > 0.98) & (np.abs(z) > 0.98))
    floor = np.flatnonzero(y < -0.98)
    which = (x > 0).astype(int) * 2 + (z > 0)
    skew = np.clip((np.abs(x) - np.abs(z)) / 0.33, -1, 1)
    corner = np.array([[-1.3, -1.3], [-1.3, 1.3], [1.3, -1.3], [1.3, 1.3]])
    # Three ponds to look up into: along which way the necks reach, and which rails are the surface
    ponds = []
    for reach, lane in (((1.35 - y) / 2.7, post),
                        ((x + 1.35) / 2.7, np.flatnonzero((np.abs(y) > 0.98) & (np.abs(z) > 0.98))),
                        ((1.35 - np.abs(y)) / 2.7, post)):
        top = np.flatnonzero(reach < 0.13)
        p = cube.xyz[top]
        sideways = lane is not post
        a, b = (p[:, 1], p[:, 2]) if sideways else (p[:, 0], p[:, 2])
        long = np.where(np.abs(a) < np.abs(b), a, b)            # along the rail, 0 in its middle
        neck = (y[lane] > 0).astype(int) * 2 + (z[lane] > 0) if sideways else which[lane]
        ponds.append((lane, reach[lane].astype(np.float32), neck, top, long.astype(np.float32), a.astype(np.float32), b.astype(np.float32)))
    return {
        "hero": Hero("voice", 280, 1300), "score": Score(fade=False), "ponds": ponds,
        "post": post, "py": y[post], "duck": which[post], "skew": skew[post], "floor": floor,
        "ring": np.hypot(x[floor, None] - corner[:, 0], z[floor, None] - corner[:, 1]).astype(np.float32),
        "grain": cube.rng.random(cube.n).astype(np.float32),
        "low": 0.0, "slow": 0.0, "full": 1e-3, "gap": 0.0, "dive": 999.0, "dives": 0, "hush": 0.0,
        "up": np.zeros(4), "hold": np.zeros(4), "peck": np.zeros(4), "turn": 0, "line": 0.0, "clock": 0.0,
        "rings": [], "bass": 1.0, "beat": 0,
    }


def stops(f, st, ear, beats):
    """Follow the low end. True when it comes back after a stop of a beat or more."""
    wave, dt = f.audio.wave, f.dt
    low = 0.3 * f.audio.bass
    if wave is not None and len(wave) >= 32:
        total = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
        n = len(total) // 16
        low = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
    st["low"] += (low - st["low"]) * (1 - np.exp(-dt / (0.03 if low > st["low"] else 0.12)))
    st["slow"] += (low - st["slow"]) * (1 - np.exp(-dt / 1.5))
    st["full"] = max(st["slow"], st["full"] * np.exp(-dt / 240), 1e-3)
    share = st["low"] / st["full"]
    back = st["gap"] > 0.9 and share > 0.65 and (ear.kick or ear.beat or share > 1)
    if share < 0.33:
        st["gap"] += beats
    elif share > 0.6 and not (st["gap"] > 0.9 and not back):
        st["gap"] = 0.0
    return back


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(gap=0.0, dive=999.0, rings=[], hush=0.0, low=0.0)
        st["up"][:] = st["hold"][:] = st["peck"][:] = 0
    alive = min(1.0, 5 * f.energy)
    st["dive"] += beats
    if stops(f, st, ear, beats) and st["dive"] > 6 and s.ear.beats > 3:
        st["dive"], st["dives"] = 0.0, st["dives"] + 1
        st["peck"][:], st["gap"], st["rings"] = 1.0, 0.0, []
    gap, dive = st["gap"], st["dive"]
    frozen = 0.6 < gap < 4.5
    calm = gap >= 4.5
    under = dive < 64 and not calm and not frozen
    st["hush"] += (frozen - st["hush"]) * (1 - np.exp(-beats / 0.08))
    st["bass"] += ((not calm) - st["bass"]) * (1 - np.exp(-beats / 2))
    move = 0.0 if frozen else beats * (0.4 if calm else 1.0)
    st["clock"] += move
    clock = st["clock"]

    # --- each note tips a duck --------------------------------------------------------------
    st["hold"] -= move
    st["peck"] *= np.exp(-move / 0.42)
    if h.note and not frozen:
        i = RING[st["turn"] % 4]
        st["turn"] += 1
        st["hold"][i], st["peck"][i] = (2.2 if calm else 1.1), 1.0
        st["rings"] = st["rings"][-5:] + [[0.0, i]]
    if ear.beat and not frozen:
        st["beat"] += 1
        if under:                                               # the whole ring snaps on the bar, pairs between
            pair = [0, 1, 2, 3] if st["beat"] % 4 == 1 else [0, 3] if st["beat"] % 2 else [1, 2]
            st["peck"][pair] = np.maximum(st["peck"][pair], 0.85)
    goal = np.where((st["hold"] > 0) | frozen, 1.0, 0.0)
    st["up"] += (goal - st["up"]) * (1 - np.exp(-beats / np.where(goal > st["up"], 0.10, 0.30)))
    for ring in st["rings"]:
        ring[0] += move
    st["rings"] = [r for r in st["rings"] if r[0] < 3.2]

    post, py = st["post"], st["py"]
    if under:
        kind = (st["dives"] - 1) % 3
        lane, reach, neck, top, long, a, b = st["ponds"][kind]
        # the waterline shoots away to where the surface now is, and spray falls off it
        if dive < 1.6:
            front = max(0.0, 0.5 - dive)
            spray = (st["grain"][lane] > 0.62) * (np.abs(reach - 0.9 * dive ** 1.3) < 0.13) * (1 - dive / 1.6)
            rgb[lane] += c["jade"] * np.clip(1.5 - np.abs(reach - front) / 0.05, 0, 1)[:, None] * (front > 0) + c["moon"] * spray[:, None]
        # light wobbling on the surface, seen from below, with hard edges
        wob = np.sin(5.1 * a + 1.3 * clock) + np.sin(4.3 * b - 1.7 * clock) + np.sin(3.0 * (a + b) + 0.9 * clock)
        net = np.clip(1.6 - np.abs(wob) * (3.4 - 1.6 * ear.thump), 0, 1)
        rgb[top] += (c["deep"] * 0.38 + c["jade"] * (net * (0.45 + 0.45 * ear.thump) + 0.6 * np.exp(-dive / 0.8))[:, None]) * alive
        # bellies float in it, with a foot at each end paddling in turn
        bob = 0.10 * np.sin(clock * np.pi / 2)
        far = np.abs(long - bob)
        belly = far < 0.30
        foot = (far > 0.36) & (far < 0.50) & ((long > bob) == (st["beat"] % 2 == 0))
        rgb[top] = np.where(belly[:, None], c["white"] * 0.62 * alive, rgb[top])
        rgb[top] = np.where(foot[:, None], c["orange"] * alive, rgb[top])
        rgb *= s.light * (1 - 0.25 * h.shine)
        # the beaks
        long_neck = (0.20 + (0.27 if kind == 2 else 0.58) * st["peck"])[neck]
        hot = (0.55 + 0.6 * st["peck"])[neck] * max(alive, 0.0)
        tip = long_neck - reach
        beak = (tip > 0) & (tip < 0.11)
        rgb[lane] = np.where((tip >= 0.11)[:, None] & (reach > 0.10)[:, None], c["white"] * np.minimum(hot, 1)[:, None] * 0.85, rgb[lane])
        rgb[lane] = np.where(beak[:, None], c["orange"] * np.minimum(1.25 * hot, 1)[:, None], rgb[lane])
    else:
        # --- on the bank -----------------------------------------------------------------------
        rest = -0.85 if calm else 0.04 * np.sin(clock * np.pi / 2) + 0.07 * ear.thump
        st["line"] += (rest - st["line"]) * (1 - np.exp(-beats / (9.0 if calm else 0.25)))
        depth = st["line"] - py
        wet = np.clip(depth * 30, 0, 1)
        busy = (1 - 0.92 * st["hush"]) * alive
        slats = (np.sin(depth * 19 - clock * 1.6 + 2.0 * st["skew"]) > 0.72) * np.clip(1 - depth / 1.5, 0, 1)
        rgb[post] += (c["deep"] * 0.6 + c["jade"] * 0.4) * (wet * slats * busy * (0.45 + 0.7 * ear.rumble))[:, None]
        # rings on the pond floor, out from whichever duck went in, and a glint for the kick
        floor, spread = st["floor"], np.zeros(len(st["floor"]), np.float32)
        for age, i in st["rings"]:
            spread += (np.abs(st["ring"][:, i] - 1.05 * age) < 0.10) * np.exp(-age / 1.6)
        glint = (st["ring"].min(axis=1) > 1.05) * ear.thump * st["bass"]
        rgb[floor] += (c["jade"] * np.minimum(0.85 * spread + 0.5 * glint, 1)[:, None] * busy)
        rgb *= s.light * (1 - 0.35 * h.shine)
        line = np.clip(1.6 - np.abs(depth) / 0.075, 0, 1) * (1 - 0.55 * st["hush"]) * alive
        rgb[post] = rgb[post] * (1 - line)[:, None] + c["jade"] * line[:, None]
        # the ducks themselves: a pointed tail, taller in the middle of the post, and feet beside it
        up, slant = st["up"][st["duck"]], np.abs(st["skew"])
        above = -depth
        tall = up * (1.12 - 0.62 * slant)
        tail = (above > 0.05) & (above < tall)
        glow = (c["moon"] * 0.35 + c["white"] * 0.65) if calm else c["white"]
        light = max(alive, 0.9 * st["hush"])
        rgb[post] = np.where(tail[:, None], glow * (0.95 * light), rgb[post])
        kick = 0.13 * np.sin(clock * 2 * np.pi) * np.sign(st["skew"])
        feet = (slant > 0.45) & (np.abs(above - tall - 0.20 * up - kick) < 0.085) & (up > 0.5)
        rgb[post] = np.where(feet[:, None], c["orange"] * light, rgb[post])
    np.clip(rgb, 0, 1, out=rgb)
