"""Double Dutch on the block. Two long beaded ropes, one lemon and one electric blue, are turned against each
other by hands on the two front posts: as one climbs the posts and arcs over the top, the other whips the floor,
and they change places on every beat. Three small jumpers, pink, green and orange, take a scene each, a head on
the top rail over feet on the floor that hop a step for every syllable of the rap. At the drop all three are in
at once and the ropes let go of the ground: they cross into a figure-eight that spins both ways round the
front, flashing white where they pass through each other. Chalk hopscotch squares keep the bass on the pavement.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Rapper's Delight", "artist": "The Sugarhill Gang", "bpm": 111.69, "seconds": 235}
SWATCHES = {"lemon": "#fff000", "blue": "#0a3cff", "pink": "#ff1f8f", "green": "#12ff4a", "orange": "#ff5a00",
            "chalk": "#e8f0ff"}
TAU = 2 * np.pi
HOME = (-0.55, 0.0, 0.55)


def setup(cube):
    X, Y, Z = cube.xyz.T
    use = np.flatnonzero((Z > 0.5) | (Y < -0.95) & (np.abs(X) > 0.95) & (Z > -0.95))   # the front, and the kerbs
    x, y, z = cube.xyz[use].T.astype(np.float32)
    front = np.clip((z - 0.5) / 0.4, 0, 1).astype(np.float32)
    post = np.abs(x) > 0.92
    # How far along a rope from the hand that holds it: up or down the post, then in along the rail
    reach = np.where(post, np.abs(y), 1.25 + 1.25 - np.abs(x)).astype(np.float32)
    kerb = (y < -0.95) & (np.abs(x) > 0.95) & (np.abs(z) < 0.95)
    return {"hero": Hero("voice"), "score": Score(), "use": use, "x": x, "y": y, "front": front, "post": post,
            "reach": reach, "bead": (reach / 0.30) % 1.0 < 0.72, "top": y > 0, "rail": np.abs(y) > 0.95,
            "ring": (np.arctan2(y, x) / TAU).astype(np.float32), "kerb": kerb,
            "square": np.where(kerb, np.floor((0.95 - z) / 0.475), -1).astype(int),
            "phase": 0.0, "step": 0, "hop": 0.0, "whip": 0.0, "clap": 0.0, "eight": 0.0,
            "at": np.array(HOME), "to": np.array(HOME), "lead": 0, "side": 1.0}


def paint(rgb, much, col):
    rgb *= (1 - much)[:, None]
    rgb += much[:, None] * col


def render(f, whole):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, drive, storm = s.ear, f.dt / s.span, s.drive, s.storm
    x, y, front, post = st["x"], st["y"], st["front"], st["post"]
    rgb = np.zeros((len(x), 3), np.float32)
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))
    alive = min(1.0, 0.4 + 2 * f.energy)

    # --- the turn of the ropes: half a turn a beat, so one of them hits the floor on every beat
    st["phase"] += beats
    if getattr(f.audio, "beat_confidence", 0) > 0.4:
        off = (f.audio.beat - st["phase"] + 0.5) % 1.0 - 0.5
        st["phase"] += off * (1 - np.exp(-beats / 0.4))
    st["phase"] %= 64.0
    if ear.beat:
        st["whip"] = 1.0
    if ear.kick:
        st["step"] += 1
    if ear.snap:
        st["clap"] = 1.0
    st["whip"] *= np.exp(-beats / 0.35)
    st["clap"] *= np.exp(-beats / 0.30)
    whip = st["whip"] * (0.3 + 0.7 * drive)
    party = storm > 0.55
    scene = s.scene % 4 if party else (s.opened // 32) % 3 + 1
    eight = party and scene == 0
    if s.drop:
        st["eight"], st["whip"], st["clap"] = 1.0, 1.0, 1.0
    st["eight"] = ease(st["eight"], float(eight), 0.35)
    burst = np.exp(-s.since / 3)

    # --- chalk squares up the kerbs, one for each low note
    lit = st["kerb"] * (st["square"] == st["step"] % 4)
    rgb += (lit * (0.25 + 0.5 * ear.thump) * (0.3 + 0.7 * drive))[:, None] * c["chalk"]

    hold = 1 - 0.55 * np.clip((14 - s.togo) / 9, 0, 1) if s.since > 19 else 1.0
    ropes = (1 - st["eight"]) * (0.50 + 0.18 * drive + 0.32 * whip)
    if ropes > 0.03:
        high = 0.55 + 0.45 * max(drive, 0.25)   # lazy, low turns when the beat has gone
        for way, col in ((1.0, c["blue"]), (-1.0, c["lemon"])):
            swing = way * np.cos(np.pi * st["phase"])
            long_ = 2.75 * high * abs(swing) ** 1.3   # as it nears the floor or the sky it wraps in along the rail
            rope = np.clip((long_ - st["reach"]) / 0.08, 0, 1) * (st["top"] == (swing > 0)) * front
            paint(rgb, rope, col * 0)
            rgb += (rope * ropes * np.where(st["bead"], 1.0, 0.22))[:, None] * col
    # --- the hands that turn them, clapping
    hand = post * (np.abs(y) < 0.13 + 0.17 * st["clap"] * drive) * front * (1 - st["eight"])
    paint(rgb, hand * (0.35 + 0.65 * st["clap"]), c["chalk"])

    # --- the figure-eight: two loops of each rope, spinning against each other
    if st["eight"] > 0.03:
        n = np.floor(st["phase"])
        turn = (n + (st["phase"] - n) ** 1.7) / 8.0
        # Every second time in, the beads show and run along the ropes
        beads = (st["ring"] * 20 + 0.5 * st["phase"]) % 1.0 < 0.62 if s.drops % 2 == 0 else 1.0
        wide = 0.105 + 0.03 * whip + 0.03 * burst
        both = []
        for way in (1.0, -1.0):
            off = np.abs((st["ring"] - way * turn + 0.25) % 0.5 - 0.25)
            both.append(np.clip((wide - off) / 0.012, 0, 1) * front * st["eight"] * beads)
        bright = 0.62 + 0.38 * max(whip, burst)
        rgb += (both[0] * bright)[:, None] * c["lemon"] + (both[1] * bright)[:, None] * c["blue"]
        rgb += (both[0] * both[1] * bright)[:, None] * c["chalk"]

    rgb *= s.light * hold * alive

    # --- the jumpers. A head on the top rail, feet on the floor, and a hop for each syllable
    if h.note:
        st["side"] = -st["side"]
        st["hop"] = 1.0
        who = range(3) if eight else (scene - 1,)
        for j in who:
            home = HOME[j] if eight else 0.0
            span = 0.13 if eight else 0.50
            st["to"][j] = home + st["side"] * span * (0.6 + 0.4 * h.pitch) * (1 if j != 1 else -1)
    st["hop"] *= np.exp(-beats / 0.30)
    st["at"] += (st["to"] - st["at"]) * (1 - np.exp(-beats / 0.10))
    shine = (0.55 + 0.45 * max(h.level, st["hop"])) * s.hero_light * (0.4 + 0.6 * hold) * alive
    for j, name in enumerate(("pink", "green", "orange")):
        if not eight and j != scene - 1:
            continue
        size = (0.17 if eight else 0.27) + 0.08 * st["hop"]
        gap = np.abs(x - st["at"][j])
        dark = np.clip((size + 0.09 - gap) / 0.03, 0, 1) * st["rail"] * front   # a hard dark outline
        body = np.clip((size - gap) / 0.03, 0, 1) * st["rail"] * front
        feet = ~st["top"] & (gap < 0.07)     # two feet, with daylight between them
        rgb *= (1 - dark)[:, None]
        rgb += (body * ~feet * shine)[:, None] * c[name]
        if not eight:   # arms in the air: the posts carry the jumper's colour at the hop
            arm = post * (np.abs(np.abs(y) - 0.45 - 0.35 * st["hop"]) < 0.13) * front * st["hop"]
            paint(rgb, arm * 0.9 * s.hero_light * hold, c[name])
    whole[st["use"]] += rgb
