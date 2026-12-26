"""A stolen pill the size of a car: one huge capsule, half hot pink and half white, rolls and swerves
round the front of the frame on every kick, swelling with the growl of the bass, while police lamps swap
red and blue behind it and close in before a drop. The drop snaps it open at the seam: the two halves are
flung to the sides and fat bright beads pour out, down both posts and in under the wheels. Each eight bars
the wreck changes: poured from above, spun like a wheel, or sealed up and chased again with beads spilling.
In the breakdown the pill floats alone, turning slowly, with the lamps only a glow a long way off.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Grand Theft Ecstasy - Original Mix", "artist": "Feed Me", "bpm": 128.0, "seconds": 371}
SWATCHES = {"pink": "#ff1476", "white": "#fff2e6", "red": "#ff0a05", "blue": "#0a2cff", "mint": "#28ffb0",
            "yellow": "#ffd21e", "road": "#ff7a14"}
TAU = 2 * np.pi


def setup(cube):
    # It all happens on the crowd's side. The rails fade out going back, and only the far posts echo it
    z = cube.xyz[:, 2]
    use = np.flatnonzero((z > 0.45) | (z < -0.95) & (np.abs(cube.xyz[:, 1]) < 0.95) & (np.abs(cube.xyz[:, 0]) > 0.95)
                         | (np.abs(cube.xyz[:, 0]) > 0.95) & (np.abs(cube.xyz[:, 1]) > 0.95) & (np.abs(z) < 0.95))
    x, y, z = cube.xyz[use].T.astype(np.float32)
    depth = np.where(z < -0.95, 0.22, np.clip((z - 0.45) / 0.5, 0, 1)).astype(np.float32)
    floor = y < -0.95
    # How far a bead has rolled: out along the top, down a post, back in along the floor
    flow = np.where(floor, 3.9 - np.abs(x), np.abs(x) + 1.3 - y) + 0.35 * (1.3 - z)
    return {"use": use, "hero": Hero("bass"), "score": Score(), "x": x, "y": y, "z": z, "depth": depth, "floor": floor,
            "turn": (np.arctan2(y, x) / TAU).astype(np.float32), "flow": flow.astype(np.float32), "side": x > 0,
            "rail": (np.abs(y) > 0.95) & (np.abs(z) < 0.95), "road": z.astype(np.float32),
            "bead": cube.rng.permutation(np.arange(64) % 4),
            "a": 2.2, "lag": 3.4, "way": 1.0, "phi": 0.4, "sway": 0.0, "kicks": 0, "split": 0.0, "pour": 0.0,
            "flip": 0, "miles": 0.0, "beads": 0.0, "gap": 1.5, "jolt": 0.0, "calm": 1.0}


def paint(rgb, much, col):
    """Lay a solid colour over what's there, so shapes keep hard sides."""
    rgb *= (1 - much)[:, None]
    rgb += much[:, None] * col


def render(f, whole):
    st, c = f.state, f.colour
    rgb = np.zeros((len(st["use"]), 3), np.float32)
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, depth = st["x"], st["y"], st["depth"]
    alive = min(1.0, 0.35 + 2 * f.energy)
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))
    if f.discontinuity:
        st.update(split=0.0, beads=0.0, sway=0.0, jolt=0.0)

    drive = s.drive
    st["calm"] = ease(st["calm"], 1.0 - min(1.0, drive * 1.4), 1.5)
    burst = s.storm > 0.55
    scene = (s.scene + s.drops - 1) % 4 if burst else 3
    open_ = burst and scene != 3
    chase = max(0.0, 1 - st["calm"])

    # --- the driving: every beat throws the wheel the other way
    if ear.beat:
        st["kicks"] += 1
        st["sway"] = (0.55 if st["kicks"] % 2 else -0.55) * (0.3 + 0.7 * drive)
        st["jolt"] = 1.0
        if st["kicks"] % 16 == 0:
            st["way"] = -st["way"]
    if ear.snap:
        st["flip"] ^= 1
    st["jolt"] *= np.exp(-beats / 0.35)
    st["sway"] *= np.exp(-beats / 0.9)
    pace = 0.10 + 0.55 * drive + 1.1 * drive * st["jolt"]
    st["a"] += st["way"] * pace * beats
    st["miles"] += beats * (0.15 + 0.8 * drive + 1.6 * drive * st["jolt"])
    close = np.clip(1 - s.togo / 24, 0, 1) if s.togo < 90 else 0.0
    st["gap"] = ease(st["gap"], 2.3 - 0.9 * chase - 0.75 * close, 2.0)
    st["lag"] = ease(st["lag"], st["a"] - st["way"] * st["gap"], 0.8)

    # --- where the pill is and which way it lies
    a = st["a"]
    ca, sa = np.cos(a), np.sin(a)
    out = 0.95 / max(abs(ca), abs(sa))
    if open_:
        to = {0: 0.0, 1: np.pi / 2, 2: st["phi"] + 1.0}[scene]
        if scene == 2:
            st["phi"] += beats * (0.35 + 1.2 * st["jolt"])
        else:
            st["phi"] = ease(st["phi"], np.round((st["phi"] - to) / np.pi) * np.pi + to, 0.35)
        cx, cy = 0.0, (0.35 if scene == 0 else 0.0)
    else:
        st["phi"] += beats * st["way"] * (0.12 + 0.5 * drive)
        cx, cy = ca * out, sa * out
    st["split"] = ease(st["split"], 0.62 + 0.22 * st["jolt"] if open_ else 0.0, 0.18 if open_ else 0.6)
    st["beads"] = ease(st["beads"], 1.0 if open_ else 0.55 if burst else 0.0, 0.25 if burst else 1.5)
    phi = st["phi"] + st["sway"] * (0.35 if open_ else 1.0)
    u = (x - cx) * np.cos(phi) + (y - cy) * np.sin(phi)
    v = (y - cy) * np.cos(phi) - (x - cx) * np.sin(phi)
    fat = 0.56 + 0.20 * h.level * (0.4 + 0.6 * drive) + 0.10 * st["calm"]
    long_ = np.abs(u) - st["split"]
    skin = np.hypot(np.maximum(long_ - 0.50, 0), v) - fat
    if open_:   # a half that has flown off is wide enough to cap the side it hits
        skin = np.hypot(np.maximum(long_ - 0.40, 0), v) - 0.85 * fat
    pill = np.clip(0.5 - skin / 0.05, 0, 1) * (long_ > 0.045)

    # --- the road going by
    dash = (st["road"] * 0.9 - st["miles"] * st["way"]) % 1.0 < 0.30
    rgb += (st["rail"] * dash * (0.03 + 0.24 * chase * (0.5 + 0.5 * st["jolt"])))[:, None] * c["road"]

    # --- lamps, closing in behind it. Red and blue change places on the snare
    one, two = (c["red"], c["blue"]) if st["flip"] else (c["blue"], c["red"])
    behind = ((st["lag"] / TAU - st["turn"]) * st["way"]) % 1.0   # turns behind the first car
    size = 0.062 + 0.03 * ear.thump * drive
    far = 0.45 + 0.55 * chase
    if open_:   # skidding on the beads: the lamps slide about on the floor and lower posts
        low = np.clip((-0.75 + 0.45 * ear.thump - y) / 0.1, 0, 1) * depth * (np.abs(x) > 0.75) * (0.45 + 0.55 * ear.crack)
        paint(rgb, low * st["side"], one)
        paint(rgb, low * ~st["side"], two)
    else:
        for car in range(2 if chase > 0.5 else 1):
            gone = (behind - 0.24 * car) % 1.0
            lamp = depth * far * (0.95 if car == 0 else 0.7)
            paint(rgb, (gone < size) * lamp, one)
            paint(rgb, ((gone > size + 0.012) & (gone < 2 * size)) * lamp, two)
        bar = np.clip(ear.crack * 1.4 - 0.2, 0, 1) * drive * (np.abs(x) > 0.95) * (np.abs(y) < 0.55 + 0.4 * ear.crack) * depth
        paint(rgb, bar * st["side"] * 0.9, two)
        paint(rgb, bar * ~st["side"] * 0.9, one)

    # --- beads. They lurch with the beat, and roll in under the wheels
    st["pour"] += beats * (0.45 + 1.3 * st["jolt"])
    if st["beads"] > 0.03:
        flow = st["flow"]
        if s.drops % 2 == 0:   # the second time one side pours up while the other pours down
            flow = np.where(st["side"], flow, 5.2 - flow)
        step = flow / 0.62 - st["pour"]
        which = np.floor(step).astype(int)
        round_ = np.clip((0.19 + 0.09 * ear.thump - np.abs(step - which - 0.5)) / 0.06, 0, 1)
        kind = st["bead"][which % 64]
        much = round_ * st["beads"] * depth * (0.8 + 0.2 * ear.thump)
        if not open_:   # only what's spilling out behind the pill
            much *= behind < 0.55
        table = np.stack((c["white"], c["mint"], c["yellow"], c["pink"]))
        rgb *= (1 - much)[:, None]
        rgb += much[:, None] * table[kind]

    hold = 1 - 0.55 * np.clip((14 - s.togo) / 9, 0, 1) if s.since > 19 else 1.0
    rgb *= s.light * hold * alive

    # --- the pill, last
    glow = (0.62 + 0.38 * max(h.level, st["jolt"] * drive)) * depth * alive
    glow *= s.hero_light * (0.55 + 0.45 * hold) * (0.8 + 0.2 * chase)
    gloss = np.where(np.abs(v - 0.22) < 0.09, 1.0, 0.82)
    rgb *= (1 - pill * s.hero_light)[:, None]
    lit = pill * glow * gloss
    rgb += (lit * (u > 0))[:, None] * c["pink"] + (lit * (u <= 0))[:, None] * c["white"]
    whole[st["use"]] += rgb
