"""A tower of people in the town square. Scarlet sashes pack a ring on the floor, four climb onto their shoulders,
then three, then two, each storey trembling until a kick makes the ones below grip tighter, while hands clap
together over the front. The smallest one, all in white, hops from shoulder to shoulder with every word that's sung.
The drop sends her straight up the lot, arm across the roof for a single beat, and the square erupts under her:
sashes leaping up the posts, storeys turning on each other, and later a second ring carrying her round the roof."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "We Are Your Friends - Justice Vs. Simian", "artist": "Justice, Simian", "bpm": 122.94, "seconds": 164}
SWATCHES = {"sash": "#ff0c18", "skin": "#ff8a24", "cloth": "#7c0a2c", "white": "#fff6e8", "gold": "#ffc21a"}
# Who stands on each storey, by post: front right, front left, back left, back right
TOWER = np.array([[1, 1, 1, 1], [1, 1, 0, 1], [1, 1, 0, 0]], np.float32)
TURNING = np.array([[1, 1, 1, 1], [1, 1, 0, 1], [1, 0, 1, 0]], np.float32)  # somebody is always at the front
STEPS = ((0, 0), (1, 0), (1, 1), (0, 1), (0, 2), (1, 2))  # her way up: post, storey
ROOF = (-0.92, -0.45, 0.0, 0.45, 0.92, 0.45, 0.0, -0.45)
BASE, TALL = 0.13, 0.245


def setup(cube):
    g = Place(cube)
    wide = np.abs(g.z) >= np.abs(g.x)
    u = np.where(wide, g.x, g.z)
    slot = np.floor((u + 1) * 3.5).astype(int)
    part = (u + 1) * 3.5 % 1.0
    mid = (g.up > BASE) & (g.up < 0.88)
    idx = np.flatnonzero(mid)
    return {"hero": Hero("voice", 280, 1400), "score": Score(), "at": g, "u": u.astype(np.float32),
            "man": ((part > 0.25) & (part < 0.75)).astype(np.float32), "odd": slot % 2,
            "floor": np.flatnonzero(g.up < 0.12), "roof": np.flatnonzero(g.up > 0.88),
            "post": idx, "up": g.up[idx].astype(np.float32), "who": g.quarter[idx], "lane": g.lane[idx].astype(np.float32),
            "front": g.z > 0.70, "pick": g.lane, "grip": 0.0, "clap": 9.0, "hop": 9.0, "quiet": 0.0, "step": 0,
            "x": 0.0, "y": 0.5, "turn": 0, "raging": False, "flare": 0.0}


def hard(d, half, soft=0.025):
    return np.clip((half - np.abs(d)) / soft + 0.5, 0, 1)


def render(f, rgb):
    st, g, h, c = f.state, f.state["at"], f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(quiet=0.0, clap=9.0, hop=9.0, raging=False)
    alive = min(1.0, 4 * f.energy)
    st["raging"] = raging = s.since < 16 or s.storm > (0.42 if st["raging"] else 0.65) and s.drops > 0
    st["quiet"] = 0.0 if raging else st["quiet"] + beats
    st["grip"] = 1.0 if ear.kick or ear.beat else float(st["grip"] * np.exp(-beats / 0.40))
    st["clap"] += beats
    st["hop"] += beats
    st["flare"] = 1.0 if h.note else float(st["flare"] * np.exp(-beats / 0.45))
    if ear.snap and st["clap"] > 0.7:
        st["clap"] = 0.0
    if ear.beat or ear.kick and st["hop"] > 0.7:
        st["hop"] = 0.0
        st["turn"] += 1
    grip, second = st["grip"], s.drops >= 2
    tight = 1.0 if raging else float(np.clip(s.togo / 6, 0.25, 1))  # everyone holds still before she goes
    scene = (s.scene + second) % 3 if raging else -1
    hop = float(np.sin(np.pi * min(1.0, st["hop"] / 0.92)))

    # The ring on the floor, shoulder to shoulder. Every other one ducks on each beat.
    low = st["floor"]
    up_now = st["odd"][low] == st["turn"] % 2
    ring = st["man"][low] * np.where(up_now, 0.50 + 0.55 * grip, 0.09)
    rgb[low] += c["sash"] * (ring * alive * tight * (1.0 + 0.2 * raging))[:, None]

    idx, up, who, lane = st["post"], st["up"], st["who"], st["lane"]
    body = np.zeros((len(idx), 3), np.float32)
    if scene != 0:
        # The tower. New storeys climb on every four bars, shaking until they're held.
        if raging:
            storeys, plan = 3.0, TURNING if scene == 1 else TOWER
        else:
            storeys, plan = min(3.0, 1 + st["quiet"] / 16), TOWER
        shake = (0.022 if raging else 0.030) * (1 - grip) * np.sin(st["quiet"] * 19 + 2.4 * who + s.since * 17)
        lift = 0.10 * hop if raging else 0.0
        w = (up - BASE - shake * np.clip((up - 0.3) * 2, 0, 1) - lift * up) / TALL
        k = np.clip(np.floor(w), 0, 2).astype(int)
        seat = who if scene != 1 else (who + np.array([0, 1, -1])[k] * (st["turn"] // 2)) % 4
        there = plan[k, seat] * np.clip(storeys - k, 0, 1) * (w > 0) * (w < 3)
        w = w % 1.0
        sash = hard(w - 0.45, 0.15, 0.08) * there
        chest = hard(w - 0.76, 0.10, 0.08) * there
        legs = hard(w - 0.20, 0.07, 0.08) * there
        glow = (0.62 + 0.42 * grip) * tight * alive
        body += c["sash"] * (sash * glow)[:, None] + c["skin"] * (chest * glow * 0.62)[:, None]
        body += c["cloth"] * (legs * glow * 0.8)[:, None]
    if raging and scene != 1:
        # The square erupts: everyone jumps as high as they can, on every beat
        some = np.ones(len(idx)) if scene == 0 else (who >= 2) * 1.0
        high = BASE + (0.18 + 0.66 * hop) * (0.60 + 0.40 * lane)
        one = hard(up - high, 0.075) * some
        two = hard(up - BASE - 0.52 * (high - BASE), 0.055) * some
        tint = np.where((lane * 7 % 1.0 < 0.5)[:, None], c["gold"], c["skin"])
        body += tint * (one * 1.15)[:, None] + c["sash"] * (two * 1.2)[:, None]
        trail = (up < high) * (up > BASE) * (lane > 0.6) * some
        body += c["cloth"] * (trail * 0.55 * hop)[:, None]
    rgb[idx] += body

    # Hands from both sides of every face, that clap together in the middle of the roof
    roof = st["roof"]
    reach = 1 - np.abs(st["u"][roof])
    t = st["clap"]
    come = min(1.0, t / 0.22) if t < 0.6 else max(0.0, 1 - (t - 0.6) / 0.8)
    palms = np.abs(reach - (0.12 + 0.80 * come)) < 0.13
    arms = (reach < 0.12 + 0.80 * come) * (st["pick"][roof] > 0.80)
    glow = (0.35 + 0.65 * np.exp(-t / 0.5)) * tight * alive * max(s.drive, 0.35)
    rgb[roof] += c["skin"] * ((palms * 0.95 + arms * 0.45) * glow)[:, None]
    if raging and second:  # a second ring holds the roof up
        ride = st["man"][roof] * (st["odd"][roof] == (st["turn"] + 1) % 2)
        rgb[roof] += c["sash"] * (ride * (0.40 + 0.55 * grip))[:, None]

    rgb *= s.light * (1 - 0.35 * h.shine)
    # The smallest one, in white
    if h.note:
        st["step"] += 1
    size = (1 + 0.35 * st["flare"] + 0.25 * h.level) * f.size
    front, glow = st["front"], alive * s.hero_light * (0.60 + 0.45 * max(st["flare"], h.shine))
    if s.since < 1:  # straight up the lot
        climb = 1.05 * s.since ** 0.7
        white = front * (g.x < -0.68) * (g.up < climb + 0.05) * np.clip(1.15 - 1.2 * (climb - g.up), 0.15, 1)
    elif s.since < 2.2:  # one arm raised, for a single beat
        out = -1 + 2.1 * min(1.0, (s.since - 1) / 0.25)
        white = front * (g.up > 0.86) * (g.x < out) * (1.0 if s.since < 2 else 0.5)
        white = np.maximum(white, front * (g.x < -0.68) * (g.up > 0.62))
    elif raging:  # carried along the roof, a place for every word
        st["x"] += (ROOF[st["step"] % 8] - st["x"]) * (1 - np.exp(-beats / 0.12))
        white = front * (g.up > 0.86 - 0.05 * hop) * hard(g.x - st["x"], 0.17 * size, 0.04)
    else:  # from shoulder to shoulder, as high as the tower goes
        n = 2 * int(min(3, 1 + st["quiet"] // 16))
        post, storey = STEPS[st["step"] % n]
        goal = BASE + TALL * (storey + 0.55)
        st["y"] += (goal - st["y"]) * (1 - np.exp(-beats / 0.10))
        side = 1 if post == 0 else -1
        white = front * (g.x * side > 0.68) * hard(g.up - st["y"], 0.085 * size)
    m = np.clip(white * glow, 0, 1)[:, None]
    rgb *= 1 - m
    rgb += c["white"] * m * 1.05
