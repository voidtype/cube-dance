"""A rickshaw driver who refuses to brake: a lime lump on three wheels, one wonky headlamp in front, violet exhaust
behind. He swerves along the front of the road, and the road tips right over with him each time a ragged black pothole
opens up. The growling bass is his engine: it stretches the cab, and each snare squirts exhaust. At the drop a hole
swallows the road and he takes the wall, up one post, upside down along the roof and down the other, with the
passengers' pink scarves hanging straight down the posts. Later he laps the whole frame, and then the road itself
loops the loop with him on its edge. When the engine cuts out he idles alone, until the passengers shout: then their
scarves fly out down the posts and a second driver answers over the roof."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Swurve - 4A - Energy 7", "artist": "SoDown feat. Kyral x Banko", "bpm": 149.96, "seconds": 190}
SWATCHES = {"lime": "#a8ff00", "lamp": "#fff2b0", "fume": "#7a1cff", "scarf": "#ff2f8e", "road": "#3a1a80"}
SWERVE, WALL, LAP, LOOP = 0, 1, 2, 3
PLAN = (WALL, SWERVE, LAP, LOOP)


def setup(cube):
    g = Place(cube)
    axis = np.abs(np.stack((g.x, g.y, g.z), 1)).argmin(axis=1)
    x, y = np.clip(g.x, -1, 1), np.clip(g.y, -1, 1)
    # Once round the front square: floor 0-1, right post 1-2, roof 2-3, left post 3-4
    q = np.where(axis == 0, np.where(y < 0, (x + 1) / 2, 2 + (1 - x) / 2),
                 np.where(x > 0, 1 + (y + 1) / 2, (3 + (1 - y) / 2) % 4))
    q = np.where(axis == 2, np.where(y < 0, np.where(x < 0, 0, 1), np.where(x > 0, 2, 3)), q).astype(np.float32)
    back = np.clip((1 - g.z) / 2, 0, 1).astype(np.float32)
    front = back < 0.25
    return {"hero": Hero("bass"), "score": Score(), "q": q, "front": front, "back": back,
            "x": x.astype(np.float32), "y": y.astype(np.float32), "post": axis == 1, "floor": (axis == 0) & (y < 0),
            "face": np.flatnonzero(front), "cab_q": q[front], "cab_floor": ((axis == 0) & (y < 0))[front],
            "cab_grain": g.grain[front], "cab_lane": g.lane[front].astype(np.float32),
            "dash": ((x + y) * 1.5 + back * 4).astype(np.float32), "lane": g.lane.astype(np.float32),
            "grain": g.grain, "trip": 0.0, "rush": 0.0, "tilt": 0.0, "lean": 0.6, "squirt": 0.0, "engine": 0.0,
            "holes": np.array([0.3, 0.75]), "gape": np.zeros(2), "count": 0, "scarf": np.zeros(2), "loudest": 1e-3, "crew": 0.0, "heavy": 0.0}


def cab(st, c, rgb, at, way, long, gain, wall=False):
    """One rickshaw with its nose at `at` on the front square: lamp, three lumps of lime, and fumes."""
    if wall:  # there's no floor any more: up one post, over the roof, down the other
        d = (((st["cab_q"] - 1 - at) * way + 1.5) % 3 - 1.5)
        show = np.where(st["cab_q"] >= 1, 1.0, 0) * ~st["cab_floor"]
    else:
        d = ((st["cab_q"] - at) * way + 2) % 4 - 2
        show = 1.0
    show = show * gain
    beam = (d > 0) & (d < 0.42) & (st["cab_grain"] > d * 1.8)
    rgb += (beam * show * (0.85 - d))[:, None] * c["lamp"]
    nose = np.abs(d + 0.03) < 0.05
    body = -d / long
    lump = (body > 0) & (body < 1) & ((body * 3) % 1.0 < 0.80)
    rgb += (lump * ~nose * show * (0.75 + 0.35 * st["engine"]))[:, None] * c["lime"]
    rgb += (nose * show * 1.2)[:, None] * c["lamp"]
    behind = -d - long
    tail = 0.45 + 0.55 * st["squirt"]
    puff = (behind > 0) & (behind < tail * (0.7 + 0.5 * st["cab_lane"])) & ((behind * 4 - st["squirt"] * 0.8) % 1.0 < 0.65)
    rgb += (puff * show * (0.45 + 0.65 * st["squirt"]))[:, None] * c["fume"]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    x, y, q = st["x"], st["y"], st["q"]
    if f.discontinuity:
        st["gape"][:] = st["scarf"][:] = 0
        st.update(squirt=0.0, tilt=0.0, loudest=1e-3, crew=0.0, heavy=0.0)
    # Full throttle only while there's weight under the wheels
    st["heavy"] = st["heavy"] + beats if ear.drive > 0.97 else 0.0
    busy = s.drive > 0.45 and ear.drive > 0.25 or st["heavy"] > 1.5
    go = max(s.drive, 0.8) if busy else 0.1
    # The passengers: a shout or a stab in the low voice, against the loudest of the last twenty seconds
    shout, wave = 0.0, f.audio.wave
    if wave is not None and len(wave) > 63:
        mono = np.asarray(wave).mean(axis=1)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024))[28:94] / len(mono)
        shout = float(np.sqrt(np.square(spec).sum()))
    st["loudest"] = max(shout, st["loudest"] * np.exp(-f.dt / 20), 1e-3)
    want = 1.0 if shout > 0.6 * st["loudest"] else min(1.0, 1.3 * ear.drive)
    st["crew"] += (want - st["crew"]) * (1 - np.exp(-beats / (0.15 if want > st["crew"] else 2.0)))
    crew = 1.0 if busy else st["crew"]
    if s.drop:  # both of them hit the bottom of a wall together
        st["trip"] = 0.0
    act = PLAN[(s.scene + s.drops - 1) % 4] if s.drops else (SWERVE, LAP, SWERVE, LOOP)[s.opened // 32 % 4]
    if not busy and s.since > 8:
        act = SWERVE

    if ear.beat:
        st["count"] += 1
        if st["count"] % 2 == 0 or not busy and st["count"] % 4 == 0:  # here comes another one: lean the other way
            st["lean"] = -np.sign(st["lean"]) * (0.95 if busy else 0.4)
            i = st["count"] // 2 % 2
            st["holes"][i], st["gape"][i] = 0.18 + 0.64 * f.cube.rng.random(), 1.0
    if ear.snap or h.note and h.since == 0 and busy:
        st["squirt"] = 1.0
    st["squirt"] *= np.exp(-beats / 0.6)
    st["gape"] *= np.exp(-beats / 3)
    st["engine"] += (h.level - st["engine"]) * (1 - np.exp(-beats / 0.12))
    # On two wheels, then a slam back to level with the kick
    st["tilt"] += (st["lean"] * (1 - 0.35 * ear.thump) - st["tilt"]) * (1 - np.exp(-beats / 0.30))
    pace = way * beats * (0.35 + 0.65 * go)
    st["trip"] += pace * (0.75 + 0.5 * st["engine"])
    st["rush"] += pace * 1.5
    trip = st["trip"]
    long = (0.42 + 0.40 * st["engine"] + 0.10 * ear.thump) * f.size * (1 + 0.25 * (s.since < 16))
    gain = alive * (1.0 if busy else 0.6 + 0.3 * crew)

    if act in (SWERVE, LOOP):
        if act == SWERVE:  # the road is a plane cutting the frame near the floor, tipping from side to side
            under = -0.62 + 0.72 * st["tilt"] * x - y
            fill = under > 0
        else:  # the road stands up and loops the loop
            turn = TAU * trip / 6
            under = x * np.sin(turn) - y * np.cos(turn)
            fill = (under > 0) & (under < 0.75)
        level = (0.20 + 0.18 * ear.thump + 0.12 * ear.rumble) * alive * (0.45 + 0.55 * go)
        lines = (st["dash"] - st["rush"]) % 1.0 < 0.55
        kerb = np.abs(under - 0.06) < 0.07
        road = (fill & lines & ~kerb) * level + 0.0
        whole = 1.0
        if act == SWERVE:
            for at, gape in zip(st["holes"], st["gape"]):  # ragged black, with a burning violet lip
                off = np.abs(q - at) - 0.17 * min(1.0, 2 * gape) * (0.6 + 0.8 * st["lane"])
                hole = st["floor"] & (off < 0) & (gape > 0.1)
                road = np.where(hole, 0, road)
                whole = whole * ~hole
                rgb += (st["floor"] & st["front"] & (np.abs(off - 0.03) < 0.03))[:, None] * c["scarf"] * (gape * alive)
        rgb += road[:, None] * c["fume"]
        rgb += (kerb * whole * (0.45 + 0.55 * ear.thump) * alive * np.where(st["front"], 1, 0.45))[:, None] * c["fume"]

    face = np.zeros((len(st["face"]), 3), np.float32)
    if act == SWERVE:
        # There and back along the front, and a good way up each post as it banks
        lap = (trip / 4) % 1.0
        going = 1 if lap < 0.5 else -1
        at = 0.5 + 1.35 * (4 * abs(lap - 0.5) - 1) * -1
        cab(st, c, face, at % 4, going, long, gain)
        if crew > 0.05:  # somebody just as bad is coming the other way over the roof
            cab(st, c, face, (at + 2) % 4, going, long * 0.9, gain * 0.9 * crew)
    elif act == WALL:
        cab(st, c, face, trip % 3, 1, long * 1.1, gain, wall=True)
        cab(st, c, face, (trip + 1.5) % 3, 1, long * 1.1, gain, wall=True)
    elif act == LAP:
        cab(st, c, face, trip % 4, 1, long * 1.25, gain)
        cab(st, c, face, (trip + 2) % 4, 1, long * 1.25, gain)
    else:  # one on each end of the turning road
        for flip in (0, np.pi):
            a, b = np.cos(turn + flip), np.sin(turn + flip)
            m = max(abs(a), abs(b))
            a, b = a / m, b / m
            at = (a + 1) / 2 if b <= -0.999 else 1 + (b + 1) / 2 if a >= 0.999 else 2 + (1 - a) / 2 if b >= 0.999 else 3 + (1 - b) / 2
            cab(st, c, face, at % 4, 1, long, gain)
    rgb[st["face"]] += face

    # --- scarves: they fall as he goes over the top of a post, and swing when the kick comes
    want = np.zeros(2)
    if act in (WALL, LAP) and busy:
        many = (trip % 3 + 1, (trip + 1.5) % 3 + 1) if act == WALL else (trip % 4, (trip + 2) % 4)
        for at in many:
            for i, top in enumerate((2.0, 3.0)):  # right post, left post
                if abs((at - top + 2) % 4 - 2) < 0.55:
                    want[i] = 1.0
        if s.since < 8:
            want[:] = 1.0
    elif not busy:
        want[:] = crew
    st["scarf"] += (want - st["scarf"]) * (1 - np.exp(-beats / np.where(want > st["scarf"], 0.10, 0.45)))
    if st["scarf"].max() > 0.03:
        drop = np.where(x > 0, st["scarf"][0], st["scarf"][1]) * (1.15 + 0.75 * st["lane"])
        hang = st["post"] & (1 - y < drop) & ((y * 2.5 + 0.35 * np.sin(TAU * trip / 2 + 6 * st["lane"])) % 1.0 < 0.72)
        clear = rgb.max(axis=1) < 0.25
        rgb += (hang & clear)[:, None] * c["scarf"] * np.where(st["front"], 1, 0.5)[:, None] * (alive * (0.65 + 0.35 * ear.thump))
    # What's left of the road: the ragged lip of the hole, lit by the bass
    if act == WALL:
        lip = st["floor"] & st["front"] & (np.abs(q - 0.5) > 0.36 - 0.12 * st["lane"] * ear.rumble)
        rgb += (lip * alive * (0.25 + 0.6 * ear.thump))[:, None] * c["fume"]
    rgb *= s.light
