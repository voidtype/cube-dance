"""One sheet of ruled paper. The front of the cube is the page: it creases, loses one corner, loses the
other, tucks its wings in, and then it's thrown, a pale blue dart that glides loose circles round the frame
with a dashed line behind it, dipping its nose on every word. Backbeats stamp a visa in a corner. When four
shots ring out, each punches a hole ringed in green through the frame, then a gold till drawer slides open
along the floor. The chorus slaps a whole white sheet on the front and shoots four round black holes through
it, one a beat, rims thick and green. The plane flies better with holes in, and brings a friend. While the
drums play, wide ruled lines keep feeding down the page, with its red margin, jolting on each kick.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball

API = 1
SONG = {"title": "Paper Planes", "artist": "M.I.A.", "bpm": 172, "seconds": 242}
SWATCHES = {"paper": "#9fd2ff", "rule": "#1f55d8", "margin": "#ff2f4a", "money": "#19e05a", "gold": "#ffb01f"}
KNOBS = {"plane": Knob(1.0, 0.3, 1.5), "speed": Knob(1.0, 0.4, 2.0)}
PADS = {"bang": Pad("fire", "money"), "till": Pad("fire", "gold"), "stamp": Pad("fire", "margin")}
TAU = 2 * np.pi
FOLD = 5.0   # beats for each fold
LAP = 24.0   # beats once round the cube


def where(lap):
    """The flight path: a rounded square just inside the frame, rising and sinking as it goes."""
    a = np.asarray(lap) * TAU
    r = 1.24 / np.maximum(np.abs(np.cos(a)), np.abs(np.sin(a))) ** 0.8
    y = 0.62 + 0.62 * np.sin(1.5 * a + 0.6)
    return np.stack((r * np.cos(a), y, r * np.sin(a)), -1)


SPOTS = ((1.2, 0.25, 1.2), (-0.35, 1.2, 1.2), (-1.2, -0.3, 1.2), (1.2, 1.2, -0.25),
         (0.3, 1.2, 1.2), (1.2, -0.5, 1.2), (-1.2, 0.5, 1.2), (1.2, -1.2, 0.1))  # where bullets go
FOUR = ((1.2, 0.35, 1.2), (-0.45, 1.2, 1.2), (-1.2, -0.35, 1.2), (0.45, -1.2, 1.2))  # and the four in the white sheet


def setup(cube):
    at = Place(cube)
    gaps = [ball(cube.xyz - np.array(p), 0.0).astype(np.float32) for p in SPOTS + FOUR]
    page = np.flatnonzero(at.z > 0.76)
    floor = np.flatnonzero((at.y < -0.76) & (at.z > 0.7))
    around = np.arctan2(cube.xyz[:, 2], cube.xyz[:, 0]) / TAU % 1.0
    dash = np.flatnonzero((around * 40 % 1 < 0.5) & (np.abs(cube.xyz[:, 1] - where(around)[:, 1]) < 0.24))
    return {"hero": Hero("voice", 300, 1400), "score": Score(fade=False), "at": at, "xyz": cube.xyz.astype(np.float32),
            "page": page, "px": at.x[page].astype(np.float32), "py": at.y[page].astype(np.float32), "floor": floor, "fx": np.abs(at.x[floor]),
            "low": np.flatnonzero(at.y < -0.76), "paper": 0.0, "lap": 0.12, "nose": 0.0, "holes": [],
            "shots": 0, "quiet": 9.0, "next": [], "till": 9.0, "stamps": [], "spot": 0,
            "gaps": gaps, "dash": dash, "ring": around[dash],
            "dip": 1.0, "crack": 9.0, "run": 0, "corner": [np.asarray(i) for i in cube.corner], "flap": 0.0, "last": 9.0, "rang": 99.0, "bank": 0.0, "feed": 0.0, "white": 99.0}


def dart(xyz, lap, size, dip, bank, holes):
    """How bright each light is on a paper dart at this point of its lap: skin, keel, ruled lines."""
    here, ahead = where(lap), where(lap + 0.012)
    near = np.flatnonzero(np.square(xyz - here.astype(np.float32)).sum(1) < (1.35 * size) ** 2)
    if not len(near):
        return near, None, None
    z = ahead - here
    z /= np.linalg.norm(z)
    z[1] -= 0.7 * dip
    z /= np.linalg.norm(z)
    x = np.cross((np.sin(bank) * z[2], np.cos(bank), -np.sin(bank) * z[0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    p = (xyz[near] - here.astype(np.float32)) @ np.stack((x, y, z), 1).astype(np.float32)
    wide, along = np.abs(p[:, 0]), p[:, 2] / size
    half = 0.72 * size * (1.05 - along) / 2.1          # a long triangle, nose first
    wing = (np.abs(p[:, 1] - 0.22 * wide) < 0.25) & (wide < half)
    keel = (wide < 0.10) & (p[:, 1] < 0.1) & (p[:, 1] > -0.34 * size * (1.05 - along) / 2)
    on = (wing | keel) & (np.abs(along) < 1.05)
    ruled = (along * 5) % 1 < 0.28                     # the lines of the page
    for i in range(holes):                             # shot through, and none the worse
        side, back = (0.24, -0.24, 0.12, -0.14)[i % 4] * size, (-0.55, -0.25, 0.15, -0.85)[i % 4] * size
        on &= np.hypot(p[:, 0] - side, p[:, 2] - back) > 0.11
    return near, on, ruled


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, at, xyz = st["hero"], st["at"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["paper"], st["shots"], st["till"], st["rang"], st["white"] = 0.0, 0, 9.0, 99.0, 99.0
        st["holes"], st["next"], st["stamps"] = [], [], []
    alive = min(1.0, 5 * f.energy)
    st["paper"] += step * (f.energy > 0.03)
    page, thrown = st["paper"] / FOLD, st["paper"] - 5 * FOLD
    storm = s.storm > 0.4 and s.drops > 0
    busy = s.drive > 0.5 and thrown > 0
    hush = np.clip(1.2 - s.togo / 8, 0, 1) if s.togo < 9 else 0.0   # it holds its breath before the chorus

    # --- Shots. Nothing else in the song is this bright twice running, exactly a beat apart, with a hush between.
    st["dip"] = min(ear.air, st["dip"] + 0.25 * step)
    st["crack"] += step
    shot = ear.air > 0.5 and ear.air - st["dip"] > 0.25 and st["crack"] > 0.6
    if shot:
        st["run"] = st["run"] + 1 if 0.78 < st["crack"] < 1.27 else 1
        st["crack"], st["dip"] = 0.0, ear.air
    st["last"] += step
    st["rang"] += step
    st["white"] += step
    fire = f.pad["bang"].pressed
    if (shot and st["run"] == 2 and st["rang"] > 11 and thrown > 0) or s.drop:
        # The second one gives it away: two holes at once, and two more on the beats that follow
        st["rang"], st["next"] = 0.0, [0.0, 0.12, 1.0, 2.0]
        if s.drop:   # the whole sheet slapped on the front, then shot through once a beat
            st["white"], st["holes"], st["next"] = 0.0, [], [1.0, 2.0, 3.0, 4.0]
    while st["next"] and st["rang"] >= st["next"][0]:
        st["next"].pop(0)
        fire = True
        if not st["next"]:
            st["till"] = -1.8   # the drawer goes two beats after the last one
    if fire:
        i = st["shots"]
        st["shots"] += 1
        four = st["white"] < 6
        which = 8 + min(3, 3 - len(st["next"])) if four else i % 8
        st["holes"] = st["holes"][-3:] + [[0.0, st["gaps"][which], four]]
        st["flap"] = 1.0
    st["flap"] *= np.exp(-step / 1.2)
    if f.pad["till"].pressed:
        st["till"] = 0.0
    st["till"] += step

    if thrown < 0:
        # --- The page, folded where it stands
        x, y, idx = st["px"], st["py"], st["page"]
        n, t = int(page), page - int(page)
        go = min(1.0, t * 2.2)                         # each fold is quick, then it rests
        left, right = (go if n == 1 else float(n > 1)), (go if n == 2 else float(n > 2))
        tuck = go if n == 3 else float(n > 3)
        cut = np.where(x < 0, left, right) * 1.05      # how far in the corner has come
        edge = np.abs(x) + y - (2.0 - cut)
        wide = 1.02 - 0.62 * tuck
        on = (edge < 0) & (np.abs(x) < wide) | (np.abs(x) > 2)
        body = c["paper"] * 0.34
        ruled = (y * 6) % 1 < 0.22
        rgb[idx] += body * (on & ~ruled)[:, None] + c["rule"] * (on & ruled)[:, None]
        rgb[idx] += c["margin"] * (on & (np.abs(x + 0.80) < 0.03))[:, None]
        hot = np.exp(-3 * t)                           # the crease just made is the brightest line
        crease = np.abs(x) < 0.05 if n == 0 else (np.abs(edge) < 0.07) & ((x < 0) if n == 1 else (x > 0)) if n < 3 \
            else np.abs(np.abs(x) - wide) < 0.06
        if n == 0:
            crease = crease & (np.abs(y) < 1.05 * go + 0.8)
        rgb[idx] += c["paper"] * (crease * (0.35 + 0.75 * hot))[:, None]
        if n == 4:                                     # held up, drawn back, ready to go
            rgb[idx] *= 1 - t
        rgb *= alive
    launch = np.clip(thrown + 1.0, 0, 1)

    # --- Visa stamps: each backbeat inks one corner, square, and it dries
    if (ear.snap and thrown > 0 and st["last"] > 1.6 and ear.crack > 0.5) or f.pad["stamp"].pressed:
        st["last"] = 0.0
        st["spot"] = (st["spot"] + 1) % 4
        st["stamps"] = st["stamps"][-1:] + [[0.0, st["spot"]]]
    for one in st["stamps"]:
        one[0] += step
        ink = np.exp(-one[0] / 0.9)
        if ink > 0.05:
            red = c["margin"] * (0.95 * ink * (1 - 0.6 * (st["rang"] < 3)))
            front = (1, 7, 3, 5)[one[1]]                # a front corner, and the one right across the cube
            rgb[st["corner"][front]] += red
            rgb[st["corner"][7 - front]] += red
    # The page keeps feeding down the front while the drums play
    st["feed"] += step * (0.10 + 0.55 * ear.thump)
    if thrown > 0:
        x, y, idx = st["px"], st["py"], st["page"]
        # wide bars, close together, so the front reads as one ruled sheet. Without drums it lies still and dim.
        much = (0.66 + 0.34 * ear.thump) if busy else 0.30
        rule = (y * 2.2 + st["feed"]) % 1 < 0.64 + 0.14 * ear.thump * busy
        ink = np.empty((len(idx), 3), np.float32)       # the amounts of rule blue, paper and margin red
        ink[:, 0] = rule * (0.8 * much)
        ink[:, 1] = rule * (0.2 * much)
        if storm:                                       # the chorus shows the paper itself between the lines
            ink[:, 1] += ~rule * (0.34 + 0.2 * ear.thump)
        ink[:, 2] = (np.abs(x + 0.78) < 0.05) * (0.9 * much)
        sheet = ink @ np.stack((c["rule"], c["paper"], c["margin"])).astype(np.float32)
        if st["white"] < 9:                             # the white sheet, near full for eight beats
            keep = float(np.clip(9 - st["white"], 0, 1))
            sheet = sheet * (1 - keep) + (c["paper"] * 0.45 + 0.55) * (0.92 + 0.08 * ear.thump) * keep
            rgb[idx] *= 1 - keep
        rgb[idx] += sheet
    # The kick also shows as the ruled lines of the page left lying on the floor
    if thrown > 0 and ear.thump > 0.05:
        low = st["low"]
        rgb[low] += c["rule"] * (((at.z[low] * 5) % 1 < 0.3) * ear.thump * (0.8 if storm else 0.55))[:, None]

    # --- The till: a gold drawer slides out along the front, coins in its compartments
    t = st["till"]
    if 0 <= t < 5:
        out = min(1.0, t * 3) * np.clip((5 - t) * 1.2, 0, 1)
        fx = st["fx"]
        drawer = (fx < out) & ((fx * 5) % 1 < 0.78)
        rgb[st["floor"]] *= (1 - (fx < out))[:, None]
        rgb[st["floor"]] += c["gold"] * (drawer * (0.7 + 0.5 * np.exp(-2 * t)))[:, None]

    if thrown > -1:
        # --- The plane, and a squadron once the drop has gone round
        # A ringing till makes it hang in the air
        stall = 0.25 if 0 <= t < 1.6 else 1.0
        better = 1 + 0.09 * min(st["shots"], 8)
        st["lap"] += step / LAP * k["speed"] * stall * better * (1.35 if storm else 1.0) * (-1 if f.reverse else 1)
        if h.note:
            st["nose"] = 1.0
        st["nose"] *= np.exp(-step / 0.8)
        st["bank"] += (0.35 + 0.3 * storm + 0.5 * st["flap"] - st["bank"]) * (1 - np.exp(-step / 0.5))
        planes = 2 if busy else 1
        # the dashed line it leaves behind
        ring, dash = st["ring"], st["dash"]
        if h.shine > 0.02:
            rgb *= 1 - 0.35 * h.shine
        for i in range(planes):
            lap = st["lap"] - i / planes
            lap -= 0.09 * np.sin(TAU * (lap - 0.25))   # it lingers over the front
            behind = (lap - ring) % 1.0
            if i == 0:
                tail = np.flatnonzero((behind > 0.10) & (behind < 0.45))
                rgb[dash[tail]] += c["paper"] * ((0.66 - behind[tail]) * 1.3 * launch * alive)[:, None]
            near, on, ruled = dart(xyz, lap, 1.75, st["nose"] * (0.6 + 0.4 * h.level) - 0.25 * (stall < 1),
                                   st["bank"], min(st["shots"], 4))
            if on is None:
                continue
            glow = launch * alive * k["plane"] * (0.85 + 0.35 * h.level)
            rgb[near] *= (1 - 0.85 * on)[:, None]
            tone = c["rule"] if st["white"] < 8.5 else c["paper"] * 0.6 + 0.4   # ink on the white sheet, white on the blue
            rgb[near] += tone * (on & ~ruled)[:, None] * glow + c["rule"] * (on & ruled)[:, None] * glow

    if hush > 0:
        rgb *= 1 - 0.9 * min(1.0, hush)
    # --- Bullet holes: green rings with nothing in them, each a hard crack that opens and hangs there
    for one in st["holes"]:
        one[0] += step
        old = one[0]
        if old > 10:
            continue
        gap, four = one[1], one[2]
        r = (0.30 + 0.16 * (1 - np.exp(-old / 0.2))) if four else 0.32 + 0.30 * (1 - np.exp(-old / 0.35))
        thick = (0.11 if four else 0.10) + (0.10 if four else 0.16) * np.exp(-old / 0.4)
        rim = np.flatnonzero(np.abs(gap - r) < thick)
        if old < (9 if four else 3):
            rgb[np.flatnonzero(gap < r + thick)] *= 0.04
        rgb[rim] += c["money"] * float(np.exp(-old / 5.0) * np.clip((10 - old) / 2, 0, 1))
        if old < 0.45 and not four:  # the crack itself, thrown out ahead of the ring
            rays = np.flatnonzero(np.abs(gap - (0.4 + 5.5 * old)) < 0.22)
            rgb[rays] += (c["money"] * 0.5 + 0.5) * (1 - old / 0.5)
    np.clip(rgb, 0, 1, out=rgb)
